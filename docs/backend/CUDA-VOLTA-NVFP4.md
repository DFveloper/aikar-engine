# Volta NVFP4 integration

This path is experimental and opt-in. The direct-weight revision passes on a Tesla V100-SXM2-16GB for quantization, GEMM, Split-K, graph replay, mutation, memset and readback checks. It keeps the 4.5 bits/value serialized weight payload and has no persistent repacked weight copy. The measurements below use identical deterministic operands and warm-cache timing on that V100; historical cached-implementation, dirty-device and clean-device measurements remain separate.

## Selection and execution

The new path handles dense `MUL_MAT` with contiguous two-dimensional NVFP4 weights and `MUL_MAT_ID` with contiguous three-dimensional expert weights. Activations may be F32 or F16 and the output is F32. K must be divisible by 64. Odd N, partial tiles, uneven Split-K partitions, skipped expert slots and uneven expert batches have explicit bounds handling. Conservative index and launch limits select the fallback for oversized shapes. Trainable weights, views of weights, batched/broadcast dense weights, strided inputs, per-channel weight scales and row-split CUDA buffers retain the existing implementations. `MUL_MAT_ID` falls back for per-device expert offsets. Layer-based multi-GPU placement can use the path independently on each SM70 device.

The graph must request `GGML_PREC_Q4` for source 1. For model trials, `GGML_CUDA_NVFP4_VOLTA=1` also enables unspecified source-1 precision. Explicit Q8/F16/BF16/F32 activation requests and `GGML_CUDA_HIGH_PRECISION` retain the existing paths. The opt-in is read once per process. An NVFP4 weight type alone does not prove the new kernels ran: use a CUDA profiler to check `row_abs_max_kernel`, `quantize_activation`, `scatter_activation_tokens`, `gemm`, `gemm_8x32_id_direct`, `gemm_id_dynamic` and, for dense Split-K, `reduce_output`. There are no packed-weight allocations in the engine.

`volta-nvfp4.cu` implements BREV/PRMT decoding, exact half2 scale folding, shared-memory staging, XOR bank swizzling, register prefetch, native `mma.sync.aligned.m8n8k4` and FP32 accumulation. Direct source loads use aligned 32-bit or 64-bit weight reads and decode both nibble halves in registers. The 128x64x64 and 192x64x64 prefill tiles process K fragments in prototype OP1 style: two shared-memory words per iteration, with both HMMA halves of the first word issued before reloading the second word's B fragment. Smaller 32-K tiles retain the simpler single-word loop. Non-Split-K execution applies row and weight scales directly in the GEMM epilogue, without a partial buffer or reduction launch. The epilogue preloads row scales and keeps the even/odd width choice outside the store loops. It preserves the multiplication order `((acc*128)*G)*weight_scale`; precomputing the scale product can overflow for finite inputs whose outputs are representable.

Engine dispatch starts from the best `rank_operand` result for each measured M range, then uses direct-weight A/B runs because the prototype's cached operand layout is not the engine layout. M 1 through 8 uses the `8x32x16` direct Split-K kernel. M 9 through 16 uses `16x64x32`, M 17 through 32 uses `32x64x32`, and M 33 through 128 uses `64x64x32`, all with WM=WN=2 and unroll=4. M 129 through 1024 uses `128x64x64` with WM=WN=2 and unroll=1. M above 1024 uses `192x64x64` with the same warp mapping and unroll. The large paths are non-Split-K.

`MUL_MAT_ID` reuses the existing CUDA routing helper once. That launch sorts compact rows by expert, writes the source-row and destination-row maps, zeros skipped slots and writes a `tile_spec` for each expert interval. One grouped GEMM launch follows, so there is no host synchronization and no per-expert launch. Host dispatch computes `ceil(routed_rows/experts)` and chooses a bound of 8, 64, 128 or 192 rows. Each CTA then reads its actual `[col_low, col_high)` interval and selects the matching 8, 16, 32, 64, 128 or 192 row kernel. This keeps hot experts in larger tiles while cold experts avoid over-allocation. Shared memory and thread count follow the host bound, so a skewed expert above the bound is split into bounded slices rather than overrunning its allocation.

For broadcast expert inputs, used by the gate/up projections, each token is quantized once into a temporary token buffer and scattered to its compact expert slots. The down projection, whose activation rows differ per slot, uses the direct gather quantizer. Both paths preserve per-row dynamic scaling. The MoE path uses no persistent repacked weights and no intermediate output buffer.

The CUDA source is discovered by the existing source glob. Build with an SM70 target, for example `-DCMAKE_CUDA_ARCHITECTURES=70`. CUDA 13 no longer supplies an SM70 compiler target; use a toolkit that supports Volta. Other architectures retain the previous dispatch.

## Representation and scales

The public 36-byte NVFP4 block and GGUF format are unchanged. Each block contains 64 values: four UE4M3 scale bytes followed by 32 packed E2M1 bytes. Within each 16-value sub-block, a byte's low nibble stores element j and its high nibble stores j+8.

The engine's CPU reference multiplies doubled E2M1 levels by half the decoded E4M3 scale. Thus the logical value is the ordinary E2M1 value times the ordinary E4M3 scale. The Volta folded weight operand is this value divided by 128. The engine's reference scale-byte policy is preserved: 0x7f becomes zero, and other bytes ignore the high bit, including the reference's unusual 0xff interpretation. This compatibility policy does not introduce a new serialized format or change malformed-scale handling elsewhere.

For each activation row, the GPU computes `G = max(1, max(abs(A))/16)`. A first kernel reduces K slices with 128-thread blocks and writes partial maxima from vectorized input reads. The plan caps total row slices near 256 when row parallelism is available, with at most 64 slices per row. A second kernel uses one warp per row to combine those partials, quantizes `A/G` with the prototype's upward block-scale selection and threshold E2M1 rounding, and writes BREV words directly. Eight lanes handle each 16-value block. Rows with maximum magnitude at most 16 preserve the prototype's quantization policy. Larger finite rows are normalized into range, rather than clipped at the prototype's approximately 21 maximum. The two-kernel row scaling reads activations twice and adds one launch; both costs are included in the benchmark's quantization measurement.

The activation folded operand represents `A_quant/G`, while the weight folded operand represents `W/128`. The output is therefore `HMMA * 128 * G * weight_scale`. The optional graph weight scale is already a multiplier and is applied once. Input-scale metadata is a calibration hint, as in the existing dynamic CUDA quantizer; dynamic row normalization replaces that hint. Zero rows produce zero. A row containing NaN or infinity receives a NaN row scale and produces NaN outputs explicitly. Very small blocks can quantize to zero at the smallest E4M3 scale; no saturation counter or calibration-quality guarantee is implied. For `M <= 8` and `K <= 16384`, row reduction and packing use one fused 256-thread CTA per row tile, preserving the same finite and scaling rules while removing the separate reduction launch.

## Ownership, capture and memory

GEMM reads the original 36-byte `block_nvfp4` weights directly. Aligned 64-bit loads are used when the row stride permits them; otherwise the same sub-block uses two 32-bit loads. Parallel nibble masks, BREV and PRMT convert both halves to the internal fragment encoding in registers; no repacked device allocation is retained. Resident weight payload is 4.5 bits/value. Readback, partial writes, memset, copies and fallback consumers all use the same original representation. Graph replay reads the current bytes directly and needs no cache generation or preparation event.

The standalone repacker remains available for representation tests. The harness releases its temporary repacked copy before timing and memory readings. Neither that test allocation nor activation and Split-K workspace is part of resident model weight payload.

For N output rows, K columns, M activation rows and S splits:

| Allocation | Payload bytes |
| --- | ---: |
| Original weights | `9*N*K/16` |
| Packed cache | `0` |
| Quantized activations | `9*M*K/16` |
| Row scales | `4*M` |
| Row-max partials | `4*M*chunks`, with 1 <= chunks <= 64 |
| Split-K partials | `4*S*M*N` when S > 1, otherwise 0 |

For `MUL_MAT_ID` with `R = n_expert_used*n_tokens`, the compact activation payload is `9*R*K/16`, row scales are `4*R`, and row-max partials are `4*R*chunks`. Routing needs two `R`-element index maps and `16*(ceil(R/tile)+experts)` bytes of tile specs. The broadcast-input path adds a temporary `9*n_tokens*K/16` token payload, `4*n_tokens` token scales and the token row-max workspace; it removes duplicate quantization work for every expert slot. Skipped slots need no activation payload.

For N=K=4096 resident weights occupy 9 MiB, down from the earlier source-plus-cache total of 18 MiB. For M=1 and S=32, temporary payload is 526628 bytes; for M=128 and S=4, it is 8685056 bytes. A normal M=N=K=4096 harness run reported a 192937984-byte (184 MiB) process free-memory delta. That includes the 9 MiB source weights, M*K F32 and F16 inputs used by the harness, the 9 MiB quantized activation, a 64 MiB output, allocator rounding and the other listed buffers. These are not model-level peak measurements. CUDA allocations, GGML pool rounding, buffer padding, host maps, events, graph storage, model tensors and fallback workspace add overhead. The benchmark prints payload sizes and `cudaMemGetInfo` readings on real hardware.

Activations are still quantized separately for each projection. A cross-operation cache keyed only by input address would be stale when allocator storage is reused or a CUDA Graph replays; safe reuse needs graph-lifetime tracking. Q/K/V reuse, normalization fusion and W4A16 kernels are remaining work.

## Changed files

| File | Purpose |
| --- | --- |
| `ggml/src/ggml-cuda/volta-nvfp4.cu` | SM70 quantization, packing, HMMA, dispatch and workspace wrapper |
| `ggml/src/ggml-cuda/volta-nvfp4.cuh` | Internal launch interfaces shared with the test harness |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | Direct original-weight routing |
| `tests/test-volta-nvfp4.cu` | Independent GPU references, graph/cache checks, dense and MoE benchmarks |
| `tests/test-quantize-fns.cpp` | Exhaustive CPU representation/folding validation |
| `tests/test-backend-ops.cpp` | Dense NVFP4 cases and activation-error accounting |
| `tests/CMakeLists.txt` | CUDA harness build and hardware-unavailable skip handling |
| `scripts/rank_volta_fp4.py` | Prototype rank summary and repeated engine benchmark driver |
| `docs/backend/CUDA-VOLTA-NVFP4.md` | Numerical conventions, limitations, status and reproduction commands |
| `docs/ops.md` | Link to the experimental path's support and validation status |

## Validation and reproduction

Executed in the development environment:

- CUDA 12.4 engine and test builds for SM70 and SM61 succeeded. SM70 object disassembly contains HMMA instructions. A separate SM80 compile also succeeded with the SM70 instruction path excluded.
- `test-quantize-fns -v`: zero failures. The new test checks all 256 scale bytes and every E2M1 code against engine dequantization and independent FP16 embedding/folding equations. Folded values times 128 match exactly.
- Six new CPU backend cases passed with N=67, K=192 and M=1,7,9,17,65,129. This verifies the test graphs and existing CPU reference, not the CUDA implementation.
- `test-volta-nvfp4` passes on Tesla V100-SXM2-16GB (SM70, 80 SMs). The fused and staged quantizers match byte-for-byte across F32/F16, zero, outlier and non-finite rows. The matched-operand relative L2 error remains below `1e-5`.
- Ten `MUL_MAT_ID` cases pass against an independent double-precision reference. They cover broadcast and per-slot inputs, all-skipped routing, uneven hot/cold experts, per-expert scales, direct 8-row execution and the 64, 128 and 192 tile budgets. The largest MoE relative L2 error was `1.13e-07`.

The 2026-12-12 recovery run used the Tesla V100 selected by `CUDA_VISIBLE_DEVICES=1` (80 SMs, 16 GB, 150 W power limit). A separately running `llama-finetune-qlion` process shared that GPU during final validation, so absolute timings from that period have high device-load variance. The earlier stage comparisons ran with much lower contention. GPU 0 was not used and CUDA device order was fixed to PCI order. CPU quantization tests had zero failures; the filtered dense NVFP4 backend suite passed 98/98 cases and the separate W4A4 suite passed 2/2. The expanded CUDA harness and Compute Sanitizer memcheck for M128, M1024 and M4096 passed with zero errors. The MoE-only memcheck reported zero errors and zero leaks. The largest printed matched-operand relative L2 error was 1.25456885e-07. Misaligned contiguous F32/F16 views use scalar reduction loads and have fused/staged regression coverage. The new finite extreme-scale regression first failed on a non-finite output, then passed after restoring the epilogue multiplication order. Sampled benchmark outputs matched the double-precision quantized-operand reference exactly for these deterministic inputs. `GGML_CUDA_DISABLE_GRAPHS=1` passed the full CUDA harness. `GGML_CUDA_HIGH_PRECISION=1` routed a contiguous engine-shaped NVFP4 case through the existing backend fallback successfully. This is not a model-quality measurement.

Controlled comparisons use the same harness, identical deterministic weights and sinusoidal activations, F32 activations, 3 warmups, 30 repetitions, CUDA events and warm cache. Initial original and recovered implementations ran sequentially for each shape; the recovered table was refreshed after the final alignment guard and regression checks. Clocks were not locked, so small differences remain subject to run-to-run variability. The original source is the initial integration snapshot in `/tmp/volta-perf-before/volta-nvfp4.cu`, not the intermediate recovery implementation. `/tmp/volta-resume/original-adapter.cu` adapts its quantizer workspace argument and exposes its original GEMM/reduction stages; `/tmp/volta-resume/original.so` selects those functions with `LD_PRELOAD`. Both runs use the recovered dispatcher to hold Split-K constant and isolate kernel costs. For example, original M1 4096x4096 full latency reproduces the supplied 55.910 us measurement at 56.081 us.

The adapter changes only the full quantization and GEMM/reduction entry points. Its diagnostic kernel/grid label and standalone staged row-max/pack timings still come from the current harness and must not be interpreted as original-kernel metadata. The table reports staged row-max/pack and kernel/reduction times for the recovered implementation only. Original quantization and full timings execute the original kernels. Original source and adapter remain in the paths above; raw measurements and checks are in `volta_bench_results/recovery_20261212/` (ignored `.log` artifacts).

| M | N | K | Split-K | Original quant | Recovered quant | Row max (staged) | Pack (staged) | GEMM kernel | Reduction | Full original | Full recovered | cuBLAS original A |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 4096 | 4096 | 32 | 11.913 | 6.144 | 3.516 | 4.574 | 27.682 | 5.495 | 56.081 | 39.902 | 46.592 |
| 1 | 4096 | 11008 | 32 | 18.807 | 9.660 | 3.584 | 4.574 | 60.961 | 5.495 | 110.865 | 79.121 | 120.900 |
| 8 | 4096 | 4096 | 12 | 12.527 | 6.485 | 3.584 | 5.222 | 31.403 | 4.881 | 59.972 | 43.725 | 54.852 |
| 8 | 4096 | 11008 | 12 | 20.412 | 11.093 | 3.925 | 6.690 | 67.925 | 4.880 | 124.860 | 85.606 | 180.770 |
| 128 | 4096 | 4096 | 4 | 20.992 | 18.432 | 5.837 | 12.561 | 116.907 | 17.374 | 167.799 | 154.078 | 142.199 |
| 128 | 4096 | 11008 | 4 | 49.801 | 39.014 | 9.523 | 27.921 | 289.860 | 17.306 | 387.925 | 352.051 | 330.615 |
| 128 | 11008 | 4096 | 1 | 20.958 | 18.330 | 5.837 | 12.527 | 285.798 | - | 337.271 | 306.041 | 310.135 |
| 128 | 65536 | 4096 | 1 | 21.879 | 20.036 | 6.349 | 13.824 | 1619.661 | - | 1758.344 | 1488.179 | 1805.551 |
| 512 | 4096 | 4096 | 1 | 54.955 | 53.521 | 13.995 | 39.697 | 470.801 | - | 578.867 | 526.848 | 307.337 |
| 1024 | 4096 | 4096 | 1 | 102.946 | 101.137 | 25.600 | 74.684 | 833.536 | - | 1130.018 | 967.100 | 605.047 |
| 4096 | 4096 | 4096 | 1 | 364.954 | 366.422 | 77.380 | 287.539 | 2937.583 | - | 3716.471 | 3248.913 | 2116.813 |

All times are microseconds. Stage times are independent measurements and do not add exactly to full timing. Full timing can benefit from quantization warming the packed activation and differs from standalone GEMM timing. These are single runs of 30-repetition means, not confidence intervals. For fused quantization, row-max and pack columns measure the retained staged comparison, not internal subdivisions of the fused kernel. Conversion, division, block quantization and packing execute inside quantization kernels; no separate F32/F16 conversion buffer or launch exists. F16 input mode rounds the logical input before either reference or kernel sees it. The second cuBLAS line uses the same quantized activation values as W4A4; the first uses the original activation rounded to F16.

The fused small-M kernel repeats the bounded row reduction per 512-value tile to expose parallelism. It removes one launch while retaining dynamic scaling, zero and non-finite behavior. The staged quantizer transposes stores through shared memory. Cooperative warp reduction of its row-max partials cut M128 K11008 packing from 38.912 to 28.809 us in the isolated experiment; bounding row slices reduced its partial workspace from 11264 to 1024 bytes. The final full quantization time is 39.014 us versus the original integration's 49.801 us. Long-K prefill quantization remains slower than the historical prototype's unscaled fast quantizer.

The small-M GEMM follows `~/volta-fp4/compare_decode_direct.cu`: decode operands directly into warp fragments without CTA shared-memory staging. It uses no barriers or empty raster CTAs. The large-M loop follows `gemm_operand1.cu` and `compare_large.cu` OP1 scheduling, retaining compressed global prefetch and XOR-swizzled shared memory. The recovered source uses restricted pointers, bounds-safe 32-bit load indices, compile-time Split-K epilogues and an even-width vector-store branch outside the epilogue loops. Odd widths retain scalar stores, including odd-stride rows where float2 stores would be misaligned. Partial tiles and uneven K partitions retain bounds checks; a bounds-free specialization was not retained without measured benefit.

SM70 compiler resource inspection with CUDA 12.4, `-O3 -use_fast_math`:

| Kernel | Registers/thread | Shared bytes/CTA | Spill/local bytes |
| --- | ---: | ---: | ---: |
| Original 8x32x32 GEMM | 62 | 2560 | 0 |
| Recovered 8x32x16 direct Split-K | 38 | 0 | 0 |
| Recovered fused F32/F16 quantization | 32 | 68 | 0 |
| Recovered staged quantization, 8x4 layout | 29 | 320 | 0 |
| Recovered row-max reduction | 34 | 32 | 0 |
| Original 64x128x64 GEMM | 106 | 24576 | 0 |
| Direct 64x64x32, unroll 2, non-Split-K | 72 | 8448 | 0 |
| Direct 64x64x32, unroll 4, non-Split-K | 74 | 8448 | 0 |
| Direct 64x128x64, unroll 1, non-Split-K | 86 | 24832 | 0 |
| Direct 64x128x64, unroll 1, Split-K | 101 | 24576 | 0 |
| Validated prototype `compare_large`, packed BREV variant | 77 | 24576 | 0 |

SASS contains native HMMA instructions. The direct 128x64x64 tile uses 78 registers and 25088 shared bytes per CTA; the direct 192x64x64 tile uses 78 registers and 33536 shared bytes. Their static bounds are about three and two CTAs per SM by registers and shared memory, respectively. The 64x64x32 unroll-4 tile uses 74 registers and 8448 shared bytes and can reach six CTAs by the register bound. These are occupancy bounds, not measured active-warp counters. Nsight Compute returned `ERR_NVGPUCTRPERM`; no stall or throughput counter measurements are claimed.

The selected kernel, grid, threads, raster group, Split-K, row-max chunks and payload workspace are printed by the harness. M1 uses 32/32/16/8 splits at (N,K)=(4096,4096)/(4096,11008)/(11008,4096)/(65536,4096). The heuristic includes M, N, K, tile count, an actual-device SM count cap of 256 CTAs/SM, a nonempty K-partition bound, and an 8 MiB reduction-workspace cap. Engine dispatch passes the device SM count; host-only tests use the V100 default of 80. These are empirical candidates, not device-independent optima. At M128 N65536, selecting one split avoids an expensive large reduction workspace.

Full large-prefill W4A4 remains slower than cuBLAS. Falling back to F16 would change an explicit Q4 activation request and require expanded weights, so the existing precision and allocation-failure fallbacks are preserved. The historical recovery measurements above used the earlier cache implementation. The direct path below keeps the original 4.5 bpw weight bytes and allocates no packed weight copy.

The M=N=K=4096 stage comparison uses the same deterministic operands, F32 activations, 3 warmups, 30 repetitions and warm cache. The temporary packed rows use the same engine harness but release their duplicate allocation before timing or memory readings. They identify the remaining cost of direct decode; they are not a proposed resident layout.

| Variant | GEMM (us) | Full (us) |
| --- | ---: | ---: |
| Original direct 64x128x64 | 4121-4124 | 4487-4489 |
| Final direct 128x64x64 | 3386-3392 | 3747-3750 |
| Final direct 192x64x64 | 3215-3231 | 3551-3594 |
| Temporary packed 128x64x64 | 3199 | 3532 |
| Temporary packed 192x64x64 | 3113 | 3450 |
| Historical packed 64x128x64 target | 2937 | 3249 |

At M=N=K=4096, the final direct dispatch recovers about 74 to 75 percent of the measured regression from the 4486.69 us direct implementation toward the 3248.91 us historical target. The GEMM stage improves by about 21.6 to 22.0 percent. The remaining full-latency gap to the historical packed target is 302 to 345 us. Controlled temporary-cache runs show only 102 to 117 us of that gap in direct decode itself. The rest follows from the different tile schedule, shared-memory staging and the load issue pressure of repeatedly fetching the 4.5 bpw source in each CTA. Deferring nibble decode, changing scale loads, changing global coalescing and rescheduling the loop did not close the gap. Increasing M reuse did: from the original direct tile to 128x64x64 cut GEMM time by roughly 700 us, and 192x64x64 removed another 180 to 220 us.

Final direct dispatch was also compared against the saved 64x128x64 binary in interleaved A/B runs. Both variants used the same raw-weight tensor and harness while GPU 1 was heavily shared. The absolute medians are therefore useful only for this controlled comparison:

| M | N | K | Old GEMM (us) | Final GEMM (us) | GEMM improvement | Old full (us) | Final full (us) | Full improvement |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 256 | 4096 | 4096 | 759.672 | 631.364 | 16.9% | 789.026 | 742.912 | 5.8% |
| 512 | 4096 | 4096 | 1498.999 | 1350.588 | 9.9% | 1544.328 | 1409.536 | 8.7% |
| 1024 | 4096 | 4096 | 2479.855 | 2231.842 | 10.0% | 2965.231 | 2449.988 | 17.4% |
| 2048 | 4096 | 4096 | 4990.601 | 4067.533 | 18.5% | 5442.492 | 4191.334 | 23.0% |
| 4096 | 4096 | 4096 | 9403.562 | 7140.727 | 24.1% | 10041.412 | 8375.467 | 16.6% |
| 512 | 11008 | 4096 | 3210.786 | 2754.219 | 14.2% | 3606.323 | 2938.504 | 18.5% |
| 1024 | 4096 | 11008 | 6398.123 | 5565.884 | 13.0% | 7154.517 | 6413.995 | 10.4% |

Decode latency remains low through the direct 8x32x16 Split-K path. In the lower-contention stage run, M1/N=K=4096 full latency was 39.902 us and M8 was 43.725 us. M128/N=K=4096 measured 194.935-195.038 us across three runs. At M4096, activation quantization was 361 to 366 us, or about 10 percent of full latency. At M1024 it was about 101 us in the lower-contention run. The fused path avoids the second launch for M<=8; the staged path reads activations once for row maxima and once for packing. This scaling and quantization overhead remains visible, but it is smaller than the large-M direct-load cost.

CUDA Graph capture and repeated replay passed for F32 and F16 at M1, M8, M128, M1024 and M4096. Graph and non-graph sampled outputs matched the same quantized-operand reference. The full harness also passed with CUDA Graphs disabled. The path is used only when the graph requests Q4 activations. `GGML_CUDA_HIGH_PRECISION=1` disables the new path, and a contiguous engine-shaped NVFP4 case then passed through the existing backend fallback. Unsupported layouts retain the existing backend paths. No model evaluation had been run at that stage. The later model smoke measurements and their quality limitations are reported below.

Build and run the checks:

```sh
cmake -S . -B build-volta -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DLLAMA_BUILD_TESTS=ON
cmake --build build-volta --target test-volta-nvfp4 test-quantize-fns test-backend-ops -j4
env CUDA_VISIBLE_DEVICES=1 build-volta/bin/test-quantize-fns -v
env CUDA_VISIBLE_DEVICES=1 ctest --test-dir build-volta -R '^test-volta-nvfp4$' --output-on-failure
env CUDA_VISIBLE_DEVICES=1 build-volta/bin/test-backend-ops test -b CUDA0 -o MUL_MAT -p 'type_a=nvfp4'
env CUDA_VISIBLE_DEVICES=1 build-volta/bin/test-backend-ops test -b CUDA0 -o MUL_MAT_W4A4 -p 'type_a=nvfp4'
env CUDA_VISIBLE_DEVICES=1 build-volta/bin/test-backend-ops test -b CUDA0 -o MUL_MAT_ID_W4A4
```

The CUDA harness independently builds reference BREV words, searches E4M3 scales and E2M1 levels, checks F32/F16 quantizer bytes, and tests GEMM against a double-precision CPU product of the same logical quantized operands. Its kernel relative-L2 bound is 1e-5. It exercises zero/outlier/non-finite rows, every weight scale byte, odd output widths, partial tiles, Split-K and non-Split-K. The backend test additionally exercises graph warmup/replay, changing activations, partial weight writes, memset and original-format readback. The general backend comparison allows activation quantization error separately; it is not a relaxed kernel-accuracy test.

Representative projection timing commands, after the CUDA assertions pass:

```sh
env CUDA_VISIBLE_DEVICES=1 build-volta/bin/test-volta-nvfp4 --bench 1 4096 4096
env CUDA_VISIBLE_DEVICES=1 build-volta/bin/test-volta-nvfp4 --bench 8 4096 11008
env CUDA_VISIBLE_DEVICES=1 build-volta/bin/test-volta-nvfp4 --bench 128 4096 4096
env CUDA_VISIBLE_DEVICES=1 build-volta/bin/test-volta-nvfp4 --bench 128 11008 4096
env CUDA_VISIBLE_DEVICES=1 build-volta/bin/test-volta-nvfp4 --bench 128 65536 4096
```

These use deterministic sinusoidal activations and matched logical weights. Weight repacking is not used during W4A4 execution. Set `VOLTA_BENCH_F16=1` for F16 inputs, `VOLTA_BENCH_GRAPH=1` for graph timing, or `COLD_CACHE=1` to read a 64 MiB eviction buffer before each sample outside the timed interval. Run GPU experiments sequentially. `VOLTA_BENCH_ONLY=1` skips the correctness preamble for profiling after validation has passed. Quantizer and GEMM/reduction stage timings, full latency, both cuBLAS baselines, sampled numerical error and workspace sizes are printed.

```sh
env CUDA_VISIBLE_DEVICES=1 build-volta/bin/test-volta-nvfp4
env CUDA_VISIBLE_DEVICES=1 VOLTA_MMID_ONLY=1 build-volta/bin/test-volta-nvfp4
env CUDA_VISIBLE_DEVICES=1 VOLTA_BENCH_ONLY=1 VOLTA_BENCH_F16=1 build-volta/bin/test-volta-nvfp4 --bench 1 4096 4096
env CUDA_VISIBLE_DEVICES=1 VOLTA_BENCH_ONLY=1 VOLTA_BENCH_GRAPH=1 build-volta/bin/test-volta-nvfp4 --bench 1 4096 4096
env CUDA_VISIBLE_DEVICES=1 VOLTA_BENCH_ONLY=1 build-volta/bin/test-volta-nvfp4 --bench-mmid 512 128 8 4096 4096 1 0
env CUDA_VISIBLE_DEVICES=1 VOLTA_BENCH_ONLY=1 build-volta/bin/test-volta-nvfp4 --bench-mmid-fallback 512 128 8 4096 4096 1 0
env CUDA_VISIBLE_DEVICES=1 VOLTA_BENCH_ONLY=1 COLD_CACHE=1 build-volta/bin/test-volta-nvfp4 --bench 8 4096 4096
env CUDA_VISIBLE_DEVICES=1 VOLTA_BENCH_ONLY=1 compute-sanitizer --tool memcheck --error-exitcode 1 build-volta/bin/test-volta-nvfp4 --bench 1024 4096 4096
env CUDA_VISIBLE_DEVICES=1 VOLTA_MMID_ONLY=1 compute-sanitizer --tool memcheck --leak-check full --error-exitcode 1 build-volta/bin/test-volta-nvfp4
env CUDA_VISIBLE_DEVICES=1 VOLTA_BENCH_ONLY=1 ncu --kernel-name 'regex:gemm_8x32_direct' --launch-count 1 --set full build-volta/bin/test-volta-nvfp4 --bench 1 4096 4096
volta_object=build-volta/ggml/src/ggml-cuda/CMakeFiles/ggml-cuda.dir/volta-nvfp4.cu.o
cuobjdump --dump-resource-usage "$volta_object"
cuobjdump --dump-sass "$volta_object" > /tmp/volta.sass
```

The direct-load validation run passed on GPU 1 with `CUDA_VISIBLE_DEVICES=1`. The CUDA harness, backend graph/replay checks, original-format readback and Split-K paths all passed. The largest matched-operand relative L2 error was 1.25456885e-07. `test-quantize-fns -v` reported zero failures. The warm F32 benchmark results are listed above; GPU 0 was not used.

## MoE measurements

Full-op timings below are medians of three processes, each with three warmups and twenty repeated graph computes. The model is NVFP4 weights with 128 experts, `n_expert_used=8`, `N=K=4096`, and F32 activations. `bcast=1` is the gate/up shape; `bcast=0` is the down shape. `skew=1` sends most token slots to one expert. The fallback is the existing W4A8 `GGML_PREC_Q8` backend. The existing backend aborted for the one-token case, so that row uses `GGML_CUDA_HIGH_PRECISION=1`.

| Tokens | Shape | Direct us | Fallback us | Ratio |
| ---: | --- | ---: | ---: | ---: |
| 1 | bcast | 462.0 | 1890.2 (high precision) | 4.09x |
| 16 | bcast | 3675.0 | 3208.8 | 0.87x |
| 128 | bcast | 6340.1 | 9946.6 | 1.57x |
| 512 | bcast | 7976.4 | 15926.5 | 2.00x |
| 2048 | bcast | 14440.7 | 43885.4 | 3.04x |
| 4096 | bcast | 36947.5 | 55020.2 | 1.49x |
| 512 | down | 8203.4 | 15994.5 | 1.95x |
| 512 | bcast, skew | 8401.0 | 16219.2 | 1.93x |

The 16-token row is the only regression in this historical table. The follow-up below localizes the gap to grouped GEMM; the earlier bandwidth-bound attribution was not established by hardware counters. The direct path has no host synchronization, no per-expert launch and no persistent weight cache. The shared finetune process made absolute timings noisy; the historical direct and fallback runs were interleaved in the same period and the table uses per-kind medians.

## Small-batch follow-up (2026-12-12)

The focused follow-up used physical GPU 1, UUID `GPU-273978e4-75bc-9522-1b04-2f7314704d05`, with QLion left running. QLion occupied about 14.1 GiB, utilization was usually 99-100%, and sampled SM clocks were 997 MHz. Microbenchmarks selected only `CUDA_VISIBLE_DEVICES=1` with PCI device ordering. Model runs additionally selected `--device CUDA0`, disabled automatic CPU-operation offload, and kept the tied BF16 output embedding on CPU. Earlier model trials with automatic device selection are excluded because CUDA visibility does not restrict Vulkan devices.

At 16 tokens, 128 experts, 8 selected experts and N=K=4096, the deterministic routing pattern touches 73 experts: 30 receive one row, 31 receive two rows and 12 receive three rows. The useful row fraction of their 8-row tiles is 128/(73*8), or 21.9%. The dynamic kernel reserves 103 registers/thread and 8704 shared bytes per 128-thread CTA; its small-expert branch runs two warps and leaves two inactive. These are launch resources and static utilization facts, not measured occupancy.

Nsight Systems captured 23 executions per stage, including graph replay. Times below are mean GPU kernel durations in microseconds from separate, contended direct and fallback captures. They are not uncontended hardware limits or an end-to-end paired speed ratio.

| Stage | Direct | Existing W4A8 |
| --- | ---: | ---: |
| Routing helper | 6.26 | 6.21 |
| Row maximum | 4.98 | included in quantization |
| Activation quantization | 7.00 | 5.52 |
| Activation scatter | 36.51 | included in quantization |
| Grouped GEMM | 6385.07 | 4907.59 |

Grouped GEMM accounts for over 99% of measured direct-path kernel time. Routing, quantization and scatter do not explain the millisecond gap. Direct small-expert weight reads are strided across output rows and repeated across K fragments. Nsight Compute returned `ERR_NVGPUCTRPERM`, so memory throughput, cache hit rates, memory stalls and achieved occupancy were not measured. The evidence does not distinguish a bandwidth limit from memory latency, decode instruction cost or their interaction with inactive warps.

Three bounded candidates were compared against the saved original library and existing W4A8 in three interleaved processes per kind, reversing order in the middle round. Each process retained the existing three warmups and twenty graph computes. The synthetic benchmark uses zero-filled weights, so these are performance experiments; nonzero correctness is covered separately.

| Candidate | Original median us | Candidate median us | W4A8 median us |
| --- | ---: | ---: | ---: |
| Existing standalone 8-row dispatch for the sparse case | 8754.98 | 14653.82 | 7799.61 |
| Existing shared-memory 16-row tile for small experts | 8877.19 | 13260.35 | 8389.47 |
| One-fragment weight prefetch | 8332.55 | 8257.17 | 8429.94 |

The first two candidates regressed. The third changed the median by less than 1%, within contention variability, and did not establish a gain. All three were reverted; the direct-load implementation is byte-identical to the pre-investigation snapshot. There is no retained small-batch performance change.

The independent single-token W4A8 abort was a graph activation-cache pointer bug in `mmvq.cu`. Capture selected persistent `src1_q8_1_data`, but quantization received `src1_q8_1.get()` from an unallocated temporary. Compute Sanitizer reported near-null writes in `quantize_q8_1<float>` before the fix. The quantizer now receives the selected pointer. Nonzero broadcast and per-slot cases pass with relative L2 errors 0.00192 and 0.00425 against the unquantized-activation reference, with zero sanitizer errors. They also pass with graphs disabled and are included in the default harness. The full harness, dense NVFP4 98/98, dense W4A4 2/2 and MoE W4A4 4/4 backend checks pass. The fallback cases use valid scale bytes; malformed-scale compatibility checks remain on the direct path.

## Actual model smoke validation (2026-12-12)

The requested BF16 file still exists at `/mnt/openwebui/AIKAR/Lumen-4-Pulsar/Gemma-4-26B-BF16.gguf`; its metadata names Lumen 4 Pulsar. No requantization of the Q4/Q8 release and no NVIDIA model download was used. The offline conversion at `/tmp/moe-investigation/convert.py` reads the BF16 file, uses the existing C reference NVFP4 quantizer, preserves other tensors and metadata, and preserves existing per-expert scale factors. Each converted tensor is normalized by `amax/1024` before quantization; this multiplier is stored in its scalar or per-expert external scale, multiplied by any original external scale. This is a reference weight-only conversion, not NVIDIA-calibrated NVFP4.

The output is `/tmp/moe-investigation/Gemma-4-26B-NVFP4.gguf`, 15,310,233,280 bytes. Its 215 NVFP4 tensors contain 24,483,430,400 values in 13,771,929,600 bytes, exactly 4.5 bits/value. The tied embedding remains BF16 and other unconverted tensors remain unchanged. Samples from all 215 converted tensors were finite; sampled weight relative L2 error had median 0.09452 and maximum 0.09712 against the BF16 values. This checks representation and weight error, not model quality.

QLion remained running. There was insufficient free VRAM for the full model. The retained model results use physical GPU 1 exclusively, selected with `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1` and `--device CUDA0`. `-ngl 3` assigns two transformer layers and the output layer; the tied output embedding is explicitly placed on CPU with `-ot token_embd.weight=CPU`, and automatic CPU-operation offload is disabled. The other 28 transformer layers execute on CPU. These are partial-offload, contended results, not fully resident GPU throughput. Earlier automatic-device trials are excluded.

`llama-bench` used 8 CPU threads, batch/ubatch 128, flash attention, mmap, no weight repacking and three repetitions. The table reports its mean tok/s and sample standard deviation. Process VRAM was sampled through NVML using `nvidia-smi -i 1` approximately every 0.25 seconds, excluding QLion's separate PID; short allocation peaks may be missed.

| Path | pp16 tok/s | pp128 tok/s | tg16 tok/s | Observed benchmark peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Existing backend | 14.485 +/- 0.162 | 15.790 +/- 0.022 | 7.031 +/- 0.164 | 1373 |
| Volta opt-in | 14.277 +/- 0.104 | 15.815 +/- 0.073 | 6.697 +/- 0.156 | 1319 |

Perplexity used `/home/user/wiki.test.raw` (SHA256 `173c87a53759e0201f33e0ccf978e510c2042d7f2cb78229d9a50d79b9e7dd08`), context/batch 512, ubatch 128, 8 CPU threads and one chunk. This scores 255 positions in the latter half of the first context and is a short smoke test, not a corpus quality result. All settings and raw outputs are in `/tmp/moe-investigation/run_model.py` and the corresponding `*-cuda1-cpuhead-noop` files.

| Weights / execution | PPL | Printed PPL uncertainty | Observed process peak MiB |
| --- | ---: | ---: | ---: |
| Original BF16, CPU | 91894.8190 | 48313.79682 | 315 |
| NVFP4, CPU | 103161.9861 | 55398.53105 | 315 |
| NVFP4, existing GPU backend, partial offload | 97230.0531 | 52291.17949 | 1377 |
| NVFP4, Volta opt-in, same partial offload | 200414.7358 | 110403.15292 | 1323 |

The original BF16 baseline is already abnormally poor under this runtime and workload. The conversion adds error, and the Volta activation path further worsens this smoke result. Kernel matched-operand correctness does not establish acceptable model quality. Model quality validation has failed; the experiment does not identify whether the poor baseline originates in checkpoint/export compatibility or the runtime. No default activation or performance dispatch change was made. A compatible, verified baseline and further activation-quality analysis are required before enabling the path.

An actual-model Nsight Systems trace with explicit CUDA-only placement contains 16 `gemm_8x32_id_direct`, 4 `gemm_id_dynamic<64,128>`, 39 dense `gemm_8x32_direct<true>` and 16 dense `gemm<16,64,32,...>` executions, plus fused/staged quantizers, routing, scatter and reduction kernels. Only CUDA logical device 0 executed kernels; the monitored test PID used physical GPU 1 UUID `GPU-273978e4-75bc-9522-1b04-2f7314704d05`. This verifies actual dispatch, rather than inferring it from the GGUF type. The trace and extracted names are `/tmp/moe-investigation/profile-direct-ngl3-cuda1-cpuhead-noop.nsys-rep` and `model-kernels.json`.

## Model validation commands

With a local compatible NVFP4 model, compare the opt-in against the existing backend and a matched-weight high-precision reference in separate processes:

```sh
model_nvfp4=/path/to/local-model.gguf
env CUDA_VISIBLE_DEVICES=1 build-volta/bin/llama-bench -m "$model_nvfp4" -ngl 99 -p 512 -n 128 -r 5
env CUDA_VISIBLE_DEVICES=1 GGML_CUDA_NVFP4_VOLTA=1 build-volta/bin/llama-bench -m "$model_nvfp4" -ngl 99 -p 512 -n 128 -r 5
env CUDA_VISIBLE_DEVICES=1 GGML_CUDA_HIGH_PRECISION=1 build-volta/bin/llama-bench -m "$model_nvfp4" -ngl 99 -p 512 -n 128 -r 5
env CUDA_VISIBLE_DEVICES=1 GGML_CUDA_NVFP4_VOLTA=1 build-volta/bin/llama-perplexity -m "$model_nvfp4" -ngl 99 -f /path/to/evaluation.txt
env CUDA_VISIBLE_DEVICES=1 GGML_CUDA_HIGH_PRECISION=1 build-volta/bin/llama-perplexity -m "$model_nvfp4" -ngl 99 -f /path/to/evaluation.txt
```

Build `llama-bench`, `llama-cli` and `llama-perplexity` targets for these commands. Keep weights and evaluation text identical; compare to the original higher-precision checkpoint separately to isolate weight quantization error. Profile actual selected kernels, compare logits and deterministic generation, measure peak GPU memory, and investigate model-quality regressions before enabling this path by default.

## Prototype rank summary and direct-weight revision

Reproduce the best setting for each method and M with `python3 scripts/rank_volta_fp4.py ../volta-fp4`. The script runs the prototype's own rank scripts and reports their first ranked entry per shape. With `--engine-only --engine-binary ... --shape MxNxK --rounds N`, it also runs the engine harness repeatedly and prints median row-max, quantize, GEMM, full latency and matched-operand error. The script requires `CUDA_VISIBLE_DEVICES=1`.

Historical prototype results; these are not measurements of the engine.

| Method | M | Best setting | FP4 TFLOPS | FP16 TFLOPS |
| --- | ---: | --- | ---: | ---: |
| rank | fixed | `R=32, C=2, T=256, U=2` | 77.348 | 77.807 |
| rank_direct | 128 | `m32_n64_wm2_wn2_u4` | 17.127 | 12.856 |
| rank_direct | 1024 | `m16_n128_wm2_wn4_u2` | 31.819 | 24.269 |
| rank_direct | 4096 | `m32_n64_wm4_wn2_u1` | 32.736 | 35.341 |
| rank_early | 1024 | `k32_p1_e0_c-1` | 44.940 | 40.667 |
| rank_early | 4096 | `k32_p1_e0_c100` | 46.740 | 38.532 |
| rank_fast | 128 | `m64_n64_k32_p2_u4_s0_l0` | 30.013 | 28.037 |
| rank_fast | 1024 | `m64_n64_k32_p1_u4_s0_l1` | 44.177 | 37.256 |
| rank_fast | 4096 | `m64_n128_k64_p1_u2_s0_l0` | 45.821 | 39.589 |
| rank_operand | 128 | `m64_n64_k32_u4_opbase` | 30.504 | 30.197 |
| rank_operand | 1024 | `m64_n64_k32_u2_op2` | 44.904 | 40.130 |
| rank_operand | 4096 | `m64_n128_k64_u1_op1` | 47.620 | 41.588 |
| rank_pipeline | 128 | `m64_n64_k32_wm2_wn2_p2_u4` | 28.659 | 24.329 |
| rank_pipeline | 1024 | `m64_n64_k32_wm2_wn2_p1_u4` | 42.151 | 38.742 |
| rank_pipeline | 4096 | `m64_n128_k64_wm2_wn2_p1_u4` | 43.013 | 38.380 |
| rank_raster | 128 | `m64_n128_k64_wm2_wn2_p1_u2_g16_lb0` | 29.249 | 27.034 |
| rank_raster | 1024 | `m64_n64_k32_wm2_wn2_p1_u4_g32_lb0` | 41.851 | 39.508 |
| rank_raster | 4096 | `m64_n128_k64_wm2_wn2_p1_u2_g8_lb0` | 46.087 | 40.731 |
| rank_raster_fast | 128 | `m64_n64_k32_u4_g2_lb5` | 29.548 | 29.239 |
| rank_raster_fast | 1024 | `m64_n64_k32_u4_g2_lb0` | 44.023 | 39.227 |
| rank_raster_fast | 4096 | `m64_n64_k32_u4_g8_lb0` | 46.092 | 39.257 |
| rank_register | 128 | `m64_n64_k64_wm1_wn2` | 21.760 | 20.155 |
| rank_register | 1024 | `m64_n128_k64_wm2_wn2` | 36.611 | 36.861 |
| rank_register | 4096 | `m64_n128_k64_wm2_wn2` | 37.743 | 36.833 |
| rank_swizzle | 128 | `v228_m64_n64_k32_p2_u4` | 30.067 | 28.074 |
| rank_swizzle | 1024 | `v228_m64_n64_k32_p1_u4` | 43.954 | 36.629 |
| rank_swizzle | 4096 | `v228_m64_n64_k32_p1_u4` | 45.832 | 38.239 |
| rank_vector | 128 | `v32_m64_n64_k32_wm2_wn2_p2_u4` | 28.630 | 24.259 |
| rank_vector | 1024 | `v32_m64_n64_k32_wm2_wn2_p1_u4` | 42.455 | 38.688 |
| rank_vector | 4096 | `v32_m64_n128_k64_wm2_wn2_p1_u4` | 42.898 | 38.790 |

The initial rank winners informed the candidate schedule, but direct engine A/B runs selected the final dispatch because the prototype cache layout differs from the serialized engine layout. M128 uses 64x64x32 with unroll 4; M1024 and intermediate prefill use 128x64x64; M2048 and larger use 192x64x64. Direct source loads replace the duplicate cache, with packed nibble conversion in registers.

The direct-weight revision passed the SM70 build and the full GPU harness on Tesla V100-SXM2-16GB. `test-quantize-fns -v` reported zero failures. The harness covered quantization, GEMM, Split-K, graph replay, mutation, memset and readback. Compute Sanitizer reported zero errors for M128, M1024 and M4096. The filtered dense NVFP4 MUL_MAT suite passed 98/98 cases and the W4A4 suite passed 2/2 cases. That stage established kernel and graph correctness, the presented latency and temporary memory payload. The later partial-offload model smoke results above verify dispatch and report throughput and observed process VRAM, but fail the quality gate. Hardware occupancy and memory counters remain unavailable.

Direct-weight SM70 object resource inspection (`cuobjdump --dump-resource-usage`) found no local/stack allocation. The 8x32 direct GEMM uses 39 registers without Split-K and 40 with Split-K and no shared memory. The 64x64x32 unroll-4 GEMM uses 74 registers and 8448 shared bytes. The 128x64x64 non-Split-K GEMM uses 78 registers and 25088 shared bytes. The 192x64x64 non-Split-K GEMM uses 78 registers and 33536 shared bytes. The MoE `gemm_id_dynamic` kernels use 103 registers for the 64 and 128 row budgets and 122 registers for the 192 row budget, with no local or stack allocation. Their dynamic shared-memory payloads are 8704, 25600 and 34304 bytes. These compiler resource counts are not measured occupancy or latency.
