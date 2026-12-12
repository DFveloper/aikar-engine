# Volta Q4_0 W4A4-G16

Set `GGML_CUDA_Q4_G16=1` before starting the process to enable the experimental path. The default uses the engine's standard CUDA dispatch. Existing Q4_0 GGUF files work directly.

The path handles ordinary two-dimensional Q4_0 × FP32 matrix products with 1 or 8 activation rows on NVIDIA SM70. All three tensors must reside in ordinary CUDA buffers on the executing device, with native element strides and aligned pointers and row strides. Row-strided views and incomplete output tiles are supported. MoE expert routing, tensor-split buffers, higher-dimensional batches, explicit precision and operation hints, other activation types, and other batch sizes use existing dispatch. CUDA virtual memory management must be available for the stream-local scratch pool.

A CUDA kernel quantizes FP32 input with a signed FP16 scale for each group of 16 values. The scale follows the largest-magnitude value, with ties resolved by the first element. Blocks pack two groups into 20 bytes in Q4_0 nibble order. Non-finite input elements are treated as zero, and scales outside the FP16 finite range saturate. B1 uses signed activation bytes for decode. B3 shares each weight decode and weight-sum correction across eight tokens. Both use signed DP4A and FP32 accumulation. Q4_0 weight storage is read directly.

Eligible adjacent matrix products with the same input can share a temporary activation buffer when both execute on the same stream. Quantization and both consumers are recorded in execution order during CUDA Graph capture. Scratch requested per quantization is `20 * M * (K / 32)` bytes.

A4 activation changes model outputs. Test quality and throughput with the intended model, prompts, and batch sizes before enabling it in production.

Run the CUDA correctness test with `ctest --test-dir build -R '^test-volta-q4-g16$' --output-on-failure`. For event timings on the selected V100, run `build/bin/test-volta-q4-g16 bench` in separate processes with the option set to `0` and `1`.

## Phase 2 measurements

Set both `GGML_CUDA_Q4_G16=1` and `GGML_CUDA_Q4_G16_MOE=1` to measure the routed B1 candidate. The second variable is off by default. The candidate accepts up to eight tokens for ordinary Q4_0 expert matrix products and uses one routed B1 launch per projection. It supports strided activation and ID tensors. Adjacent eligible gate and up projections share the quantization buffer when scheduling permits. Expert-offset and pre-fused reductions retain their existing paths.

Measurements used a single V100-SXM2 16GB and `gemma-4-26B-A4B-it-qat-heretic-Q4_0.gguf`, with `-b 2048 -ub 1024 -fa on -r 5`. Values are median / mean ± sample standard deviation in tok/s. Clocks were sampled under the same GPU power policy and were not locked.

| Graphs | Test | W4A8 | Phase 1 G16 | Routed G16 candidate |
| --- | --- | ---: | ---: | ---: |
| on | PP64 | 1095.55 / 1086.08 ± 31.71 | 1096.21 / 1080.58 ± 47.92 | 1095.84 / 1087.14 ± 32.58 |
| on | PP512 | 2423.39 / 2416.89 ± 27.17 | 2420.10 / 2412.93 ± 28.22 | 2417.27 / 2412.39 ± 29.36 |
| on | PP1024 | 2815.60 / 2814.75 ± 11.72 | 2821.25 / 2815.86 ± 16.50 | 2818.61 / 2815.23 ± 13.87 |
| on | PP2048 | 2569.30 / 2565.63 ± 10.53 | 2565.35 / 2563.23 ± 8.68 | 2567.32 / 2564.76 ± 8.45 |
| on | PP6000 | 1995.22 / 1996.25 ± 2.34 | 1994.97 / 1995.52 ± 1.18 | 1994.15 / 1994.69 ± 1.90 |
| on | TG128 | 100.50 / 100.37 ± 0.31 | 102.50 / 102.38 ± 0.21 | 102.23 / 102.13 ± 0.24 |
| off | PP64 | 1100.99 / 1097.14 ± 6.72 | 1097.45 / 1094.42 ± 6.96 | 1100.79 / 1096.76 ± 7.07 |
| off | PP512 | 2414.99 / 2415.20 ± 11.03 | 2408.96 / 2410.62 ± 10.15 | 2413.91 / 2414.89 ± 11.61 |
| off | PP1024 | 2811.14 / 2809.88 ± 5.73 | 2799.49 / 2801.30 ± 10.45 | 2813.44 / 2811.23 ± 7.12 |
| off | PP2048 | 2568.13 / 2567.80 ± 2.65 | 2558.59 / 2558.07 ± 3.67 | 2563.02 / 2563.57 ± 3.75 |
| off | PP6000 | 1998.05 / 1997.35 ± 1.91 | 1995.88 / 1996.50 ± 2.01 | 1994.66 / 1995.18 ± 1.86 |
| off | TG128 | 97.95 / 97.88 ± 0.28 | 101.34 / 101.31 ± 0.07 | 101.08 / 100.99 ± 0.21 |

Sampled peak device memory in MiB, ordered W4A8 / Phase 1 / routed candidate:

- Graphs on — 15830 / 15830 / 15830
- Graphs off — 15802 / 15802 / 15802

The standalone dense B3 tile experiment staged 8 × 8 activation blocks in shared memory. Its CUDA event medians include quantization, with N=8192 and K=4096. Engine dispatch stayed on the existing path for these shapes.

| M | Engine default (µs) | Shared B3 (µs) |
| ---: | ---: | ---: |
| 2 | 32.461 | 75.435 |
| 4 | 44.834 | 76.271 |
| 8 | 69.803 | 78.029 |
| 16 | 117.675 | 131.447 |
| 32 | 170.769 | 252.297 |
| 64 | 308.531 | 532.992 |
| 128 | 626.978 | 1087.420 |
| 256 | 691.626 | 2165.146 |
| 512 | 1049.975 | 4333.551 |
| 1024 | 1778.330 | 8709.495 |

A PP1024 routing sample had 2,574 nonempty expert groups across 30 layers. The nonempty group size p10/p50/p90/p99/max was 1/19/275/854/1022, and 923 groups contained at most eight tokens. The sample used pseudorandom tokens matching the benchmark workload class.

In an Nsight Systems PP1024 and TG24 trace, routed G16 replaced 752 MMVQ launches. Its matmuls took 22.37 ms and its extra quantization took 2.70 ms. The replaced MMVQ work took 24.96 ms. The existing engine MMQ kernels still accounted for 331.60 ms of GPU execution in the routed candidate trace. The routed B1 kernel used 30 registers and the dense shared-memory prototype used 56 registers and 1,280 bytes of shared memory. Both compiled with zero spills.

On four WikiText chunks with context 1024 and ubatch 1024, direct W4A8 PPL was 1784.91 ± 213.18. The candidate returned the same direct PPL and KLD rounded to zero because these prefill shapes stayed on the existing path. W4A8 compared with its own saved logits also reported KLD rounded to zero, but reconstructed PPL was 1526.00. The KLD file clips stored logits below the row maximum minus 16 before quantizing them. Report direct PPL from each run for this model. The clipping explains the discrepancy with reconstructed PPL. The source of the high direct baseline PPL remains open.

Nsight Compute could not access the hardware performance counters. The sampled DRAM throughput, executed DP4A rate, achieved occupancy, and shared-memory bank conflict counters are unavailable.


## NVFP4 MMA reuse experiment

The additional opt-in `GGML_CUDA_Q4_G16_MMA=1`, together with `GGML_CUDA_Q4_G16=1`, enables the experimental Tensor Core implementation for dense M >= 16 and eligible routed inputs with more than eight tokens. This option forces the candidate for comparison. Throughput measurements below do not justify automatic production selection. The existing DP4A B1/B3 dispatch handles decode.

The implementation in `volta-q4-g16-mma.cuh` follows the existing NVFP4 tile and register prefetch schedule. A warp owns 16 x 64 outputs, with WM=2 and WN=2. The shared operand tiles use `uint4[BK/8][BM]` and `uint4[BK/8][64]`. Weight rows use `row ^ (((row >> 3) & 1) << 2)` before shared-memory access. BK=64 alternates two activation fragments around the FP16 `mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32` instructions. The next compressed K tile is loaded into registers before computing the current tile, then committed after a block barrier.

The weight loader reads the original 18-byte Q4_0 block once per 32 values. Packed half2 subtraction converts unsigned codes to [-8, 7], and half2 multiplication folds the weight scale or the corresponding G16 scale into each operand. The activation quantizer writes the existing 20-byte G16 blocks in K-block-major order for coalesced tile loads. The low and high groups retain separate signed FP16 scales. All expanded operands remain in registers or shared memory. Tensor Core operands incur FP16 multiplication rounding in addition to A4 activation quantization. Scales that can overflow the expanded FP16 operand trigger a tile-local DP4A recomputation.

Dense tiles are 64x64x32 or 128x64x64. The routed path reuses `ggml_cuda_launch_mm_ids_helper`, selects a 64/128/192-row budget, and chooses a 16/32/64/128/192-row MMA tile from the actual expert slice. It reads activation rows through the compact source map and scatters results directly through the output map. Quantization covers each original input row once. Routing arrays are temporary pool allocations. Tensor-split buffers, precision overrides, expert offsets, fused reduction destinations, and unsupported layouts retain the existing dispatch.

The former mixed NVFP4/Q4_0 model crash was traced to a synthetic matmul destination with null `src[0]` and `src[1]` in the MoE fallback. The G16 support check now rejects such destinations before reading their inputs. A regression test covers this case.

The final comparison uses one Tesla V100-SXM2-16GB, `-b 2048 -ub 1024 -fa on -ngl 99 -sm none`, five repetitions, and CUDA Graphs enabled. W4A8, decode G16, and MMA G16 use `gemma-4-26B-A4B-it-qat-heretic-Q4_0.gguf`. NVFP4 uses `Gemma-4-26B-A4B-NVFP4-dense-Q4_0.gguf`, which retains Q4_0 dense weights and has NVFP4 expert weights. These checkpoints differ, so the cross-model result also includes weight and routing differences. The same-file NVFP4 on/off check is recorded separately below. Clocks were sampled under the 150 W policy and were not locked.

Values below are median / mean +/- sample standard deviation in tok/s.

| Test | W4A8 | Decode G16 | MMA G16 | NVFP4 |
| --- | ---: | ---: | ---: | ---: |
| PP64 | 1091.42 / 1082.94 +/- 34.45 | 1092.42 / 1082.73 +/- 31.87 | 618.62 / 623.75 +/- 9.57 | 949.77 / 954.98 +/- 12.95 |
| PP512 | 2418.82 / 2411.34 +/- 30.61 | 2415.62 / 2408.97 +/- 28.42 | 2196.41 / 2191.20 +/- 14.66 | 2603.56 / 2606.54 +/- 15.42 |
| PP1024 | 2817.37 / 2791.35 +/- 53.81 | 2816.04 / 2812.67 +/- 13.43 | 2475.61 / 2471.98 +/- 9.25 | 3150.03 / 3151.51 +/- 12.17 |
| PP2048 | 2567.74 / 2546.49 +/- 51.30 | 2562.05 / 2560.48 +/- 5.94 | 2276.78 / 2276.80 +/- 3.31 | 2841.52 / 2839.64 +/- 8.42 |
| PP6000 | 1996.42 / 1996.56 +/- 2.66 | 1993.87 / 1994.20 +/- 1.76 | 1816.66 / 1816.31 +/- 2.56 | 2154.76 / 2155.86 +/- 4.09 |
| TG128 | 100.47 / 100.40 +/- 0.15 | 102.20 / 102.13 +/- 0.18 | 101.93 / 101.87 +/- 0.18 | 92.12 / 92.05 +/- 0.16 |

Sampled device memory maxima at 100 ms intervals were a8: 15830 MiB, g16: 15830 MiB, mma: 15768 MiB, nv: 15620 MiB. All six tests completed on one 16 GB V100 without OOM. Sampled SM clocks reached 997 MHz on each path under the same 150 W power policy. Short memory peaks can occur between samples.

With Graphs disabled, the MMA candidate measured PP1024 2469.78 +/- 3.93 tok/s and TG128 99.61 +/- 0.20 tok/s. Graph-enabled values in the table use the same model and batch settings.

A separate same-file check of the mixed NVFP4/Q4_0 model measured PP1024 3147.17 +/- 14.84 tok/s with the Volta NVFP4 path and 895.81 +/- 17.48 tok/s with its generic fallback. The latter executes NVFP4 weights through the backend's fallback, and is separate from the Q4_0 W4A8 baseline. After the null-source fix, enabling decode G16 on that mixed model completed five repetitions at PP1024 891.34 +/- 18.05 tok/s and TG128 95.09 +/- 0.16 tok/s.

A matched PP1024 trace includes one warmup and one timed iteration on each path. GPU time sums are:

| Kernels | Q4_0 W4A8 | Q4_0 MMA G16 | Mixed NVFP4 |
| --- | ---: | ---: | ---: |
| Existing MMQ | 330.59 ms / 116 calls | 108.77 ms / 58 calls | 0 |
| G16 expert MMA | 0 | 230.40 ms / 58 calls | 0 |
| NVFP4 expert MMA | 0 | 0 | 249.71 ms / 116 calls |
| G16 dense MMA | 0 | 239.27 ms / 404 calls | 0 |
| cuBLAS Kernel2 | 102.90 ms / 294 calls | 0 | 118.00 ms / 294 calls |
| Q4_0 dense dequantization | 37.92 ms / 404 calls | 0 | 37.34 ms / 304 calls |
| G16 quantization | 0 | 27.52 ms / 410 calls | 0 |
| NVFP4 gather quantization plus row maximum | 0 | 0 | 39.73 ms |
| All traced GPU kernels | 713.24 ms | 811.37 ms | 633.27 ms |

NVFP4 applies its Tensor Core expert implementation to all 116 expert projections in this trace, while G16 leaves 58 fused/unsupported projections on MMQ. Existing Q4_0 dense dispatch also uses separate dequantization and cuBLAS. Forcing the G16 dense MMA replaces those with a more expensive compressed-operand tile loader. This trace locates the main cost increase in dense execution. It also shows that the G16 expert tile plus the remaining MMQ consumes 339.17 ms, compared with 330.59 ms for W4A8 MMQ.

NVFP4 can embed its floating-point code bits into FP16 operands and fold scales using packed half2 operations. Q4_0 requires unsigned-code subtraction and reads weight words through two-byte-aligned loads from 18-byte blocks. The candidate reuses each 32-element Q4_0 block across its two scale groups. The NVFP4 small-group path also computes 8x32 directly in warp registers, while this G16 research path pads small slices to a 16x64 shared-memory tile. Counter-based attribution of those individual effects remains unavailable because Nsight Compute returned ERR_NVGPUCTRPERM.

The final dense event microbenchmark includes G16 quantization and Graph replay, N=8192, K=4096, seven rounds of 60 repetitions:

| M | W4A8 median | G16 MMA median |
| ---: | ---: | ---: |
| 64 | 308.122 us | 349.235 us |
| 128 | 626.859 us | 350.651 us |
| 512 | 1045.640 us | 1283.669 us |
| 1024 | 1770.411 us | 2373.530 us |

The scalar-conversion first prototype measured M1024 at 4915.44 us. Packed half2 conversion reduced a subsequent measurement to 3244.68 us, and the final K-block-major activation layout measured 2373.53 us. These sequential prototype experiments used the same matrix dimensions. The final candidate still loses to the existing engine at that M.

Dense MMA 64x64x32 and 128x64x64 use 76 and 86 registers, and 8208 and 24592 static shared bytes. Routed 64/128/192 budgets use 100 registers, 16/16/32 static shared bytes, and 8192/24576/32768 dynamic shared bytes. Object resource inspection reports zero stack/local allocation. Hardware occupancy was not measured.

Quantization scratch is exactly `20 * (K/32) * input_channels * input_tokens` bytes. Routed source/output maps use `8 * selected_experts * tokens` bytes in total, plus 16 bytes per routing tile. For this model's Q4_0 expert-down tensor with shape [704, 2816, 128], 1024 tokens and eight input channels request 3,604,480 activation bytes and 69,632 routing bytes at a 64-row tile budget. Pool alignment and reserved capacity are excluded from those payload counts.

Four WikiText chunks at context 1024 were evaluated through the actual MMA implementation, using `-b 2048 -ub 1024 -fa on`. Direct PPL was 1681.72 +/- 194.23, compared with W4A8's direct PPL 1784.91 +/- 213.18. KLD was 0.57385 +/- 0.01410. The lower PPL on this short, high-PPL baseline does not establish quality recovery. In the exact quality trace, dense MMA ran 814 times for 481.33 ms and routed MMA ran 118 times for 471.35 ms. Together they account for 53.84% of all kernel execution time, so this quality result includes actual G16 dispatch. The saved-logit reconstructed baseline PPL is clipped and differs from direct PPL as described above.

Both G16 CTest variants passed. Compute Sanitizer memcheck reported zero errors for ordinary and wide-scale inputs, dense N/K/M tails, activation row offsets and strides, strided routing IDs, negative IDs, grouped expert counts through 1024 tokens, adjacent projection reuse, and replay after input or routing mutation. Dense random operands compare every output against independent CPU references, reporting both FP16 operand arithmetic error and error against exact A4 dequantization. For M63/N65/K96 and M129/N67/K544, full-output relative L2 against FP16 operand references is 2.38e-7 and 6.08e-7. Against exact A4 dequantization, the additional FP16 rounding and arithmetic error is 2.44e-4 and 2.40e-4. The corresponding FP32-activation error is 0.07408 and 0.07486. The routed cases use exactly representable operands and match every CPU output. The existing NVFP4 CUDA test also passes with all G16 options enabled.

Reproduction commands for the experimental path:

```sh
env CUDA_VISIBLE_DEVICES=GPU-273978e4-75bc-9522-1b04-2f7314704d05 GGML_CUDA_Q4_G16=1 GGML_CUDA_Q4_G16_MOE=1 GGML_CUDA_Q4_G16_MMA=1 build/bin/llama-bench -m /mnt/openwebui/www/html/cdn/assets/models/gemma-4-26B-A4B-it-qat-heretic-Q4_0.gguf -dev CUDA0 -sm none -ngl 99 -b 2048 -ub 1024 -fa on -p 64,512,1024,2048,6000 -n 128 -r 5
ctest --test-dir build -R '^test-volta-q4-g16' --output-on-failure
```

Raw measurements for this run are in `/tmp/g16-mma-final-{a8,g16,mma,nv}.jsonl`, `/tmp/g16-mma-pp1024-{a8,mma,nv}.sqlite`, and `/tmp/g16-mma-final-quality.sqlite`. These temporary paths are local validation artifacts.


## Phase 3 selective dispatch, loader, and expert tiles

Set `GGML_CUDA_Q4_G16=1` to enable G16 and use `GGML_CUDA_Q4_G16_MOE=1` when comparing routed DP4A. The MMA selector now accepts the following independent modes. The legacy value `1` retains the combined research path.

| MMA option | Dense prefill | Expert prefill |
| --- | --- | --- |
| unset or 0 | Existing engine | Existing engine |
| expert | Existing engine | G16 MMA |
| dense | G16 MMA | Existing engine |
| all or 1 | G16 MMA | G16 MMA |
| selective | Existing engine | Measured shape table, existing engine elsewhere |

The forced modes are for A/B comparison. `GGML_CUDA_Q4_G16_MMA_TILES=1` enables the compact expert candidate. It uses the existing NVFP4 8x32 warp mapping for slices of at most eight rows and limits the shared-memory tile budget to 128 rows. The register path preserves the two G16 scales and includes the wide-scale DP4A recomputation. The selective mode uses compact tiles automatically.

The measured selective table covers eight experts, eight selected experts, broadcast activation, K/N equal to 2816/1408 or 704/2816, and 128/256/512/1024 input tokens. Routed decode with one token retains G16 DP4A. Routed 2/4/8-token and other unlisted prefill shapes use the existing engine. In particular, the current 128-expert production model keeps its existing prefill path in selective mode. Every G16 feature remains opt-in.

All production measurements below used the same Q4_0 QAT file, V100 UUID `GPU-273978e4-75bc-9522-1b04-2f7314704d05`, `-b 2048 -ub 1024 -fa on -ngl 99 -sm none`, CUDA Graphs, and five repetitions. Clock and memory samples used the same 150 W power policy. GPU clocks were not locked. Values are median / mean +/- sample standard deviation in tok/s.

| Test | W4A8 | G16 DP4A | Expert MMA only | Dense MMA only | Expert + Dense MMA |
| --- | ---: | ---: | ---: | ---: | ---: |
| PP64 | 1095.72 / 1086.93 +/- 32.33 | 1097.26 / 1089.20 +/- 31.92 | 750.83 / 756.48 +/- 26.31 | 833.06 / 827.43 +/- 14.87 | 619.23 / 623.56 +/- 9.39 |
| PP512 | 2422.95 / 2414.09 +/- 28.81 | 2415.59 / 2410.99 +/- 28.79 | 2275.99 / 2269.08 +/- 31.32 | 2333.69 / 2326.25 +/- 16.60 | 2199.67 / 2193.26 +/- 18.91 |
| PP1024 | 2826.04 / 2823.27 +/- 12.12 | 2812.62 / 2810.79 +/- 9.11 | 2780.02 / 2772.73 +/- 20.35 | 2514.04 / 2515.89 +/- 3.74 | 2481.35 / 2477.97 +/- 9.15 |
| PP2048 | 2571.50 / 2567.58 +/- 9.89 | 2566.69 / 2561.80 +/- 13.45 | 2531.20 / 2529.06 +/- 7.87 | 2313.43 / 2312.47 +/- 4.30 | 2277.86 / 2278.01 +/- 1.78 |
| PP6000 | 1995.27 / 1996.06 +/- 1.29 | 1993.74 / 1995.15 +/- 2.20 | 1969.71 / 1969.85 +/- 1.44 | 1838.60 / 1838.57 +/- 1.90 | 1817.30 / 1817.21 +/- 2.11 |
| TG128 | 100.47 / 100.39 +/- 0.20 | 102.25 / 102.17 +/- 0.19 | 101.56 / 101.50 +/- 0.19 | 101.85 / 101.76 +/- 0.20 | 102.03 / 101.95 +/- 0.19 |

The tile candidate and selective policy were measured separately with the same production settings.

| Test | Compact expert MMA | Selective dispatch |
| --- | ---: | ---: |
| PP64 | 866.07 / 871.80 +/- 22.15 | 1092.26 / 1083.16 +/- 33.37 |
| PP512 | 2352.67 / 2348.71 +/- 23.79 | 2412.37 / 2409.52 +/- 27.99 |
| PP1024 | 2827.78 / 2820.62 +/- 13.31 | 2814.41 / 2811.05 +/- 14.59 |
| PP2048 | 2569.65 / 2567.52 +/- 8.48 | 2564.51 / 2557.38 +/- 11.03 |
| PP6000 | 1996.28 / 1997.08 +/- 1.72 | 1993.13 / 1994.02 +/- 2.63 |
| TG128 | 101.53 / 101.48 +/- 0.16 | 102.18 / 102.10 +/- 0.18 |

Peak device memory sampled every 100 ms, excluding allocator-internal short peaks:

- a8: 15830 MiB, sampled maximum SM clock 997 MHz
- g16: 15830 MiB, sampled maximum SM clock 997 MHz
- expert: 15836 MiB, sampled maximum SM clock 997 MHz
- dense: 15786 MiB, sampled maximum SM clock 997 MHz
- all: 15768 MiB, sampled maximum SM clock 997 MHz
- compact: 15836 MiB, sampled maximum SM clock 997 MHz
- selective: 15830 MiB, sampled maximum SM clock 997 MHz

All cases completed without OOM. Quantized activation and routing scratch formulas remain those above. The compact path adds registers and warp-local operands only, and allocates no expanded global weight buffer.

For a matched PP1024 profile with one warmup and one timed iteration, existing dense execution consists of 404 Q4_0 dequantization calls, 404 activation conversion calls, and 404 cuBLAS GEMMs. The measured totals were 37.917 + 9.551 + 126.959 = 174.427 ms. Dense-only G16 took 240.168 ms for 404 MMA calls plus 23.944 ms of quantization, totaling 264.112 ms. This directly corresponds to the previously reported 239.27 ms G16 dense kernel bucket. The expert-only trace retained the original dense path at 173.134 ms.

In the same PP1024 workload, forced expert MMA took 230.309 ms plus 3.765 ms quantization, with 108.774 ms of remaining MMQ. Compact expert MMA took 217.791 ms plus 3.767 ms quantization and 108.663 ms remaining MMQ. The W4A8 MMQ bucket was 330.640 ms. That explains the compact candidate's near-parity at PP1024 and the lack of a production prefill gain.

The MMA path converts unsigned codes to signed numeric operands before the dot product. It does not execute B3's post-dot `-8*sum(weights)` correction. The loader study tested 2,031,616 scalar results spanning all 16 codes and all finite signed FP16 scales. Comparisons are numeric, including zero, subnormals, finite results, and overflow to infinity. Repeated conversion timings below are a loader microbenchmark, with data held in registers between iterations, nine event-timed rounds and 65 conversions per round. They are normalized per full-array pass and do not predict model throughput.

| Conversion | Numeric mismatches | Median normalized pass |
| --- | ---: | ---: |
| Scalar unsigned-code subtraction and FP32 conversion | 0/2031616 | 0.819 us |
| Signed INT4 FP16 bit construction and half2 multiply | 0/2031616 | 0.866 us |
| Half2 subtraction and multiply | 0/2031616 | 0.788 us |
| Signed bit construction and half2 FMA with signed zero | 0/2031616 | 0.866 us |
| Fused biased-value FMA | 1953416/2031616 | 0.787 us |
| Analysis-only predecoded FP16 codes and half2 multiply | 0/2031616 | 0.772 us |

The biased-value FMA loses correctness because its scaled offset rounds before cancellation and can overflow. It is excluded from engine dispatch. The other candidates matched the numeric reference. Signed bit construction and the exact FMA candidate were slower than the existing half2 subtraction/multiply in this microbenchmark, so the existing decoder remains selected.

A second analysis-only experiment predecoded complete operands to temporary FP16 arrays and ran cuBLAS with FP32 accumulation. Those buffers are allocated and freed inside the analysis harness and are not part of engine inference.

| M/N/K | Predecoded cuBLAS | Quantize + expand + cuBLAS | Quantize + compressed MMA | Matched output relative L2 |
| --- | ---: | ---: | ---: | ---: |
| 128/1408/2816 | 56.491 us | 112.708 us | 145.101 us | 0 |
| 1024/1408/2816 | 184.559 us | 317.201 us | 420.625 us | 0 |

The expert sweep uses real projection dimensions with synthetic uniform routing to eight selected experts out of eight, broadcast input, and exactly representable activation/weight products. It includes routing and activation quantization, seven rounds of 30 Graph executions, and 64 CPU reference samples per case. M is tokens per expert. This experiment isolates grouping size and does not reproduce the production model's 128-expert distribution. The DP4A column uses existing fallback for M > 8.

| N/K | M | W4A8 | G16 DP4A | Original expert MMA | Compact expert MMA | Fastest measured |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| 1408/2816 | 1 | 35.089 us | 31.369 us | 31.505 us | 32.017 us | dp4a |
| 1408/2816 | 2 | 42.257 us | 53.897 us | 53.897 us | 54.613 us | a8 |
| 1408/2816 | 4 | 76.766 us | 98.679 us | 98.816 us | 98.509 us | a8 |
| 1408/2816 | 8 | 143.428 us | 188.518 us | 190.259 us | 190.601 us | a8 |
| 1408/2816 | 16 | 92.911 us | 95.300 us | 264.226 us | 265.079 us | a8 |
| 1408/2816 | 32 | 140.937 us | 142.950 us | 237.602 us | 234.359 us | a8 |
| 1408/2816 | 64 | 241.050 us | 241.664 us | 256.717 us | 257.399 us | a8 |
| 1408/2816 | 128 | 477.525 us | 478.208 us | 391.748 us | 390.793 us | compact |
| 1408/2816 | 256 | 740.693 us | 741.274 us | 898.458 us | 684.646 us | compact |
| 1408/2816 | 512 | 1442.202 us | 1443.089 us | 1252.181 us | 1155.311 us | compact |
| 1408/2816 | 1024 | 2826.411 us | 2826.854 us | 2578.295 us | 2082.611 us | compact |
| 2816/704 | 1 | 31.471 us | 28.262 us | 28.331 us | 28.297 us | dp4a |
| 2816/704 | 2 | 31.949 us | 49.664 us | 49.801 us | 49.698 us | a8 |
| 2816/704 | 4 | 53.078 us | 92.501 us | 92.638 us | 92.535 us | a8 |
| 2816/704 | 8 | 100.693 us | 178.039 us | 178.108 us | 178.074 us | a8 |
| 2816/704 | 16 | 48.367 us | 48.708 us | 146.705 us | 143.599 us | a8 |
| 2816/704 | 32 | 72.329 us | 75.230 us | 123.290 us | 122.061 us | a8 |
| 2816/704 | 64 | 122.334 us | 124.382 us | 149.914 us | 149.845 us | a8 |
| 2816/704 | 128 | 225.894 us | 226.372 us | 216.815 us | 216.849 us | expert |
| 2816/704 | 256 | 407.927 us | 408.337 us | 501.146 us | 366.148 us | compact |
| 2816/704 | 512 | 789.982 us | 790.767 us | 750.967 us | 662.391 us | compact |
| 2816/704 | 1024 | 1560.337 us | 1559.825 us | 1570.475 us | 1249.690 us | compact |

The compact candidate improves large uniform groups by using 128-row tiles instead of 192-row tiles. The small group sweep still favors the existing MMVQ for M=2/4/8. Selective mode uses those existing paths.

The recorded PP1024 routing distribution contains 2,566 nonempty groups across 29 full-token FFN layers. One final layer with a single live token is excluded from the MMA utilization calculation. Group counts in bins 1, 2, 3-4, 5-8, 9-16, 17-32, 33-64, 65-128, 129-256, 257-512, 513-1024 were 281, 154, 207, 273, 298, 286, 285, 277, 229, 156, 120. The routing helper splits these groups at 64-row seams. Its 6,216 resulting slices include 1,329 slices with at most eight rows. The original tiles allocate 279,552 output rows for 237,568 valid rows, giving 84.98% M-dimension utilization. The compact tiles allocate 268,920 rows, giving 88.34%. N is divisible by 64 in these projections. These are shape-derived MMA output utilization counts, not measured Tensor Core occupancy.

Quality evaluation scores the same 2,044 next-token positions from four 1024-token WikiText chunks, with `-b 2048 -ub 1024 -fa on`. NLL is natural-log loss per scored token and is derived from direct PPL. KLD uses the same saved W4A8 logits in every comparison. That file clips logits below the row maximum minus 16, so its reconstructed PPL remains 1526.00; direct W4A8 PPL is 1784.91. Initialization/warmup is excluded from the GPU dispatch column by taking the evaluation kernel interval following tokenization's idle gap. Actual G16 calls are counted inside that interval.

| Mode | Direct PPL | NLL/token | KLD | Evaluation G16 calls | G16 share of GPU kernel time |
| --- | ---: | ---: | ---: | ---: | ---: |
| a8 | 1784.912865 | 7.487125 | 0.000000 | 0 | 0.00% |
| g16 | 1784.912865 | 7.487125 | 0.000000 | 0 | 0.00% |
| expert | 1750.588231 | 7.467707 | 0.149977 | 118 | 29.82% |
| dense | 1724.477483 | 7.452679 | 0.537579 | 814 | 27.84% |
| all | 1681.724372 | 7.427575 | 0.573853 | 932 | 54.17% |
| compact | 1750.588231 | 7.467707 | 0.149977 | 118 | 28.88% |
| selective | 1784.912865 | 7.487125 | 0.000000 | 0 | 0.00% |

The g16 and selective prefill evaluations execute existing fallback throughout the scored interval. Their identical quality metrics establish fallback consistency. They provide no measurement of G16 activation quality. Expert-only, dense-only, combined, and compact traces all execute actual G16 MMA during evaluation. PPL decreased on this high-PPL baseline, while KLD shows a substantial distribution change. This is not evidence of restored model quality.

Five G16 CTest configurations cover DP4A, combined MMA, expert-only, dense-only, and the selective policy. The compact path also passes memory checking for negative IDs, strided inputs, row/tile tails, routing mutation, Graph replay, and a nine-token wide-scale case that reaches the 8x32 kernel's DP4A recomputation. The independent loader harness reports zero memory errors. Existing NVFP4 tests pass with G16 enabled. Object resource inspection still reports 76/86 registers for the dense kernels and 100 registers for routed kernels, with zero stack/local allocation. No hardware-counter occupancy or DRAM result is claimed.

Raw production samples are `/tmp/g16-p3-{a8,g16,expert,dense,all,compact,selective}.jsonl`. Routing sweeps are `/tmp/g16-p3-sweep-*.log`. The standalone loader, predecoded-reference, and expert sweep source files are `/tmp/g16-p3-loader.cu`, `/tmp/g16-p3-predecoded.cu`, and `/tmp/g16-p3-expert-sweep.cu`. GPU traces are `/tmp/g16-p3-pp-*.sqlite` and `/tmp/g16-p3-quality-*.sqlite`. These are local temporary validation artifacts.


## Phase 4: expert activation format comparison

Implementation files: `ggml/src/ggml-cuda/volta-q4-g16.cu` owns dispatch, fused staging, pool lifetime and launch selection; `volta-q4-g16-mma.cuh` owns the activation-format template loaders and existing shared MMA schedule. `tests/test-volta-q4-g16.cu` adds the independent A8/FP16 CPU references; `tests/test-volta-q4-raw-logits.cpp` adds raw quality evaluation; `tests/CMakeLists.txt` builds the harness and registers the format tests. This document records the measurements. Phase 4 leaves the existing NVFP4 implementation, dense dispatch and DP4A kernels intact.

`GGML_CUDA_Q4_EXPERT_MMA=g16|a8|fp16|selective` is an independent, experimental expert-prefill option. With the older G16 options unset, dense products and decode keep their existing dispatch. It accepts eligible Q4_0 `MUL_MAT_ID` operations with 9 through 1024 input tokens. Existing architecture, buffer, precision, alignment, stride, expert-offset, and fused-destination guards still apply. Unset, `0`, and unknown values disable the new option. Existing G16 DP4A decode and NVFP4 options are preserved.

The three forced formats share the existing NVFP4-derived expert grouping helper, source/output maps, 8x32 register tile, 16/32/64/128-row shared tiles, warp mapping, register prefetch, and shared-memory swizzle. Q4_0 weight blocks remain 18 bytes per 32 elements; weight unpacking is local to registers/shared memory. G16 retains its two signed FP16 scales and 20-byte activation block. A8 uses the existing Q8_1 math: 32-value absmax/127, round-to-nearest away from zero for integer codes, and FP16 scale. The Tensor Core operand is the dequantized value rounded to FP16. Direct FP16 uses `__float2half_rn` without activation integer quantization. All MMA accumulators are FP32.

A8 and FP16 fuse source-row gather with conversion in one kernel and stage rows in K-block-major order. They allocate scratch through `ctx.pool()` and launch through `ctx.stream()`. Compatible adjacent projections share the staged activation; differing selective formats split into separate calls. The temporary stays alive through both consumers on the same stream and is captured in Graph execution order. There is no global FP16 weight array, persistent weight cache, direct hot-path allocation/free, or device synchronization.

For broadcast gate/up input, G16 quantizes each original row once and gathers through the row map inside the MMA loader. A8/FP16 staging duplicates a source row for each selected expert. This preserves grouping and MMA mapping while testing fused sorted activation staging; it does not equate the activation traffic of the formats. Production uses eight selected experts out of 128. The Phase 3 W4A8 routing histogram above is the measured production baseline for this helper and tile policy. Candidate routing distributions can change with numerical output differences; those baseline counts are not asserted identical across formats. Each launch selects its actual slice tile from the current device-generated group bounds.

The `selective` value adds direct FP16 only for the measured eight-expert broadcast-input case K=704, N=2816, eight selected experts, M=128. Other shapes keep existing dispatch. It is still opt-in and does not enable MMA for this 128-expert production model. Legacy `GGML_CUDA_Q4_G16_MMA=selective` remains separate. No slower 128-expert path was promoted. Forced modes are for experiments, not a recommendation for production.

### Production throughput

One V100-SXM2 16GB, `-b 2048 -ub 1024 -fa on -ngl 99 -sm none -r 5`, Graphs enabled. Cells are median / mean +/- sample standard deviation, in tok/s. The Q4_0 columns use the same QAT model; NVFP4 uses the different mixed NVFP4/Q4_0 checkpoint named above. Cross-checkpoint differences include weight and routing differences. All runs used the same 150 W policy; sampled SM clocks reached 997 MHz, but clocks were not locked. Benchmark cases ran serially on the same GPU.

| Test | Existing W4A8 | Expert G16 | Expert A8 MMA | Expert FP16 direct | Existing NVFP4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PP64 | 1094.35 / 1086.30 +/- 32.40 | 867.90 / 865.88 +/- 34.80 | 615.01 / 622.62 +/- 14.91 | 881.65 / 885.63 +/- 21.05 | 943.38 / 951.58 +/- 12.68 |
| PP512 | 2421.19 / 2413.65 +/- 29.31 | 2353.67 / 2346.24 +/- 25.21 | 1713.82 / 1709.02 +/- 21.32 | 2384.20 / 2376.02 +/- 30.74 | 2602.61 / 2600.72 +/- 13.29 |
| PP1024 | 2829.20 / 2823.15 +/- 11.87 | 2827.11 / 2820.32 +/- 15.11 | 2107.51 / 2104.76 +/- 7.79 | 2827.51 / 2822.89 +/- 12.12 | 3135.67 / 3142.04 +/- 11.08 |
| PP2048 | 2570.75 / 2566.83 +/- 8.63 | 2569.35 / 2567.32 +/- 7.17 | 1963.14 / 1961.63 +/- 6.02 | 2568.52 / 2567.05 +/- 8.69 | 2834.82 / 2833.46 +/- 8.10 |
| PP6000 | 1996.83 / 1996.37 +/- 0.88 | 1995.24 / 1995.85 +/- 1.26 | 1610.76 / 1611.59 +/- 2.79 | 1992.59 / 1994.49 +/- 3.36 | 2153.85 / 2156.00 +/- 4.55 |
| TG128 | 100.50 / 100.42 +/- 0.17 | 99.83 / 99.79 +/- 0.10 | 100.41 / 100.33 +/- 0.17 | 100.88 / 100.81 +/- 0.17 | 92.14 / 92.04 +/- 0.18 |

Direct FP16 does not improve the production model over existing W4A8. G16 and FP16 are near parity for large prefill; both lose at PP64. A8 MMA is slower throughout prefill. TG retains existing decode in these forced-format comparisons; its small differences are run variation and do not measure a new decode kernel.

With CUDA Graphs disabled, the same six cases were repeated five times per format. Cells use the same median / mean +/- sample standard deviation convention.

| Test | Existing W4A8 | Expert G16 | Expert A8 MMA | Expert FP16 direct | Existing NVFP4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| PP64 | 1097.84 / 1093.25 +/- 7.76 | 880.59 / 876.47 +/- 13.36 | 632.02 / 625.79 +/- 12.30 | 897.52 / 890.26 +/- 14.71 | 949.90 / 955.69 +/- 12.96 |
| PP512 | 2413.72 / 2415.27 +/- 12.05 | 2352.22 / 2348.98 +/- 9.92 | 1713.57 / 1710.92 +/- 13.11 | 2373.59 / 2376.78 +/- 13.88 | 2601.38 / 2606.91 +/- 16.12 |
| PP1024 | 2808.32 / 2810.97 +/- 4.90 | 2815.20 / 2814.51 +/- 5.23 | 2107.23 / 2107.32 +/- 2.91 | 2822.93 / 2825.90 +/- 4.32 | 3150.67 / 3153.19 +/- 9.99 |
| PP2048 | 2565.40 / 2564.61 +/- 3.77 | 2566.75 / 2567.09 +/- 2.69 | 1965.49 / 1965.16 +/- 2.82 | 2571.53 / 2572.12 +/- 1.63 | 2846.00 / 2840.40 +/- 8.91 |
| PP6000 | 1996.94 / 1997.34 +/- 1.25 | 1998.51 / 1997.80 +/- 2.86 | 1613.36 / 1612.85 +/- 2.75 | 1998.03 / 1997.93 +/- 2.30 | 2153.39 / 2155.07 +/- 4.57 |
| TG128 | 97.57 / 97.54 +/- 0.08 | 97.91 / 97.88 +/- 0.08 | 98.22 / 98.20 +/- 0.09 | 98.33 / 98.28 +/- 0.09 | 91.59 / 91.54 +/- 0.09 |

Graph-off sampled peak memory was w4a8 15802 MiB, g16 15802 MiB, a8 15802 MiB, fp16 15802 MiB, nvfp4 15620 MiB. All cases completed without OOM.

### GPU execution time and staging

Matched PP1024 profiles include one warmup and one timed pass. These sums exclude host work and are not per-token latencies.

| GPU bucket | W4A8 | Expert G16 | Expert A8 | Expert FP16 | NVFP4 |
| --- | ---: | ---: | ---: | ---: | ---: |
| All GPU kernels | 707.673 ms | 707.959 ms | 955.822 ms | 708.454 ms | 631.219 ms |
| New expert MMA | 0 | 218.032 ms / 58 | 445.832 ms / 58 | 198.375 ms / 58 | 249.394 ms / 116 |
| Activation quantize or fused gather/convert | 7.113 ms / 116 | 3.734 ms / 58 | 23.604 ms / 58 | 22.957 ms / 58 | 39.505 ms / 232 |
| Remaining existing MMQ | 328.694 ms / 116 | 108.636 ms / 58 | 108.856 ms / 58 | 108.751 ms / 58 | 0 |

The activation bucket for W4A8 is its MMQ quantizer. G16/A8/FP16 also retain about 2.9 ms of MMQ quantization for fallback projections; that is outside their new-stage bucket. NVFP4's bucket includes gather quantization and row maximum. FP16 saves 19.657 ms inside MMA relative to G16 but adds 19.223 ms of staging, explaining the near-identical end-to-end result. A8's register conversion is substantially more expensive. The NVFP4 path covers 116 expert projections, whereas the Q4_0 candidates cover 58 and retain 58 fused/unsupported MMQ projections. Its advantage cannot be attributed to removing INT4 activation quantization alone.

Sampled peak device memory (100 ms) was W4A8 15830 MiB; G16, A8, and FP16 15836 MiB; NVFP4 15620 MiB. All six cases completed without OOM. Sampling does not capture every allocator-internal short peak. For E selected experts, T tokens and input width K, activation payload requests are G16 `20*T*channels*K/32`, A8 `36*E*T*K/32`, and FP16 `2*E*T*K` bytes. Maps add `8*E*T` bytes; tile descriptors add `sizeof(ggml_cuda_mm_id_tile_spec)*((E*T+tile_m-1)/tile_m+experts)`. At K=2816, T=1024, E=8, broadcast input, the activation requests are 1.71875, 24.75, and 44 MiB respectively. These are requested payload sizes, not measured total allocator peaks. No extra weight storage is allocated.

`cuobjdump` reports G16 expert MMA 100 registers/thread; A8 138/142 and FP16 122/124 for 64/128-row budgets. Stack/local allocation is zero for each. Gather/conversion uses 16 registers and zero stack/local allocation. The observed 64-row production launches use 8192 bytes dynamic shared memory. The 128-row budget requests 24576 bytes. Hardware performance counters remain unavailable (`ERR_NVGPUCTRPERM`), so no DRAM-throughput, instruction-throughput, bank-conflict, or measured occupancy claim is made.

### Expert-size isolation

Seven CUDA-event rounds of 30 Graph executions per case include routing and activation preparation. These synthetic cases use eight selected experts out of eight, uniform routing, broadcast input, and real projection widths. They are not the 128-expert model distribution. M is tokens per expert. M=1/2/4/8 use existing fallback with these prefill-only options. Values are median [minimum, maximum] microseconds across the seven rounds.

| N/K | M | W4A8 | G16 | A8 MMA | FP16 direct |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1408/2816 | 1 | 35.567 [35.465, 35.772] | 34.918 [34.883, 35.123] | 35.021 [34.884, 35.123] | 34.987 [34.884, 35.157] |
| 1408/2816 | 2 | 42.291 [42.223, 42.359] | 42.257 [42.223, 42.428] | 42.257 [42.223, 42.496] | 42.257 [42.189, 42.359] |
| 1408/2816 | 4 | 76.732 [76.663, 76.834] | 76.698 [76.629, 76.766] | 76.766 [76.663, 76.834] | 76.732 [76.663, 76.766] |
| 1408/2816 | 8 | 143.462 [143.360, 143.565] | 143.497 [143.394, 143.872] | 143.565 [143.394, 143.804] | 143.360 [143.292, 143.531] |
| 1408/2816 | 16 | 93.355 [93.252, 93.559] | 259.721 [259.447, 260.062] | 528.179 [527.804, 528.316] | 233.643 [233.335, 233.916] |
| 1408/2816 | 32 | 141.005 [140.663, 141.039] | 234.291 [233.677, 234.701] | 438.579 [438.443, 438.886] | 235.861 [235.554, 236.169] |
| 1408/2816 | 64 | 240.811 [240.469, 241.698] | 256.887 [256.683, 257.195] | 488.687 [488.107, 489.539] | 263.748 [263.680, 264.124] |
| 1408/2816 | 128 | 477.491 [477.218, 477.593] | 390.007 [389.495, 391.987] | 810.394 [810.223, 811.145] | 426.121 [425.335, 426.837] |
| 1408/2816 | 256 | 740.386 [736.666, 742.571] | 683.009 [681.335, 683.964] | 1372.570 [1372.297, 1372.945] | 720.896 [710.144, 722.978] |
| 1408/2816 | 512 | 1441.928 [1441.143, 1465.549] | 1153.707 [1152.819, 1154.219] | 2485.863 [2485.180, 2486.579] | 1273.651 [1272.730, 1275.255] |
| 1408/2816 | 1024 | 2825.421 [2823.202, 2828.322] | 2081.246 [2080.598, 2083.055] | 4928.614 [4921.277, 4934.998] | 2328.952 [2326.835, 2329.566] |
| 2816/704 | 1 | 31.437 [31.403, 31.505] | 31.437 [31.369, 31.539] | 31.437 [31.369, 31.539] | 31.403 [31.403, 31.471] |
| 2816/704 | 2 | 31.915 [31.915, 31.983] | 31.881 [31.812, 31.949] | 31.812 [31.812, 31.881] | 31.812 [31.778, 31.915] |
| 2816/704 | 4 | 53.077 [53.043, 53.146] | 53.077 [53.077, 53.111] | 53.077 [53.043, 53.453] | 53.043 [52.975, 53.111] |
| 2816/704 | 8 | 100.727 [100.693, 100.796] | 100.762 [100.693, 100.830] | 100.693 [100.591, 100.796] | 100.625 [100.557, 100.659] |
| 2816/704 | 16 | 48.401 [48.367, 48.503] | 143.428 [143.258, 143.565] | 243.063 [242.551, 243.337] | 128.239 [128.068, 128.546] |
| 2816/704 | 32 | 72.192 [72.090, 72.533] | 121.651 [121.515, 121.993] | 216.815 [216.508, 217.020] | 119.330 [119.125, 119.467] |
| 2816/704 | 64 | 122.505 [122.266, 122.846] | 149.470 [148.958, 149.641] | 258.628 [258.458, 259.072] | 147.490 [146.773, 147.831] |
| 2816/704 | 128 | 226.133 [225.724, 226.509] | 215.450 [212.855, 215.996] | 386.287 [386.116, 386.799] | 208.452 [207.906, 210.022] |
| 2816/704 | 256 | 408.098 [407.893, 408.166] | 366.729 [365.158, 368.026] | 692.702 [692.019, 692.872] | 373.897 [373.214, 374.272] |
| 2816/704 | 512 | 789.811 [789.743, 790.562] | 659.627 [658.671, 660.036] | 1352.636 [1351.885, 1353.045] | 682.906 [680.687, 685.124] |
| 2816/704 | 1024 | 1559.484 [1559.279, 1559.927] | 1249.007 [1244.297, 1251.089] | 2646.188 [2643.115, 2647.586] | 1314.509 [1309.730, 1315.089] |


The only new winner over both existing W4A8 and G16 in this sweep is FP16 at N=2816/K=704/M=128: 208.452 us versus 226.133 us W4A8 and 215.450 us G16. A separate selective-mode run measured 207.701 us (range 207.121-209.545 us) with zero relative L2 on the exactly representable fixture. Larger uniform groups still favor G16; small groups favor existing dispatch. No uniform eight-expert result is extrapolated to the 128-expert model.

### Raw logits quality

`test-volta-q4-raw-logits` reads direct FP32 `llama_get_logits_ith` output and stores unmodified baseline rows. It uses no clipping or compressed-logit serialization. It checks a token-ID hash, vocabulary, context, chunk count, and prefill/decode execution mode before comparing. NLL uses double-precision log-sum-exp; KLD is baseline || candidate over the full vocabulary. Baseline self-comparison gives zero KLD and zero maximum logit difference. These measurements supersede Phase 3's clipped-reference KLD values; previous direct PPL values remain separately labeled above.

Prefill scores exactly 2044 next-token positions from four 1024-token WikiText chunks, positions 512 through 1022 in each, token hash 15786215935971385826. All columns use the same Q4_0 QAT file, context and tokens. Dense and decode use existing dispatch. Each candidate trace contains 120 actual expert MMA calls; these are not fallback-only quality measurements.

| Prefill mode | Raw PPL | NLL/token | KLD | Actual new MMA share of GPU kernel time |
| --- | ---: | ---: | ---: | ---: |
| W4A8 | 1784.892436 | 7.487113432 | 0 | 0% |
| Expert G16 | 1750.566721 | 7.467694855 | 0.150197180 | 28.27% |
| Expert A8 | 1775.317449 | 7.481734530 | 0.054336890 | 44.04% |
| Expert FP16 direct | 1786.522718 | 7.488026394 | 0.060099545 | 25.66% |

G16 NLL standard error is 0.118930 and KLD standard error is 0.007245; A8 0.119223/0.003363; FP16 0.119472/0.004615. These per-position standard errors do not account for token correlation. Lower G16 PPL on this high-PPL baseline does not establish quality recovery. FP16 direct removes activation INT4 loss but still differs from W4A8 because activation operands, FP16-rounded weight operands, reductions and later routing differ. Independent CPU tests separate FP16 operand arithmetic error from activation quantization loss; model KLD is not described as a pure activation-quantization metric.

Teacher-forced decode evaluates the same 2044 scored positions and token hash, feeding one gold token per call throughout all four contexts. It uses a separate W4A8 single-token reference because MMVQ and prefill MMQ baselines have different numerical behavior. W4A8 NLL is 7.476744333 (PPL 1766.480332140); G16 DP4A NLL is 7.535884570 (PPL 1874.101398711), KLD 0.561878258. G16 NLL/KLD standard errors are 0.117248281/0.013117360. This directly measures decode loss without sampling divergence or logit clipping. The trace contains 954352 G16 DP4A calls, 31.50% of GPU kernel time, plus 833524 quantizer calls, 7.65%. Counts cover all 4096 teacher-forced input tokens, including each context's unscored prefix. They are not counts restricted to the 2044 scored positions. There is no quality-recovery claim.

### Verification and reproduction

Eight CUDA CTest configurations pass, covering legacy DP4A, combined/expert/dense/selective G16 MMA, and three new expert formats. Full-output routed CPU comparisons cover signed scales, random non-dyadic weight products, strided input/ID views, offsets, negative routing IDs, row/tile tails, wide scales, 1024-token cases, paired projection reuse and Graph replay after routing mutation. Random routed M=31/channels=4 relative L2 is 2.87935e-7 for A8 and 2.93768e-7 for FP16 against their independent rounded-operand CPU references. Exactly representable FP16 cases match every output. Compute Sanitizer reports zero errors for both new staging formats. The existing NVFP4 CUDA regression also passes with the new FP16 expert option and G16 DP4A enabled. Single-device production validation does not establish multi-GPU performance or quality; split buffers retain their existing fallback.

Build with `cmake --build build --target test-volta-q4-g16 test-volta-q4-raw-logits -j 8`. Run tests with `CUDA_VISIBLE_DEVICES=<V100 UUID> ctest --test-dir build -R '^test-volta-q4' --output-on-failure`. A baseline raw reference is produced by `test-volta-q4-raw-logits MODEL TEXT REFERENCE record prefill 4` with all experimental options unset. Compare with `GGML_CUDA_Q4_EXPERT_MMA=fp16 test-volta-q4-raw-logits MODEL TEXT REFERENCE compare prefill 4`. Use a separate `record decode 4` baseline and `GGML_CUDA_Q4_G16=1 GGML_CUDA_Q4_G16_MOE=1 ... compare decode 4` for teacher-forced single-token decode. A prefill reference cannot be substituted for a decode reference.

Raw production samples are `/tmp/g16-p4-{w4a8,g16,a8,fp16,nvfp4}.jsonl`; GPU traces are `/tmp/g16-p4-pp-*.sqlite` and `/tmp/g16-p4-quality-*.sqlite`; Graph-off samples are `/tmp/g16-p4-off-*.jsonl`; sweep results are `/tmp/g16-p4-sweep-*.log`; memory samples are `/tmp/g16-p4-*-vram.csv`; final checks are `/tmp/g16-p4-final-ctest.log` and `/tmp/g16-p4-memcheck-{a8,fp16}.log`. These are local temporary artifacts, not portable repository inputs.


## Phase 5 dispatch audit

The audit found the 58 versus 116 difference. In the Q4_0 checkpoint, every layer has one packed gate/up expert tensor and one down expert tensor. The packed gate/up tensor has K=2816, N=1408, 128 experts. Down has K=704, N=2816, 128 experts and an expert scale tensor in `src[3]`. The original Q4 G16 support predicate rejected every non-null `src[3]`, so gate/up entered MMA and down entered the existing MMQ plus `mul_mat_scale_id`. NVFP4 accepts the per-expert scale and applies it in its GEMM epilogue, so it executes both logical projections. The two counts therefore refer to different coverage, not duplicate work. Fused gate/up is one logical projection in both paths.

The audit path is opt-in with `GGML_CUDA_EXPERT_AUDIT=1`. The production profile is captured with `-r 1` so each graph node is counted once. It emits layer/tensor names, tensor types, shapes, byte strides, data alignment, contiguity, flags, expert offset, and G16 support. NVTX ranges are named `expert:<node>:<weight>`. `scripts/volta-expert-audit.py` joins these ranges with CUDA kernel activity and Graph clone nodes and writes per-projection JSON and kernel CSV. It reports 60 logical projection ranges in the PP1024 trace, covering 30 sampled layers with gate/up and down nodes. The audit uses the production QAT model and `-b 2048 -ub 1024 -fa on`.

The down scale condition is now supported when it is contiguous F32 with one value per expert and its CUDA buffer is local. The normal CUDA epilogue applies the scale after the Q4 G16 result. Adjacent activation sharing is disabled when either paired node has a scale tensor. The support check still rejects expert offsets, extra scale inputs, nonlocal buffers, unsupported strides, and invalid routed layouts. The new test includes per-expert scales and passes all eight Q4 G16 CTest variants.

A controlled snapshot harness is available at `tests/test-volta-expert-replay.cu`. It captures selected gate/up and down projections with their Q4_0 weights, F32 activation, routed IDs, scale tensors, and baseline output. It replays the same tensors with W4A8, Q4 G16, and direct FP16 activation. The Q4 snapshot replay uses the original Q4_0 weights and exact captured activation. Four sampled layers produced these median times in microseconds.

| Projection | W4A8 MMQ | Q4 G16 MMA | Q4 FP16 direct |
| --- | ---: | ---: | ---: |
| Down, layers 0/5/15/28 | 2457/2493/2366/2573 | 2585/2670/2546/2687 | 2265/2359/2236/2376 |
| Packed gate/up, layers 0/5/15/28 | 3725/3815/3576/3956 | 3671/3833/3598/3891 | 3677/3882/3634/3947 |

The captured Q4 G16 replay output matches the W4A8 reference only for the exact W4A8 path. G16 relative L2 is 0.063-0.092 for gate/up and down because the activation quantizer is active. FP16 direct is 0.0044-0.0049 for gate/up and 0.0078-0.0091 for down. Down FP16 is 4-9% faster than W4A8 in this controlled replay. Gate/up FP16 is within measurement variation. These measurements use real routed activation and IDs from the capture.

The NVFP4 replay converted the captured Q4_0 weights in a separate analysis path. It is not an identical checkpoint comparison because NVFP4 changes the weight quantization. The first captured down projection measured 1611.2 microseconds, but its converted output relative L2 was 0.116. The conversion replay stopped on the next shape because the analysis converter requires the NVFP4 storage layout and does not represent a production Q4_0 path. No NVFP4 conversion result is used to select dispatch.

The audit shows structural coverage expansion is possible for down projections. The first implementation supports only the measured contiguous per-expert F32 scale layout. Its controlled replay shows a down FP16 candidate speedup, while G16 activation quantization is slower than MMQ for the sampled down projections. Since the user requested selective promotion only after production-level proof, no down MMA path is enabled by default. G16 decode remains opt-in.


### Phase 5 full-model FP16 comparison

Single V100 GPU 1 (`GPU-273978e4-75bc-9522-1b04-2f7314704d05`), Q4_0 QAT checkpoint, `-dev CUDA0 -sm none -ngl 99 -b 2048 -ub 1024 -fa on -r 5`. At selection, GPU 1 had 15833 MiB free and GPU 2 had 4159 MiB free. No model benchmark reported OOM. The existing server received no signal from the benchmark script.

`GGML_CUDA_Q4_EXPERT_MMA=down_fp16` targets the Gemma down projection dimensions (K=704/N=2816), and `up_fp16` targets packed gate/up (K=2816/N=1408). `fp16` enables both. The legacy G16 flags were disabled for all four runs. Extended table cells are median / mean +/- sample standard deviation, tok/s.

| Case | W4A8 | Down FP16 | Gate/up FP16 | Full FP16 |
| --- | ---: | ---: | ---: | ---: |
| PP64 | 1094.78 / 1084.35 +/- 37.65 | 994.73 / 991.30 +/- 27.79 | 879.53 / 877.11 +/- 35.44 | 811.73 / 817.44 +/- 23.94 |
| PP512 | 2423.01 / 2414.34 +/- 26.31 | 2390.24 / 2387.16 +/- 23.08 | 2381.11 / 2370.30 +/- 28.76 | 2367.05 / 2355.28 +/- 24.34 |
| PP1024 | 2820.88 / 2817.84 +/- 13.34 | 2828.30 / 2823.12 +/- 12.01 | 2823.81 / 2818.17 +/- 13.36 | 2822.36 / 2816.66 +/- 12.86 |
| PP2048 | 2565.38 / 2565.42 +/- 10.04 | 2575.32 / 2572.06 +/- 7.76 | 2571.03 / 2568.61 +/- 8.32 | 2567.35 / 2564.42 +/- 10.23 |
| PP6000 | 1995.01 / 1995.79 +/- 2.03 | 1995.68 / 1996.71 +/- 2.05 | 1994.36 / 1995.43 +/- 1.68 | 1996.61 / 1996.32 +/- 2.48 |
| TG128 | 100.52 / 100.42 +/- 0.21 | 100.64 / 100.55 +/- 0.19 | 100.88 / 100.77 +/- 0.24 | 100.73 / 100.69 +/- 0.17 |

Down-only gained 0.19% at PP1024 and 0.26% at PP2048 by the mean, with an 8.58% loss at PP64. The small large-prefill gains did not justify promotion to selective dispatch. W4A8 remains the default.

Down-only raw FP32 logits on the same 2,044 positions as Phase 4 give NLL 7.480992810, PPL 1774.001148324, and KLD 0.051612119 against W4A8. W4A8 NLL is 7.487113432.
