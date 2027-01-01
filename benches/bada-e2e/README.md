# Gemma 4 BADA training on V100

Measured on 2026-12-31 with two Tesla V100-SXM2-16GB GPUs, NVIDIA driver 580.196.07, a Release SM70 build with CUDA 12.9.2 nvcc and CUDA runtime 12.4. Flash attention, activation recomputation, static training graphs and optional Volta CUTLASS backends were disabled. The model was `/mnt/openwebui/AIKAR/nvidia-Gemma-4-26B-A4B-NVFP4/Gemma-4-26B-A4B-NVFP4-dense-Q4_0.gguf`.

The complete model executes forward and backward passes. BADA updates 205 shared Q4_0 projection tensors, totaling 1,645,445,120 parameters. NVFP4 expert weights, embeddings and norms are frozen. This is partial parameter training with a full model computation, not full parameter training of all 26B weights.

The supplied arithmetic conversations are a short functional and performance test. They do not establish training quality. Both runs use seed 42, context/batch/microbatch 256, one sequence, gradient accumulation 1, constant learning rate 1e-6, and the same first eight packed windows: 2,048 input tokens and 875 supervised tokens.

## Measured results

The original implementation rejected NVFP4 `MUL_MAT_ID_BACK` before the first update. The control below includes the new NVFP4 CPU/CUDA support and uses its F32 workspace fallback. Other CUDA fusions, including BADA model writeback, remain enabled in both runs.

| Metric | F32 fallback control | Routed NVFP4 WMMA |
| --- | ---: | ---: |
| Eight-step training interval | 16.182793 s | 7.545762 s |
| Input tokens/s | 126.554 | 271.411 |
| Supervised tokens/s | 54.070 | 115.959 |
| Whole process, including loading and checkpoint export | 37.19 s | 28.50 s |
| Reported epoch loss | 1.31336798 | 1.31065072 |

The training interval improved by 2.14x; whole process time fell by 23.4%. A separate eight-step comparison measured 16.31 s versus 7.50 s. GPU clocks were not fixed. These results apply to this model, hardware and small workload. Initialization and export dominate a larger fraction of this short run than they would in a long training job.

Both paths completed all eight updates and saved the full model plus optimizer checkpoint. The saved model preserves the source's 55 metadata keys. Packed optimizer state is 1,336,924,160 bytes (6.5 bits per trained parameter), with 6,581,780,480 bytes of F32 master weights.

WMMA uses power-of-two-scaled FP16 inputs with F32 accumulation. It changes rounding relative to the F32 fallback. Loss differences above are not a quality improvement claim or a bit-exactness claim.

## What the profiles showed

System `/usr/bin/ncu` is Nsight Compute 2024.1.1 and supports GV100. `/usr/local/cuda/bin/ncu` on this host points to a newer release that does not support this GPU. System `/usr/bin/nsys` 2023.4.4 collected the CUDA timeline. The newer Nsight Systems installation did not collect usable CUDA activity on this host.

The baseline timeline attributed 2,673 ms to the two routed F32 SGEMM kernels and 867 ms to NVFP4 expert dequantization. These account for about 72% of captured kernel time. The first profiled NVFP4 dequantization launch took 194.432 us, at 376.1 GB/s reported memory throughput. A sampled fallback SGEMM reported 0% Tensor Core activity.

For the first backward expert matrix `[704, 2816, 128]`, the fallback allocates a 60.5 MiB F32 buffer for eight experts, reuses it across 16 batches, and performs padded batched SGEMMs. That writes 1,015,021,568 bytes of intermediate expert weights per operation before GEMM reads them. This byte count describes the logical workspace traffic, not a measured whole-operation DRAM count.

The fused kernel decodes NVFP4 tiles directly into shared memory and uses the existing routed WMMA implementation. It avoids the F32 expert workspace and processes only populated route tiles. Other shapes and devices retain the F32 fallback.

| Captured timeline metric, four-step runs | Control | Fused |
| --- | ---: | ---: |
| Total GPU kernel time | 4,922.7 ms | 1,707.8 ms |
| NVFP4 expert dequantization launches | 4,224 | 0 |
| Routed NVFP4 WMMA launches | 0 | 264 |
| BADA kernel time | 347.3 ms | 346.9 ms |

The new routed WMMA kernels total 408.2 ms in this capture. Routed WMMA and BADA are now the largest captured kernel groups. These are sums of GPU activity durations, not host wall time. The unprofiled eight-step runs above supply the E2E timing.

The first fused launch, covering all experts/routes for that operation, reported 60.33 MB DRAM reads, 5.87 MB writes, 1.06 ms duration and 5.93% Tensor Core activity. Its scope differs from an individual eight-expert fallback launch, so these per-kernel numbers are not a whole-operation traffic reduction ratio.

## SOL follow-up

A later optimization pass used `/usr/bin/ncu --section SpeedOfLight` on the actual training graph. SOL below means `Compute (SM) Throughput` or `DRAM Throughput`, both as a percentage of peak sustained elapsed throughput. L1/L2 or combined `Memory Throughput` is not treated as HBM SOL. One representative launch per kernel was collected in each report, with kernel replay, cache control disabled and unfixed clocks. These samples do not establish utilization for every shape or update.

| Representative actual training launch | Before this pass | Shift-decode version |
| --- | ---: | ---: |
| NVFP4 backward duration | 1.06 ms | 433.73 us |
| NVFP4 backward SM SOL | 34.63% | 64.18% |
| NVFP4 backward DRAM SOL | 7.05% | 19.01% |
| BADA duration | 426.53 us | 241.60 us |
| BADA SM SOL | 64.25% | 82.91% |
| BADA DRAM SOL | 22.72% | 39.33% |

The backward sample uses weights `[704, 2816, 128]`, eight selected experts, and 107 supervised tokens. BADA updates 5,947,392 parameters in the sampled launch. Two separate BADA measurements reported 240.42 us / 82.84% and 243.52 us / 83.04% SM SOL. The third actual backward call, with 2,816 columns and 704 rows, measured 405.50 us, 65.94% SM SOL and 18.51% DRAM SOL. BADA reaches the requested 80% threshold on this representative call; the backward kernel does not. Neither kernel is HBM bandwidth saturated.

Shared-memory padding and vector stores reduced the backward kernel's excessive shared wavefront fraction from 70% to about 2%. Bounded 32-bit indexing, smaller route tiles, FP16 vector arithmetic and register control reduced instruction and occupancy costs. The remaining profile shows route-dependent work imbalance, tile loads and synchronization costs. A 100% theoretical-occupancy experiment achieved only 68.69% occupancy and took 521.86 us, so it was rejected. Warp-private tile copies also regressed and were rejected.

The shift decode was proposed by the user. For a four-bit E2M1 code `q`, the FP16 bit pattern `((q & 7) << 9) | ((q & 8) << 12)` represents the exact value times `2^-14`, including zero and E2M1 subnormals. The existing decoder uses doubled E2M1 values, so it needs `2^15` compensation in the block scale. Reducing the weight normalization exponent by seven keeps that FP16 scale finite while preserving the normalized products. An exhaustive host check covered all 16 nibbles and 528,256 normalized scale/product combinations. A CUDA regression isolates low-scale values while high-scale rows have zero gradients, checking FP16 subnormal handling against CPU output with NMSE tolerance `1e-10`.

A fresh unprofiled eight-step comparison kept the workload above unchanged. The previous fused implementation took 7.457758 s (274.613 input tokens/s, 117.327 supervised tokens/s); the final version took 6.604287 s (310.102 input tokens/s, 132.490 supervised tokens/s). Whole-process time was 28.96 s before and 27.77 s after. A preceding shift-decode run took 6.560743 s (312.160 input tokens/s, 133.369 supervised tokens/s). Both reported epoch loss 1.31065072 and completed eight updates. These are one baseline and two optimized runs, not a variance estimate. The optimized checkpoint was reopened and reports optimizer/scheduler step 8.

A 1,024-token batch without activation recomputation ran out of device memory on these 16GB GPUs. Enabling recomputation completed one update but measured only 230.1 input tokens/s, so the 256-token workload remains the comparison point.

SOL artifacts are under `/tmp/aikar-bada-sol`: `wmma-before.ncu-rep`, `bada-before.ncu-rep`, `wmma-10.ncu-rep`, `wmma-14.ncu-rep`, `wmma-12-bada.ncu-rep`, `ncu-final.ncu-rep`, `ncu-alt-shape.ncu-rep`, their imported text summaries, `e2e-before-sol.log`, `e2e-pad14.log`, `e2e-final.log`, and `verify-shift.py`. The unaligned packed-state BADA suite passed and the shift-decode CUDA tests passed 28/28, including strided-gradient fallback and the explicit subnormal case.

## Predicate packing and the dominant backward variant

The follow-up on 2027-01-01 found that sampling the first backward launch was insufficient: in one delayed training capture, the N=32 specialization accounted for 116.392 ms, while the two N=16 specializations together accounted for 2.445 ms. These are sums inside that capture window, not E2E time. The main backward comparison below therefore uses the fourth actual backward launch, not the first. It is `[704, 2816, 128]` with 256 tokens and eight selected experts.

The implementation combines route identity, validity, zero-gradient state and output correction into one 32-bit shared word. Unsigned bounded indexing removes signed divide/remainder sequences. Four FP4 codes are shifted and masked together before being split into FP16 pairs. A fixed weight normalization of `2^-8` is exact for all 4,096 scale/code combinations in the current NVFP4 decoder; output correction is a normal FP32 power of two for all finite gradient exponent classes. The weight-scale scan is consequently unnecessary for NVFP4. Q4 keeps its existing scale scan.

The common aligned N=32 path gathers normalized FP16 gradients in expert order into a bounded temporary buffer. It then prefetches packed weight bytes and gradients two tiles ahead, performs decode only when committing the staged data, and alternates two shared input buffers. The FP16 gradient buffer is capped at 128 MiB by both logical element count and source byte span. Other layouts use the generic routed path or F32 reference fallback. No persistent expanded expert-weight cache is added.

BADA uses a warp ballot mask and first-set-bit selection to preserve the lowest-lane tie rule while replacing shuffle/min chains. Finite-range checks combine magnitude-bit predicates. Group means retain FP64 accumulation and the original final rounding, then broadcast the rounded F32 mean. Complete aligned Q4_0 writeback blocks use checked 32-bit indexing. Tie, zero-gradient, restart, nonfinite and byte-offset-state tests preserve the checked packed bytes and master values.

Before this pass, the fourth backward call measured 907.52 us, 249,228,133 executed warp instructions, 55.82% SM SOL and 15.39% DRAM SOL. An intermediate final-design candidate measured 407.49 us, 86,013,290 instructions, 43.36% SM SOL and 36.30% DRAM SOL. Long-scoreboard stalls dropped from 48.50% in the immediate predecessor to 8.67%; barrier stalls were 19.73%. A lower utilization percentage can accompany faster execution after removing instructions. The requested 80% backward threshold has not been demonstrated.

The final rebuilt kernel, after removing unsuccessful specializations, measured 411.17 us, 86,013,290 instructions, 42.75% SM SOL and 35.12% DRAM SOL on the same fourth launch. The fourth BADA update covered 23,068,672 parameters and measured 836.58 us at 85.87% SM SOL and 44.11% DRAM SOL. Its shape differs from the first BADA sample in the earlier section. Static SASS counts changed from 1,200 to 696 for the hot backward specialization and from 712 to 632 for dense BADA; BADA shuffle instructions changed from 101 to 80. Static instruction counts are not executed instruction counts. The final hot backward kernel uses 79 registers/thread with no stack spills; forcing 64 registers did not improve its runtime.

A paired Nsight Systems comparison captured four identical packed windows in each run, then restricted analysis to the same three complete loss-to-loss intervals. Each side contained 222 routed backward calls and 501 BADA calls. Kernel times were:

| Kernel group, same three intervals | Before | Final |
| --- | ---: | ---: |
| Routed NVFP4 backward | 173.405 ms | 82.408 ms |
| Gradient scale prepass | 3.870 ms | 3.852 ms |
| Expert weight scale prepass | 25.015 ms | 0 ms |
| Sorted FP16 gradient packing | 0 ms | 4.892 ms |
| Backward plus all these preparation groups | 202.290 ms | 91.152 ms |
| BADA | 164.562 ms | 148.569 ms |
| Dense-gradient preparation | 108.049 ms | 108.085 ms |
| All captured kernels in these intervals | 1,041.171 ms | 914.881 ms |

The complete backward group improved by 2.22x including the new FP16 packing traffic. The interval wall times were 2,413.191 ms and 2,254.874 ms. GPU group sums are not E2E wall times, and both timelines include profiler overhead. BADA, dense-gradient preparation and routed backward are now the largest individual groups. A full-process legacy nsys capture initially failed conversion with an event-order error; delayed CUDA-only capture avoided that failure. The earlier delayed captures used different interval counts and were exploratory, not this paired comparison.

A new unprofiled eight-step comparison measured 6.525972 s before and 6.088215 s after, or 313.823 versus 336.388 input tokens/s and 134.080 versus 143.720 supervised tokens/s. Both reported loss 1.31065072. A repeated optimized eight-step run took 6.178369 s (331.479 input tokens/s); the initial optimized run took 6.088215 s. There is one fresh baseline and two optimized samples with unfixed clocks, not a variance or convergence study. The exported checkpoint was reopened at optimizer/scheduler step 8; source metadata is preserved, the sampled trained attention projection changed and the sampled frozen expert did not. The final combined CUDA comparison passed 52/52 cases, including the FP16-gradient path and gradient scales down to 1e-35. The BADA integration/checkpoint suite also passed with explicit maximum-magnitude ties and zero gradients at the restart boundary.

A standalone cuBLAS comparison used CUDA 12.4 cuBLAS 120405, column-major FP16 inputs, F32 output/accumulation, M=704, N=32, K=2816, batch=128, tensor-op math, three warmups and ten timed iterations. It selected `volta_s884gemm_fp16_64x64_ldg8_nn`. The sampled fourth GEMM took 711.04 us at 85.49% DRAM SOL and 42.76% SM SOL, using 106 registers/thread and 24.38% achieved occupancy. Its SASS uses readonly 64/128-bit global loads and 128-bit shared stores. This comparison has pre-expanded, contiguous inputs and fills every expert, unlike real routed training. It excludes dequantization and gather costs, so it is a mechanism comparison, not an E2E speed claim. An additional N=16 cuBLAS sample, with the same total number of routes as the real 256-token operation but uniformly assigned experts, measured 681.79 us, 85.75% DRAM SOL and 44.82% SM SOL. The benchmark's first result matched an independent scalar reference.

Rejected experiments include K splitting plus reduction (the reduction's 83% HBM SOL was not counted as backward-kernel success), N=64 reuse tiles, smaller register caps, wider K tiles and warp-cooperative raw loads. The last reduced duplicate loads but added shuffle/selection instructions and took 446.34 us. A 64-register raw-prefetch candidate had no stack spills but took 425.73 us versus 407.49 us at 79 registers, so it was rejected. The 56-register candidate used stack storage and was not adopted. A later N=16 raw-prefetch variant had no spills at 56 registers and 50.92% achieved occupancy, but took 458.94 us; it was also rejected.

Raw evidence is in `/tmp/aikar-predicate`, including `ncu-baseline-hot.ncu-rep`, `ncu-18-hot.ncu-rep`, `ncu-final.ncu-rep`, imported SASS/PTX, `test-final.log`, `bada-final.log`, `e2e-baseline.log`, `e2e-final.log`, the cuBLAS benchmark and reports, `timeline-baseline-final.sqlite`, `timeline-final.sqlite`, `timeline-final-results.json`, `instruction-counts.json`, `verify-fixed-scale.py`, and the associated timelines. Profiler captures use `--kill yes`; the separate eight-step runs complete checkpoint export.

The subsequent [CTA synchronization and register lifetime study](warp-sync.md) compares both token conditions, independent warp tiles, prefetch depths, accumulator splitting and sanitizer results.

The [scheduler and SASS analysis](scheduler-analysis.md) separates issue availability, stall reasons, executed instruction mix, register dependencies and input-memory pressure for both token conditions, with a separate cuBLAS control.

The [input-layout experiments](input-layout.md) independently compare padding, XOR swizzling, prepared FP16 weights, load changes and MMA scheduling. The default retains only removal of B-tile padding in the aligned FP16-gradient path, with lower shared wavefronts and a measured local backward improvement; an E2E throughput gain is not established.

The [structural controls](structural.md) measure register-resident HMMA, decoder issue work, independent combined work and dependent shared pipelines with matched executed arithmetic. The standalone [benchmark source](structural.cu) includes CPU comparisons and warmup; these resident-input controls do not predict E2E model throughput.

The [register-direct layout study](direct-layout.md) compares canonical versus lane-oriented packed weights, SHFL duplication, gradient-layout propagation and bounded frozen-expert reuse. Its separately built research library retains the original path as a control and does not replace the default library.

## Reproduce

Build `llama-finetune-qat`, `test-backend-ops` and `test-opt-lowbit` with the changed sources and an SM70-capable toolkit. On this host the verified build is `/tmp/aikar-bada-hbm-build`. The benchmark defaults to PCI GPU indices 1 and 2; set `CUDA_VISIBLE_DEVICES` for another host. `MODEL`, `BUILD_DIR` and `RUN_DIR` can be overridden. Checkpoint export needs approximately 22 GB of output space and replaces the benchmark's previous output.

```sh
export BUILD_DIR=/tmp/aikar-bada-hbm-build
export RUN_DIR=/tmp/aikar-bada-e2e

/usr/bin/time -v env GGML_CUDA_DISABLE_MUL_MAT_ID_BACK_FUSION=1 benches/bada-e2e/run.sh > "$RUN_DIR/control-final.log" 2>&1
/usr/bin/time -v benches/bada-e2e/run.sh > "$RUN_DIR/optimized-final.log" 2>&1
```

Capture a kernel from the actual training graph with system ncu:

```sh
/usr/bin/ncu --target-processes all --clock-control none --cache-control none \
    --metrics gpu__time_duration.sum,dram__bytes_read.sum,dram__bytes_write.sum,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed \
    -k regex:mul_mat_id_back_fused --launch-count 1 --kill yes \
    --export "$RUN_DIR/ncu-fused" --force-overwrite benches/bada-e2e/run.sh
/usr/bin/ncu --import "$RUN_DIR/ncu-fused.ncu-rep" --page details
```

`--kill yes` stops that profiling process after its selected sample; it does not complete or export a new training checkpoint. The unprofiled runs complete training and export. For the fallback, set `GGML_CUDA_DISABLE_MUL_MAT_ID_BACK_FUSION=1` and filter `mul_mat_id_back_dequant_batch` or `volta_sgemm_32x128_nn` instead. Sampling first launches is useful for the mechanism and counters; use the unprofiled runs for throughput.

```sh
/usr/bin/nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none \
    --force-overwrite=true -o "$RUN_DIR/optimized-timeline" \
    benches/bada-e2e/run.sh --max-windows 4
/usr/bin/nsys export --type sqlite --force-overwrite=true \
    --output "$RUN_DIR/optimized-timeline.sqlite" "$RUN_DIR/optimized-timeline.nsys-rep"
```

For the dominant backward variant, add `--launch-skip 3` to the ncu filter rather than measuring only the first launch. To reproduce the paired delayed timeline on this host, use `--trace=cuda --delay=6 --duration=10 --kill=none` with four windows. Initialization must finish after capture starts and all four loss kernels must appear; compare only the same three complete loss-to-loss intervals.

On this host `nsys stats` fails to import its Python `nsysstats` module. Kernel totals can instead be queried from the exported SQLite database by joining `CUPTI_ACTIVITY_KIND_KERNEL.demangledName` to `StringIds.id` and grouping `SUM(end-start)` by name.

## Validation and artifacts

NVFP4 CPU-reference versus CUDA tests passed 40/40 cases, including an isolated FP16 subnormal case, a strided-gradient fallback, odd 64-value block counts, ID views, duplicated routes, broadcast routing, 32/64-column WMMA tiles, gradient scales 0/1e-20/1e20, masked gradients, and model-sized 704-by-2816 projections with 107 tokens. General tests retain the existing NMSE threshold of 5e-4; scaled-gradient tests use 1e-6. The final combined NVFP4 and Q4/scale CUDA run passed 52/52 cases, and CPU Q4_0/Q4_1/Q8_0/MXFP4 block tests passed 20/20. The BADA codec, packed-state, fused writeback, reset and checkpoint suite also passed on CUDA, including a byte-offset packed-state view that must use the unaligned fallback.

The original eight-step exported checkpoint was reopened and reports optimizer step 8. The sampled `blk.29.attn_q.weight` differs from the input model by 5,020 encoded bytes; the sampled frozen `blk.0.ffn_down_exps.weight` is unchanged.

Raw run artifacts are in `/tmp/aikar-bada-e2e`: `control-final.log`, `optimized-final.log`, `results.json`, `ncu-baseline-dequant.ncu-rep`, `ncu-baseline-gemm.ncu-rep`, `ncu-fused.ncu-rep`, `baseline-legacy.nsys-rep`, `optimized-timeline.nsys-rep`, and their exported CSV/SQLite summaries. Outputs are `trained.gguf` and `trained.gguf.qat-state.gguf`. These temporary files are not tracked in the repository.
