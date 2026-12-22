# Volta NVFP4 activation selection

## Scope

These results use the changes on top of c24ff2440, a single Tesla V100-SXM2-16GB (SM70), CUDA 12.4 and CUTLASS 3.5.1. Clocks were sampled, never locked. Measurements cover the mixed [Gemma checkpoint](CUDA-VOLTA-MOE-REGRESSION.md) and the converted [Lumen fixture](CUDA-VOLTA-LOWP.md). The Lumen fixture contains NVFP4 matrices. Its results do not apply to the source MXFP4 file.

Set GGML_CUDA_NVFP4_VOLTA=1 to enable these choices for eligible operations with unspecified source-1 precision. Set GGML_CUDA_NVFP4_ACTIVATION before launching a new process. The selection is cached. An explicit graph request for Q4 retains its own precision. Existing high-precision, device, layout, shape and scale checks still apply. Q4_0, MXFP4 and FP8 weights keep their own dispatch.

| GGML_CUDA_NVFP4_ACTIVATION | Multi-token | Single-token |
|---|---|---|
| unset or default | NVFP4 | Existing decode policy including native Q8_1 DP4A |
| nvfp4 | NVFP4 | NVFP4 |
| e4m3 | E4M3 | E4M3 |
| f16 | FP16 | FP16 |
| e4m3-prefill | E4M3 | Existing decode policy |
| f16-prefill | FP16 | Existing decode policy |

Single-token selection uses the number of tokens in the operation, including the final one-token slice of a prompt. A change in prefill precision can affect subsequent generation through the KV cache even when decode kernels are unchanged. The default without Volta opt-in remains unchanged.

## Implementation

The Dense specialization follows the Warp8 prefold implementation from ~/volta-fp4/fp8-backport. The B iterator retains Native Prefold, BREV, PRMT and packed half scaling. The SM70 CUTLASS mainloop retains split prefetch, early shared stores and float accumulators. The A iterator selects native FP4 planes, row-major E4M3 or row-major half. Half fragments pass through unchanged. Aligned dense F16 input needs no staging. F32 input converts once to half. For E4M3 each row has a dynamic scale of max(abs(x))/448, with unit scale for zero rows. The byte embedding contributes a factor of 1/256 so the epilogue restores 256 times this scale. The weight factor stays 128 times the separate weight multiplier. Calibrated FP4 input scales apply only to FP4 quantization.

Eligible dense weights stay in their upload-time Warp8 or padded K-major allocation. The original W4A4 layout and R2P selectors remain available. Wider activations use the shared direct-load path when the native layout is unavailable. Small matrices reuse Split-K with FP32 partials. Temporary storage is scoped to the operation. No second persistent weight allocation is created.

MoE uses the direct grouped kernel. Its expert offset is N * (K / 64) * 36 bytes into standard NVFP4 data. All three modes use the same expert tiling, row map and destination scatter. Wider activations fuse gather with conversion. They bypass FP4 packing. The weight stride and expert scale remain unchanged. A single dense CUTLASS tile would have to handle ragged expert boundaries, separate scales and output permutations. This implementation keeps the existing small-M grouped scheduler. No separate grouped CUTLASS candidate was benchmarked.

The W4A4 gather now computes maxima over source rows and reuses them through the routing map. Broadcast rows share a maximum while each expert can still supply its own calibration. Non-broadcast rows retain individual maxima. This removes repeated scans of the same activation. The FP8 row maximum and normalization use round-to-nearest division explicitly because CUDA fast division changed quantization at rounding boundaries in the first expert test.

## Reproduction

Use the same repository README.md in the reference and candidate runs. Provide the model paths and a reference build from before the changes. Each raw logits file takes about 512 MiB. Use a fresh output directory.

```sh
export CUDA_VISIBLE_DEVICES=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92
export GGML_VK_VISIBLE_DEVICES=-1
export MODEL=/mnt/openwebui/AIKAR/nvidia-Gemma-4-26B-A4B-NVFP4/Gemma-4-26B-A4B-NVFP4-dense-Q4_0.gguf
export LUMEN="$HOME/volta-validation/lumen.gguf"
export BUILD=build-volta-fp8
cmake -S . -B "$BUILD" -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DGGML_CUDA_VOLTA_CUTLASS="$HOME/volta-fp8/cutlass-3.5.1"
cmake --build "$BUILD" -j 4 --target llama-bench test-volta-nvfp4 test-volta-fp8 test-volta-q4-raw-logits
export GGML_CUDA_NVFP4_VOLTA=1
unset GGML_CUDA_VOLTA_FP4 GGML_CUDA_NVFP4_ACTIVATION
refs=$(mktemp -d)
export GEMMA_REF="$refs/gemma" LUMEN_REF="$refs/lumen"
for kind in prefill decode; do
    "$REFERENCE_BUILD/bin/test-volta-q4-raw-logits" "$MODEL" README.md "$GEMMA_REF-$kind.bin" record "$kind" 1
    "$REFERENCE_BUILD/bin/test-volta-q4-raw-logits" "$LUMEN" README.md "$LUMEN_REF-$kind.bin" record "$kind" 1
done
QUALITY=1 PROFILE_GEMM=1 CHECK_POLICIES=1 tests/validate-volta-activations.sh
```

The reported comparisons used the saved accelerated Gemma and Lumen references described in the earlier investigation. Reference files are external to Git. The test also supports an independent comparison with real first-layer expert tensors.

```sh
GGML_CUDA_NVFP4_ACTIVATION=f16 "$BUILD/bin/test-volta-nvfp4" --check-gemma-experts "$MODEL"
```

## Model throughput

The tables use mean +/- sample standard deviation in tokens/s. Gemma used three repetitions, batch 2048, microbatch 1024, 99 offloaded layers, split mode none and FA enabled. Lumen used five repetitions, microbatch 512, FA auto and 99 offloaded layers. Peak device memory in MiB was sampled every 100 ms over the full benchmark. Shorter peaks can be missed.

| Gemma mode | PP1024 | PP4096 | TG128 | TG512 | Peak |
|---|---:|---:|---:|---:|---:|
| Earlier opt-in | 3127.47 | 2401.78 | 92.75 | 92.11 | 15576 |
| Default opt-in | 3148.97 +/- 21.66 | 2413.99 +/- 2.29 | 92.83 +/- 0.33 | 92.15 +/- 0.07 | 15576 |
| E4M3 | 3005.51 +/- 17.56 | 2323.90 +/- 1.18 | 65.35 +/- 0.10 | 65.01 +/- 0.01 | 15576 |
| F16 | 3033.19 +/- 20.45 | 2346.02 +/- 2.92 | 77.42 +/- 0.16 | 76.97 +/- 0.02 | 15576 |

| Lumen mode | PP512 | PP1024 | TG64 | Peak | Late decode |
|---|---:|---:|---:|---:|---:|
| Earlier measurements | 12029 | 12325 | 124.24 | - | 1682-1686 |
| Default opt-in | 12243.65 +/- 688.93 | 12329.76 +/- 517.74 | 124.56 +/- 0.28 | 2214 | 1686 |
| E4M3 | 10890.12 +/- 509.15 | 11286.09 +/- 351.32 | 74.44 +/- 0.11 | 2210 | 1682 |
| F16 | 12683.60 +/- 703.16 | 12941.60 +/- 456.16 | 85.57 +/- 0.19 | 2210 | 1682 |

The earlier Lumen figures came from different optimization stages. The matched comparison is between the three new rows. Run-to-run variability is substantial for short prompts. W4A16 saved preprocessing time and had the highest mean dense prefill throughput. Gemma favored W4A4. Wider activations cost decode throughput on both models. No automatic precision switch is enabled.

## Profiling method

The Gemma traces include the PP1024 warmup and one measured pass. The two major grouped products have K/N of 2816/1408 and 704/2816, 8192 routed rows and 58 launches each. Effective TFLOPS use the logical row count and those 116 launches. Trace totals can also include four small launches in the wider modes. These are useful arithmetic rates including scheduling and tail waste. They are distinct from hardware tensor-pipe utilization.

The routed activation payload per full 8192 x 2816 matrix is 12.375 MiB for NVFP4, 22 MiB for E4M3 and 44 MiB for FP16. At K=704 it is 3.09375, 5.5 and 11 MiB. Each stored row gain adds four bytes for NVFP4 or E4M3. E4M3 reads the source for the maximum and conversion. F16 converts in one pass. Grouped CTAs can read the same data repeatedly. NCU returned ERR_NVGPUCTRPERM. The payload sizes are calculated from the layouts. DRAM bytes, bandwidth and cache hit rates could not be measured. No counter permissions or device settings were changed.

An initial unsplit 4096 x 4096 GEMV took 158.4 us for F16 and 206.8 us for E4M3. Reusing Split-K reduced those graph times to 42.4 and 58.2 us. A grouped experiment combining a 128-register limit with reordered shared stores took 307.98 ms for F16 and was dropped. The direct grouped kernel retained its existing dynamic tile selection. All reported performance choices are local to this V100 and these shapes.

| Gemma PP1024 trace | Default opt-in | E4M3 | F16 |
|---|---:|---:|---:|
| Grouped HMMA total ms | 249.76 | 294.65 | 299.03 |
| Effective grouped TFLOPS | 22.63 | 19.21 | 18.92 |
| Registers per thread, 64-row tile | 118 | 126 | 134 |
| Local bytes per thread | 0 | 0 | 0 |
| Activation preparation ms | 35.78 | 22.05 | 12.54 |
| Routing helper ms | 4.03 | 4.04 | 4.04 |
| cudaLaunchKernel calls | 2490 | 2378 | 2378 |
| cudaStreamSynchronize calls | 8594 | 8594 | 8594 |

On the original W4A4 profile, maxima took 7.08 ms and gather plus packing took 32.60 ms. The new W4A4 profile took 3.33 ms and 32.45 ms respectively. Reducing launch count and conversion time alone was insufficient to improve MoE throughput for wider activations. Synchronization counts cover the whole process including startup.

## Independent SM70 tests

The same 2048 x 4096 x 4096 workload as [the earlier trace](CUDA-VOLTA-LOWP.md) ran under nvprof. For each of five processes discard six warmups and take the median of 30 FP4 or 50 FP8 kernel durations. Report the median rate across processes. FP4 uses the cache selector, F32 input and aligned Warp8 B. Preparation times are averaged over all 36 calls per process and then medianed. No timing includes a clock lock.

| Weight and activation | Earlier TFLOPS | Kernel TFLOPS | Registers/thread | Activation ms |
|---|---:|---:|---:|---:|
| W4A4 | 59.565 | 59.072 | 228 | 0.218 |
| W4A8 E4M3 | - | 51.083 | 228 | 0.130 |
| W4A16 | - | 61.047 | 228 | 0.068 |
| W8A8 cooperative | 62.837 | 62.832 | 200 | - |
| W8A16 cooperative | 61.459 | 61.478 | 210 | - |

W4A4 was 0.83% below the earlier run. The FP8 changes were under 0.04%. These comparisons with historical numbers do not establish statistical equivalence. Each of the 15 FP4 dense traces had one upload-time repack, 36 main kernels and zero restores. The inspected SM70 SASS contained no LDL or STL instructions in the profiled grouped, CUTLASS or cooperative kernels. CUTLASS ptxas reported zero spill loads and stores.

Unprofiled full-graph microbenchmarks used N=K=4096, six warmups and 30 iterations. M=1 is GEMV. The native decode row uses Q8_1 DP4A. The NVFP4 GEMV number uses the explicit nvfp4 setting.

| Mode | M=1 us | M=32 us | M=2048 TFLOPS |
|---|---:|---:|---:|
| Existing decode | 31.9 | - | - |
| NVFP4 | 49.4 | 63.5 | 50.274 |
| E4M3 | 58.2 | 78.0 | 46.979 |
| F16 | 42.4 | 70.7 | 57.502 |

Dividing the 116 full routed activation payloads by total measured preparation time gives approximately 26.3, 75.8 and 266.7 GB/s of useful output for NVFP4, E4M3 and FP16 respectively. This calculation excludes gain bytes, source reads and cache effects. Higher useful output bandwidth can accompany slower end-to-end performance.

## Prefill-only choices

A separate Lumen run with f16-prefill produced 13245.68 +/- 695.94 PP512, 13456.27 +/- 505.56 PP1024 and 124.26 +/- 0.29 TG64. With e4m3-prefill the corresponding means were 11513.02, 11762.98 and 124.15. With explicit nvfp4 for all sizes they were 11490.05, 11851.37 and 81.87. The prefill-only modes run the same multi-token kernels as their full-width counterparts. Differences between those prefill runs reflect measurement variability. TG64 is a separate decode benchmark.

For throughput on this setup, keep the original opt-in on Gemma. On Lumen, evaluate f16-prefill if changing prompt precision is acceptable. The same-precision reference is the safer choice for reproducibility.

## Accuracy

The first-layer Gemma test reads the original weights, weight multipliers and input calibration tensors with the GGUF reader. It covers 128 experts, 128 tokens, eight selected experts per token, synthetic sine inputs, broadcast gate/up and independent down rows. The reference decodes weights to FP32, accumulates in double precision and applies the expert multiplier. The matched comparison rounds activations to the requested precision before the reference dot products. The FP32 comparison retains original float activations.

| Mode | Down relative L2 | Gate relative L2 | Up relative L2 | Maximum matched L2 |
|---|---:|---:|---:|---:|
| NVFP4 | 0.071312 | 0.071474 | 0.071168 | 4.91e-8 |
| E4M3 | 0.022758 | 0.022641 | 0.022491 | 7.46e-8 |
| F16 | 0.000199 | 0.000197 | 0.000197 | 3.84e-7 |

Before using round-to-nearest division the E4M3 down result differed by 1.15e-4 from the matched reference. The corrected code passes the original 1e-5 tolerance. The independent four-expert FP8 checks at 129 x 260 x 192 gave matched relative L2 of 1.34e-7 for W8A8 and 3.66e-7 for W8A16.

The logits comparison uses 511 scored positions in a 1024-token chunk of README.md for each execution mode. Decode uses teacher forcing. The reference distribution uses the previous accelerated policy including its original single-token kernels. KLD measures divergence from that reference. It cannot identify the most accurate model. No prior W4A8 or W4A16 implementation was used as a bit-exact oracle. Tests of these two new paths additionally compare repeated executions byte for byte.

| Model | Mode | Phase | KLD | Cosine | Top-1 flips / 511 | Max logit delta |
|---|---|---|---:|---:|---:|---:|
| Both | Default opt-in | Each | 0 | 1 | 0 | 0 |
| Gemma | E4M3 | Prefill | 0.325979 | 0.975759 | 87 | 25.284 |
| Gemma | E4M3 | Decode | 0.248347 | 0.984675 | 62 | 32.179 |
| Gemma | F16 | Prefill | 0.386067 | 0.973200 | 94 | 23.516 |
| Gemma | F16 | Decode | 0.206064 | 0.985057 | 67 | 23.727 |
| Lumen | E4M3 | Prefill | 0.113545 | 0.938262 | 56 | 13.387 |
| Lumen | E4M3 | Decode | 0.008284 | 0.994352 | 13 | 5.870 |
| Lumen | F16 | Prefill | 0.111986 | 0.945471 | 51 | 12.686 |
| Lumen | F16 | Decode | 0.001377 | 0.998709 | 6 | 4.126 |

The default opt-in matched all four stored references exactly. All cross-precision comparisons changed every scored logit vector. More accurate individual dot products do not guarantee identical routing or token choices.

The synthetic Dense test at M=129, N=256, K=64 had FP32 relative L2 of 1.032146 for NVFP4, 0.023852 for E4M3 and 0.001088 for F16. This is a stress case with opposing signed weights and a single 1000x input row accounting for 99.989% of reference output energy. An independent CPU calculation reproduced the large NVFP4 error. It is not representative of the model-wide error. Matched-input tests retained the 1e-5 tolerance.

Compute Sanitizer memcheck reported zero errors for the original test suite and the E4M3 and F16 wide checks. These cover odd dimensions, padded K-major, Warp8, F16 source, broadcast, skipped routes, skew, different grouped tile sizes and small GEMM. Sanitizer coverage is at the test-harness level.

## Weight lifetime

The Lumen PP1024 Nsight node traces showed 315 upload repacks and 140 restores before the first non-conversion kernel in every mode. The restores cost 4.39 to 4.50 ms in aggregate during preparation. No repack or restore ran after this boundary. In separate TG64 traces all modes showed 315 upload repacks and zero restores over the entire process. No Gemma PP1024 trace contained a repack or restore. These results cover the measured workloads. The existing compatibility fallback can still restore native tensors for unsupported consumers.

The Lumen PP1024 traces recorded 540 CUTLASS calls each. Their cumulative times were 70.56 ms for W4A4, 85.68 ms for E4M3 and 69.92 ms for F16. Separate W4A4 row maximum and quantization kernels took 4.61 and 13.11 ms. The wider modes recorded 820 conversion calls totaling 13.71 and 6.88 ms respectively. Those conversion totals also include smaller direct operations.
