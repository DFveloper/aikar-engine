# Gemma 4 26B A4B on SM70

## Reproduction

Use a CUDA 12.x SM70 build with the [Volta CUTLASS configuration](CUDA-VOLTA-LOWP.md). Run from the repository root with one idle V100 selected by UUID. Set MODEL to the full path of Gemma-4-26B-A4B-NVFP4-dense-Q4_0.gguf.

```sh
CUDA_VISIBLE_DEVICES="$GPU_UUID" MODEL="$MODEL" BUILD=build-volta-fp8 tests/validate-volta-moe.sh
```

The script records throughput, GPU samples, Nsight Systems traces and per-symbol timing summaries in a fresh directory. Run each build separately. The two modes use different activation precision. Only compare logits between builds with the same precision. The bench model label alone does not identify the expert format.

## Dispatch

The mixed file has 25,233,161,246 parameters, 14,233,299,064 tensor bytes, 206 Q4_0 tensors, 90 NVFP4 tensors and 542 F32 tensors. The expert tensors have GGML dimensions 2816 x 704 x 128 (60) and 704 x 2816 x 128 (30). Both have a 1,115,136 byte expert stride, equal to N * (K / 64) * 36. The grouped kernel advances by N * (K / 64) * 9 uint32 words. The separate heretic Q4_0 checkpoint has 60 Q4_0 expert tensors including fused 2816 x 1408 x 128 projections. Its results cannot establish a baseline for this file.

Commit 929cbe64f introduced the opt-in. See ggml/src/ggml-cuda/volta-nvfp4.cu at 7da0ee498 lines 1306-1317 and 104c5f5d5 lines 1328-1359. Unspecified source-1 precision requires GGML_CUDA_NVFP4_VOLTA=1 for grouped prefill. The single-token exclusion remains. Explicit Q4 precision is a separate route. Changing the default would change activation quantization.

At 104c5f5d5 ggml-cuda.cu checks the NVFP4 path before G16 at lines 3114-3120. The G16 and G16 MMA options require Q4_0 weights in volta-q4-g16.cu. No Q4_0 to NVFP4 conversion occurs here. The FP8 cooperative path added by c17c570ea targets another weight type. The dense work in 014a7753a, 8a200d2be and befe68dc9 uses a matrix eligibility check at ggml-cuda.cu lines 1112-1118. The 128-expert tensors are excluded. GGML_CUDA_VOLTA_FP4 selects the dense implementation within the precision policy. Native Prefold preserves the GGML allocation for eligible dense weights. The grouped route reads original E2M1 data and E4M3 scales directly. MXFP4 uses different scales.

## Results

V100-SXM2-16GB, 150 W policy, sampled SM clocks up to 997 MHz, unlocked. Three repetitions, mean tokens/s, -b 2048 -ub 1024 -ngl 99 -sm none -fa 1. The old executable reported 7da0ee498 in benchmark output despite a different launcher version. Treat it as an existing binary, not a clean historical rebuild.

| Bench build | NVFP4 opt-in | PP1024 | PP4096 | TG128 | TG512 |
|---|---:|---:|---:|---:|---:|
| 7da0ee498 | 0 | 1172.85 | 1060.06 | 90.51 | 89.85 |
| 7da0ee498 | 1 | 3124.47 | 2406.70 | 92.90 | 92.05 |
| 104c5f5d5 | 0 | 1170.43 | 1058.66 | 90.42 | 89.78 |
| 104c5f5d5 | 1 | 3125.52 | 2403.48 | 92.86 | 92.05 |

No matched regression between these builds was observed. The 3261.84 result lacks a verified binary and run configuration. The historical same-file result in [the G16 report](CUDA-VOLTA-Q4-G16.md) was 3147.17 with opt-in. The new run falls 74.48 tokens/s short of 3200. No default precision or kernel change was made.

## Profile

7da0ee498 bench, PP1024, one warmup and one timed iteration. Entries give calls and cumulative milliseconds for the full process. Runtime rows are CPU API durations, including waits. Kernel totals can overlap. SGEMM and CUTLASS symbols alone cannot assign every call to a graph node.

| Symbol | Off | On |
|---|---:|---:|
| gemm_id_dynamic | 0 | 116 / 249.46 |
| volta_sgemm family | 4576 / 736.78 | 58 / 5.95 |
| mul_mat_q NVFP4 | 7380 / 193.88 | 0 |
| mul_mat_q_stream_k_fixup | 7380 / 71.20 | 0 |
| mul_mat_vec_q NVFP4 | 5896 / 78.40 | 4 / 0.23 |
| dequantize_block_nvfp4 | 4518 / 88.17 | 0 |
| cutlass Kernel2 | 294 / 101.07 | 294 / 117.51 |
| quantize_activation_gather | 0 | 116 / 32.54 |
| row_abs_max_gather_kernel | 0 | 116 / 7.02 |
| mm_ids_helper | 0 | 116 / 4.03 |
| flash_attn_ext_f16 | 60 / 108.47 | 60 / 109.54 |
| cudaLaunchKernel | 47348 / 225.44 | 2490 / 147.95 |
| cudaStreamSynchronize | 1462 / 62.97 | 8594 / 1034.84 |

## Additional checks

The accelerated run peaked at 15576 MiB with 100 ms sampling. The Lumen evaluation fixture at ~/volta-validation/lumen.gguf with NVFP4 opt-in, default FA and ubatch 512 averaged PP512 11933.66, PP1024 12131.83 and TG64 124.24 over five runs. Sampled late decode memory was 1686 MiB. The saved default-prefill.bin and default-decode.bin references each matched on 511 scored positions using README.md, one chunk, KLD 0, cosine 1 and no changed logits or top-1 flips. Compute Sanitizer memcheck passed test-volta-nvfp4. A 2048 x 4096 x 4096 test-volta-fp8 run with 30 repetitions measured 49.320 W8A8 and 46.924 W8A16 effective graph TFLOPS. These are whole-graph measurements. More paired runs are required to resolve small differences.

## Repeat trace and instruction check

The script repeated the accelerated 104c5f5d5 run at 3127.47, 2401.78, 92.75 and 92.11 tokens/s respectively. Peak samples were 15636 MiB off and 15576 MiB on. Neither PP1024 trace contained a named repack, restore or FP8 kernel. There was no persistent expert weight mirror in the grouped source path. These observations do not constitute an allocation lifetime trace.

Matching CUPTI mangled names against cuobjdump -sass for volta-nvfp4.cu.o, mmq-instance-nvfp4.cu.o and mmvq.cu.o identified the following kernel launches. Counts refer to kernels containing the instruction, not executed instructions. Dense library kernels are outside this count.

| SM70 kernel family | Off | On |
|---|---:|---:|
| HMMA gemm_id_dynamic | 0 | 116 |
| DP4A mul_mat_q | 7380 | 0 |
| DP4A mul_mat_vec_q | 5902 | 10 |

The new grouped kernel took 249.80 ms, activation gather and quantization 32.58 ms, row maxima 7.02 ms and ID helper 4.03 ms. The fallback had 4518 NVFP4 dequantizations totaling 87.97 ms. The 294 CUTLASS Kernel2 launches totaled 101.12 ms off and 117.79 ms on. Flash attention totaled 108.91 and 109.95 ms. The launch API took 238.11 and 143.45 ms. Stream synchronization took 62.66 and 1036.35 ms across the entire trace including startup.

Set REFERENCE_BUILD to the older build directory to compare raw logits with both builds using NVFP4 opt-in. The optional check writes about 1 GiB of reference data and separately measures the effect of disabling the opt-in for prefill.

Gemma prefill and decode each matched the older accelerated reference over 511 scored positions, KLD 0, cosine 1, maximum logit difference 0, no flips and no changed vectors. Disabling Q4 opt-in on the new build changed all 511 prefill vectors with 79 top-1 flips, KLD 0.369562413, cosine 0.978471374171 and maximum logit difference 23.8872495.

A separate PP1024 trace with GGML_CUDA_NVFP4_VOLTA=1, GGML_CUDA_VOLTA_FP4=0, GGML_CUDA_Q4_G16=1 and GGML_CUDA_Q4_G16_MMA=1 retained 116 grouped expert calls (250.16 ms). It added 304 mul_mat_q4_g16_mma calls (230.88 ms), eight mul_mat_q4_g16 calls (1.02 ms) and 252 quantize_q4_g16 calls (17.40 ms). The single traced result of 2759.96 tokens/s is diagnostic only. These controls were changed together.

## Exact accelerated run

Run from the repository root on the original host. The second iteration of tests/validate-volta-moe.sh used the following benchmark environment and arguments. The script also sampled nvidia-smi every 100 ms. Profiling was a separate process.

```sh
export CUDA_VISIBLE_DEVICES=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92
export GGML_VK_VISIBLE_DEVICES=-1
export MODEL=/mnt/openwebui/AIKAR/nvidia-Gemma-4-26B-A4B-NVFP4/Gemma-4-26B-A4B-NVFP4-dense-Q4_0.gguf
unset GGML_CUDA_Q4_G16 GGML_CUDA_Q4_G16_MMA GGML_CUDA_Q4_G16_MOE GGML_CUDA_VOLTA_FP4 GGML_CUDA_VOLTA_FP8 GGML_CUDA_DISABLE_GRAPHS
export GGML_CUDA_NVFP4_VOLTA=1
build-volta-fp8/bin/llama-bench -m "$MODEL" -ngl 99 -b 2048 -ub 1024 -sm none -fa 1 -p 1024,4096 -n 128,512 -r 3 -o jsonl
```

The 104c5f5d5 build (13628) used 18 CPU threads and F16 K/V caches. At 2026-12-14T13:07:07Z the PP1024 samples were 3122.96, 3146.76 and 3112.68 tokens/s, mean 3127.47, sample standard deviation 17.48. The 3261.84 record has no matching entry in the searched Git history, reflog or local benchmark text and JSON archives. Its model identity, precision and clocks remain unknown.

## FP8 paired check

Using the same current test-volta-fp8 executable, load either the archived ~/volta-validation/baseline/libggml-cuda.so.1 or the current backend through LD_LIBRARY_PATH. The archive is identified by its path, without an independently verified build SHA. Alternate old/new and new/old ordering over six pairs per mode. With GGML_CUDA_VOLTA_FP8 set to w8a8 or w8a16, run build-volta-fp8/bin/test-volta-fp8 2048 4096 4096 1 0 0 30. No clock settings were changed.

| Mode | Archive median TFLOPS | Current median TFLOPS | Change |
|---|---:|---:|---:|
| W8A8 | 50.5605 | 50.5055 | -0.11% |
| W8A16 | 47.7920 | 47.8835 | +0.19% |

Both ranges overlap. No material graph throughput loss was observed at this shape. This comparison does not establish equivalence for all models or shapes.

## Expert arithmetic and automatic selection

A temporary variant of run_mmid_case in tests/test-volta-nvfp4.cu loaded all 128 experts of blk.0.ffn_{down,gate,up}_exps.weight and each corresponding scale and input_scale from the mixed file. The test used 128 tokens, eight experts per token, the existing deterministic unskewed routing and F32 inputs x[i] = 0.1f * sinf(0.013f * i). Gate and up broadcast the input. Down uses one row per selected expert. These are synthetic activations, so the errors below do not estimate model quality.

The CPU reference used the GGML NVFP4 to_float routine to decode the stored weights to FP32, accumulated dot products in double precision, applied the expert weight scale and rounded to FP32. The first two columns use original F32 activations. The last column replaces them with the independently quantized and decoded activations from quant_ref using the expert input scale. The fallback used unspecified precision with opt-in disabled. The grouped operation explicitly requested source-1 Q4. Values are relative L2 errors.

| Projection | Fallback vs FP32 | Grouped vs FP32 | Grouped vs matched activations |
|---|---:|---:|---:|
| Down | 0.002476 | 0.071312 | 4.90e-8 |
| Gate | 0.002459 | 0.071474 | 4.89e-8 |
| Up | 0.002451 | 0.071168 | 4.87e-8 |

The dominant difference in this probe comes from rounding activations to E2M1 with E4M3 block scales and the calibrated input gain. Both paths read the same serialized weights. The matched result supports correct group addressing and scaling for these projections. The full-model top-1 differences above preclude assuming exact equivalence.

GGUF type can select a compatible weight reader. It cannot authorize reducing activation precision. Keep the explicit precision or user opt-in gate, device, shape, stride, scale, offset, buffer and single-token checks. For eligible NVFP4 experts use the original three-dimensional layout. For dense tensors require the recorded native layout before selecting a prefolded reader. Keep Q4_0, MXFP4 and FP8 on their respective paths. A future automatic policy for unspecified precision needs a separately validated accuracy contract.
