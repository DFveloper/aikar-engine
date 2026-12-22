# Gemma 4 Q4 performance work

## Scope

Track Gemma 4 Q4 decode, prefill and server batching work independently. Existing model-specific measurements and optimizations are documented in [CUDA-VOLTA-LOWP.md](../../backend/CUDA-VOLTA-LOWP.md). Do not treat synthetic GEMM numbers as server throughput.

## 2026-12-21: V100 packed Q4 GEMM split-K experiment

- Revision: `395f66ea8` plus an uncommitted experiment that was reverted.
- Hardware: Tesla V100-SXM2-16GB, SM70. This host also has a second V100 and a P620; the benchmark initialized all three devices but ran the test on CUDA device 0.
- Build: `GGML_CUDA_VOLTA_CUTLASS=/home/user/volta-fp8/cutlass-3.5.1`, CUDA architecture 70, Vulkan and CUDA Flash Attention disabled for this targeted build.
- Workload: synthetic packed Q4_0 GEMM, N=4096, K=4096. This is not a Gemma 4 model run.
- Profiler status: Nsight Compute failed with `ERR_NVGPUCTRPERM`; no hardware counters or kernel profile were collected. Existing `volta_bench_results/recovery/volta-ncu.log` records this failure for a separate NVFP4 benchmark.

Packed Q4 baseline medians were M=1 21.77 us, M=8 38.51 us, and M=16 56.22 us. The existing CUDA fallback measured 24.40 us, 43.51 us and 72.76 us for the same shapes. Packed Q4 therefore won these synthetic GEMMs, but these timings do not identify a server-level bottleneck.

Two alternatives were rejected:

- Reducing split-K from 8 to 4 changed M=8/16 from 38.51/56.22 us to 48.32/66.34 us.
- A four-warp CTA-local K split with shared-memory partial sums measured 49.95/61.00 us for M=8/16. The first implementation had lane write races and failed correctness; after adding a lane dimension to the shared scratch, correctness passed but performance still lost. The code was reverted.
- The existing `GGML_CUDA_VOLTA_Q4_SHARED=1` path measured 38.77/83.69 us for M=8/16 and was slower at M=16.

No follow-up kernel was retained. Next profiling should capture CUDA System timeline and kernel durations on the actual model, then collect Nsight Compute occupancy, memory throughput, tensor-core utilization and stall metrics after performance-counter access is enabled. Compare identical warm/cold server requests and keep model, KV type, context, slots, batching and CUDA graph settings fixed.

Reproduction for packed Q4:

```sh
GGML_CUDA_VOLTA_Q4_EXACT=0 GGML_CUDA_VOLTA_Q4_PACKED=1 GGML_CUDA_VOLTA_Q4_FP16=0 GGML_CUDA_DISABLE_VOLTA_FP16=0 build/bin/bench-volta-q4
```

Reproduction for fallback: use the same command with `GGML_CUDA_VOLTA_Q4_PACKED=0`.
