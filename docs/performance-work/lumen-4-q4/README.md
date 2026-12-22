# Lumen 4 Q4 one-pass prefill work

## Scope and target

This record covers the Lumen-4-Pulsar launcher and CUDA prefill path on one Tesla V100-SXM2-16GB (SM70). The target is 10,000 prompt tokens/s for one 10,000-token request with `gemma4.recurrent.default_passes=1`, no prompt-cache hits, and the existing Q4_0 weights. The user identifies 14,000 tokens/s as the physical ceiling. The measured baseline is about 4,925 tokens/s, so the target has not been reached.

The launcher is `/mnt/openwebui/AIKAR/Lumen-4-Pulsar/start.sh`, a symlink to the checkout's `start.sh`. The production-like default selects one V100, FP16 activations, paged KV, FP8 E4M3 K/V, batch and ubatch 2048, one slot for FP16 KV or four slots for FP8 KV, and the existing prompt cache behavior. `LUMEN_FP8_KV=0` selects F16 K/V; `LUMEN_PAGED_KV=0` selects contiguous KV. `LOOP_PASSES=1` selects the target single pass. These are launcher defaults and environment overrides, not new kernel-selection flags. The detailed launcher and earlier serving decisions remain in `start.sh` and [CUDA-VOLTA-LOWP.md](../../backend/CUDA-VOLTA-LOWP.md).

The performance target is prefill. Prefix caching was not tuned as a substitute: the 10K benchmark forces fresh prompts (`cache_n=0`). Existing cache defaults were retained. Historical paged KV and prefix-cache design work is described in [the Pulsar paged KV report](../../pulsar-paged-kv-262k-20261011.md).

## Baseline and environment

- Revision: `395f66ea8` (`volta-fp4-unification`), with the CUDA changes described below present in the checkout at measurement time.
- GPU: Tesla V100-SXM2-16GB, CUDA device 0 selected by UUID `GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92`.
- Model: `/mnt/openwebui/AIKAR/Lumen-4-Pulsar/Lumen-4-MoE-Rocovite-Alpha-long01-GEV.gguf`, used as the decision LoRA as in the local launcher.
- Server: `build-paged/bin/llama-server`, context 262144, one recurrence pass, FP16 activations, paged FP8 E4M3 K/V, ubatch 2048, four 10K requests per run, no warmup, fresh prompt cache.
- CUDA build: SM70, CUTLASS 3.5.1 at `/home/user/volta-fp8/cutlass-3.5.1`; build tree `/tmp/av70`.
- Benchmark API: server `/completion` with tokenized input and `cache_n=0`; one generated token is excluded from the prompt throughput.

Baseline warm request rates after excluding the first request were 4918.86, 4924.61 and 4964.53 tok/s; median 4924.61 tok/s. The corresponding final candidate warm rates were 4954.53, 4949.86 and 4989.02 tok/s for FP8 KV (median 4954.53), and 4977.39, 4978.68 and 4957.94 tok/s for F16 KV (median 4977.39). These short samples are within normal run variation and do not establish a reliable speedup. Both modes are far below 10K tok/s.

The raw server logs and JSONL samples were written under `/tmp/lumen-structured.FDwwPy/` during this investigation (`baseline.log`, `baseline.jsonl`, `final-fp8.log`, `final-fp8.jsonl`, `final-f16.log`, `final-f16.jsonl`). Nsight Systems artifacts are `trace.nsys-rep` and `trace-final.nsys-rep` in the same directory; imported SQLite databases are `trace.sqlite` and `final.sqlite`. These are temporary host artifacts, not checked into this repository.

## Work completed

### Launcher defaults and retained behavior

The launcher continues to select the compatible KV storage and precision defaults without requiring users to pick individual CUDA kernels. The FP16 path enables the existing paired FFN, packed Q4 and FP16 activation paths. The optional F16 KV mode selects the backend greedy default separately from FP8 KV. The paged KV toggle and existing cache behavior remain launcher-level settings. This task did not add cache-specific performance claims.

### Routed expert work scheduling

In `ggml/src/ggml-cuda/volta-fp16/kernel.cu`, routed expert work is compacted into separate lists for tall 128-row tiles and short 32/64-row tiles. Each list has per-expert prefix offsets and launches only the entries belonging to its tile class. The two lists occupy opposite ends of one allocation and share a count/sentinel area. The tall launch bound uses the fact that each tall entry covers at least 97 routed rows. Existing tile sizes and arithmetic are unchanged; this is a dispatch-list split, not a new expert-distribution algorithm or a demonstrated elimination of all padded work.

The initial persistent block scheduler that repeatedly claimed entries was slower in the server run and was discarded. The retained version lets CUDA schedule blocks over compacted lists. The final Nsight Systems sample showed `expert_kernel` at 648.23 ms versus 619.93 ms in the baseline sample. Trace-to-trace variation and the lack of a repeated matched profile prevent a causal estimate, but this result does not show an improvement.

### Dense FFN materialization

`gated_mma` can write the GEGLU result directly as FP16. Graph dispatch uses this path only when the adjacent gate/up/GEGLU/down nodes, packed Q4 down projection, alignment and graph-memory checks pass. It sends that FP16 buffer directly to the existing packed Q4 down GEMM instead of writing FP32 output and running a separate conversion kernel. Padding rows are initialized for the packed GEMM. The internal kernel declaration is in `volta-fp16/kernel.cuh`; graph eligibility and dispatch are in `ggml-cuda.cu`.

The final prefill trace exercised the FP16 epilogue 65 times and removed 65 separate conversion launches relative to the prior path (865 to 800 conversions in the compared trace counts). It still materializes an FP16 intermediate between GEGLU and down projection; the whole FFN is not a single fused kernel. The final `Kernel` plus `gated_mma` time was 584.70 ms versus 581.43 ms in the baseline trace. Removing launches is verified; faster end-to-end execution is not.

### INT4/MMA investigation and rejected variants

An attempt to combine Q4 scale handling in the MMA fragment was reverted after the combined experiment was slower. A launch-bounds experiment intended to allow two CTAs per SM caused register spills (44-56 bytes/thread local stores and 44-52 bytes/thread local loads) and was removed. The retained packed Q4 GEMM path is unchanged. The unpack-to-MMA pipeline has not yet been structurally redesigned, and no Volta Tensor Core utilization counter was collected.

## Correctness and measured decisions

- `test-volta-q4-exact` passed on the final candidate build.
- Raw Lumen prefill comparison covered 767 scored vectors. `max_logit_diff=0`, KLD 0, cosine 1, zero top-1 flips and zero changed vectors.
- The final server trace showed 150 `volta_store_kv` launches, 25 `volta_fa_tile_512_ws` launches, 580 routed expert kernel launches, 720 dense `Kernel` launches and 145 `gated_mma` launches. Its recorded durations were 55.79 ms, 221.56 ms, 648.23 ms, 452.59 ms and 132.11 ms respectively. This single trace is diagnostic only.
- Server measurements did not demonstrate a robust throughput gain. The 10K tok/s goal remains open.
- The candidate CUDA shared library is `/tmp/lumen-structured.FDwwPy/final.so`. At the end of this record, `build-paged/bin/libggml-cuda.so.1` was still a different file; the candidate had not been installed as the runtime default.

## Reproduction

The helper used for the server samples is `/tmp/lumen-structured.FDwwPy/native-defaults-installed`. It launches the model with one visible V100 and `gemma4.recurrent.default_passes=int:1`; its default probe sends four fresh 10,000-token requests. Example baseline invocation:

```sh
LUMEN_NATIVE_BIN="$PWD/build-paged/bin" \
  /tmp/lumen-structured.FDwwPy/native-defaults-installed baseline
```

For the candidate library, pass `PREFILL_CUDA_LIB=/tmp/lumen-structured.FDwwPy/final.so`. The helper invokes `llama-server` directly, so pass `--ctk f16 --ctv f16` as helper arguments to measure F16 KV; the launcher environment variable is not read by this helper. The exact captured values and startup options are in the JSONL and log files listed above.

## Remaining work

The structural changes above have correctness coverage but do not meet the target. The next work needs to identify why a one-V100 pass is around 4.9K tok/s, then redesign the actual GEMM execution path and remeasure matched model traces. In particular, measure per-expert routed row distributions and scheduler idle/padding costs; profile Volta Tensor Core utilization and register occupancy for dense Q4 MMA; and prototype an INT4 unpack/MMA pipeline that avoids the measured register-spill failure. Evaluate further producer-consumer fusion only where it removes a real intermediate or kernel launch without adding spills or breaking graph safety. Use matched repeated 10K server runs with both FP8 and F16 KV and compare raw logits before making a speed claim.

## 2026-12-21 launcher pass

### Hypothesis and baseline

The target invocation requires one recurrent pass. The launcher default was four passes, so an invocation that did not set `LOOP_PASSES=1` did not match the target and spent extra compute on recurrent work. The target's measured warm prefill was still only about 4.9K tokens/s when the pass count was explicitly set to one. The launcher is symlinked from `/mnt/openwebui/AIKAR/Lumen-4-Pulsar/start.sh` to this checkout's `start.sh`.

Hardware was two Tesla V100-SXM2-16GB cards in the host; the run selected only UUID `GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92` (CUDA-visible device 0). Driver was 580.196.07, CUDA 13.0. The build was the existing `build-paged/bin/llama-server` and CUDA library. The model and decision LoRA were `/mnt/openwebui/AIKAR/Lumen-4-Pulsar/Lumen-4-MoE-Rocovite-Alpha-long01-GEV.gguf`. The measured server path loaded the configured mmproj, used context 262144, FP16 activations, paged FP8 E4M3 K/V, ubatch 2048, and fresh 10,000-token prompts (`cache_n=0`). Requests generated one token. No model weights or backend code changed in this pass.

With `LOOP_PASSES=1` and the launcher default `PARALLEL=4`, fresh-request rates were 4710.24, 4944.91, 4939.94 and 4996.51 tokens/s; warm median was 4944.91 tokens/s. A repeat after changing the launcher default and leaving `LOOP_PASSES` unset returned 4721.78, 4924.83, 4930.58 and 4964.79 tokens/s; warm median was 4930.58 tokens/s. This confirms the new default invokes the same one-pass path but does not increase one-pass throughput. With `PARALLEL=1`, the rates were 4401.18, 4652.15, 4672.14 and 4662.42 tokens/s; warm median was 4662.42 tokens/s, so the four-slot default was retained.

### Profile and experiments

An Nsight Systems CUDA trace of one 10K request through the actual launcher measured 4720.81 tokens/s. Filtering the SQLite trace to the request interval gives 473 Unified Memory page-fault events (3,093 pages). The largest kernel groups in that interval were routed expert GEMMs (about 612 ms across four kernel variants), flash-attention kernels (about 353 ms across two variants), and dense/gated Q4 GEMMs (about 560 ms across five variants), followed by KV stores (40 ms). The full process trace also contains startup work; the 145 ms of expert weight repacking appears there, not in the measured prompt interval. These measurements point at backend GEMM and attention work rather than a launcher-only change.

Changing `GGML_CUDA_VOLTA_KV_PREFETCH_MIB` from the paged default of 32 MiB to 512 MiB was rejected. Four 10K requests measured 1580.73, 3775.67, 3816.27 and 3807.64 tokens/s; the warm median was 3807.64 tokens/s. The larger prefetch setting reduced throughput in this run; the cause was not isolated. Existing runs at larger ubatches, alternative KV types, and previous routed/FFN changes are described earlier in this record; none established 10K tokens/s.

### Implementation and validation

An intermediate launcher edit temporarily changed the default loop count, then was reverted. The final `start.sh` keeps its prior default of four passes. All one-pass measurements in this investigation set `LOOP_PASSES=1` explicitly, so they use the requested target condition without changing normal launch behavior.

The tested one-slot and 512 MiB prefetch variants were slower, and the shared Q4 path matched the baseline. Compact/tall expert tiles measured 4933.78 tokens/s warm median. `LUMEN_PRECISION=q8_1` measured 1818.53, 1890.66, 1893.38 and 1899.60 tokens/s; warm median was 1893.38 tokens/s. Disabling expert layout measured a 4519.02 tokens/s warm median. Disabling the expert FP16 route measured 3334.40 tokens/s warm median. F16 KV measured 4902.50 tokens/s warm median. Two slots measured 4975.02 tokens/s warm median, within the run-to-run range of the four-slot baseline. CPU MoE offload measured 1466.82 tokens/s warm median while a background process used about 195% CPU, so this sample is confounded; it is not a valid CPU-offload comparison. No launcher or CUDA source change has yet improved 10K prefill. `bash -n start.sh` passed. The target remains open; the request-window profile points at routed expert and dense Q4 GEMM, plus attention, for backend work. Raw measurements and the Nsight trace are under `/tmp/lumen-start-after/`, `/tmp/lumen-start-parallel1/`, `/tmp/lumen-start-prefetch512/`, `/tmp/lumen-start-profile/`, `/tmp/lumen-start-sharedq4/`, `/tmp/lumen-start-q8_1/`, `/tmp/lumen-start-routed-compact-tall/`, `/tmp/lumen-start-cpu-moe8/`, `/tmp/lumen-start-expert-layout-off/`, `/tmp/lumen-start-expert-vector-off/`, `/tmp/lumen-start-f16kv/` and `/tmp/lumen-start-parallel2/`.

## 2026-12-21 dense Q4 tile experiment

### Hypothesis and exact baseline

The request-window profile attributes about 560 ms of summed kernel time to five dense/gated Q4 GEMM variants. The `n=2816`, `m>=512` branch in `ggml_cuda_volta_packed_q4` selects a 64-column CTA tile even though the same kernel already has a 128-column configuration for other shapes. For this output width, changing that branch to 128 columns should halve the CTA count. This may reduce scheduling overhead; the larger CTA may instead reduce occupancy or increase register/shared-memory use. Keep the change only if exact 10K throughput improves and correctness passes.

Baseline is the launcher default with `LOOP_PASSES=1`, one V100 UUID `GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92`, FP16 activations, paged FP8 E4M3 K/V, `PARALLEL=4`, `CTX_SIZE=262144`, `BATCH_SIZE=2048`, `UBATCH_SIZE=2048`, and four fresh 10K prompts. On 2026-12-21, rates were 4710.24, 4944.91, 4939.94 and 4996.51 tokens/s; warm median was 4944.91 tokens/s. Build is the local CUDA SM70 `build-paged` tree with CUTLASS 3.5.1. Previous attempts to raise throughput by switching to Q8_1 activation, disabling expert layout or changing the shared-Q4 small-row path were slower or neutral. Those changes targeted other dispatches and did not test this N64 dense tile.

### Experiment 1: combined dense Q4 N64/WM64 to N128/WM64 for n=2816

Candidate build command was `cmake --build /tmp/av70 --target ggml-cuda -j 8`. The actual CUTLASS change was M128/N64/warp-M64/warp-N32 to M128/N128/warp-M64/warp-N64; the output tile and warp-N dimension changed together. `ptxas` reported 220 registers and zero spill loads/stores. The rebuilt `test-volta-q4-exact` passed. Four fresh 10K requests measured 4751.31, 4957.38, 4962.49 and 4996.17 tokens/s; warm median was 4962.49 tokens/s. The matched baseline measured 4706.02, 4980.28, 4972.78 and 4977.64 tokens/s; warm median was 4977.64 tokens/s. The combined shape was 0.3% slower. This rejects the combined tile change but does not isolate N from warp-N.

### Experiment 2: N64 to N256 for n=2816

N128 did not reduce end-to-end time, so this test used the existing M128/N256/warp-M64/warp-N64 configuration for only `n=2816`. The output tile and warp-N dimension changed from the baseline. `ptxas` reported 228 registers and zero spill loads/stores. The rebuilt `test-volta-q4-exact` passed. Four fresh 10K requests measured 4654.01, 4951.20, 4949.94 and 4988.71 tokens/s; warm median was 4951.20 tokens/s. Compared with the matched baseline of 4977.64, this combined shape was 0.5% slower. It does not isolate N from warp-N.

### Experiment 3: N64 to N32 for n=2816

The N64/N128/N256 combined-shape trials did not improve end-to-end throughput. This candidate changed both N64/warp-M64 to N32/warp-M32 while keeping M128/warp-N32. `ptxas` reported zero spills, and `test-volta-q4-exact` passed. Four fresh 10K requests measured 4667.39, 4912.21, 4914.48 and 4926.67 tokens/s; warm median was 4914.48, 1.3% below baseline. This rejects the combined shape but does not isolate N32. A separate N32/warp-M64 experiment is required before closing N tile width.

### Experiment 4: expert compact scheduling group size 4 to 2

The request trace attributes about 612 ms of kernel time to routed expert GEMMs. The current compact expert scheduler groups four adjacent tile entries when mapping blocks to expert columns. Smaller groups may expose uneven per-expert tile counts more evenly to the GPU scheduler, at a cost of less locality and more mapping overhead. Change only `expert_tile_group_size`, from 4 to 2; keep tile shapes, expert routing and arithmetic fixed. Baseline is the one-V100 one-pass workload above, with a matched N64 warm median of 4977.64 tokens/s. Build, Q4 correctness and four fresh 10K requests will decide whether to keep this mapping.

The group-size-2 build passed `test-volta-q4-exact`. Four fresh requests measured 4655.57, 4938.59, 4954.96 and 4979.66 tokens/s; warm median was 4954.96 tokens/s, 0.5% below N64. Decision: reject and restore group size 4. Finer scheduling did not improve this model run.

### Experiment 5: expert compact scheduling group size 4 to 8

Since group size 2 was slower, test the opposite direction once: grouping eight entries may reduce block-index mapping overhead and improve locality for adjacent tiles. This may worsen balance when experts have different tile counts. Change only `expert_tile_group_size`; preserve all tile and compute settings. Compare against the same matched N64 baseline. If group 8 also fails to improve, treat group-size scheduling granularity as exhausted for this workload and focus subsequent work on the kernel's data movement or arithmetic.

Group size 8 passed `test-volta-q4-exact`. Four fresh requests measured 4660.84, 4910.35, 4939.04 and 4955.65 tokens/s; warm median was 4939.04 tokens/s, 0.8% below N64. Decision: reject and restore group size 4. Together with group size 2, this shows no measured gain from changing compact scheduling granularity.

### Experiment 6: lower tall-tile threshold from 97 to 65 rows

The tall path uses a 128-row kernel only for chunks with at least 97 rows. Residual expert chunks of 65-96 rows are handled by two smaller tiles, while one 128-row tile would use fewer CTAs at the cost of additional masked work. Lowering the threshold to 65 tests whether CTA reduction outweighs padding for this workload. Keep compact group size 4 and all GEMM tile shapes fixed. Compare Q4 correctness and four fresh 10K requests to the matched N64 baseline; retain the threshold only for a clear end-to-end gain.

The threshold-65 build passed `test-volta-q4-exact`. Four fresh requests measured 4727.39, 4928.34, 4933.36 and 4966.34 tokens/s; warm median was 4933.36 tokens/s, 0.9% below N64. Decision: reject and restore threshold 97. Scheduling 65-96 row chunks as one 128-row tile did not repay the masked work for this run.

### Experiment 7: bypass L1 for streamed routed Q4 weights

The packed expert weight iterator reads Q4 payload words and scales with default `ld.global` caching. Per-expert weight tensors are much larger than the V100 L1, and accesses stream through K, so L1 may evict activations without providing useful weight reuse. Test `ld.global.cg` for only expert Q4 payload and scale loads; this bypasses L1 while retaining L2. Keep routing, tile shapes, and arithmetic unchanged. Baseline is matched N64 at 4977.64 warm median tokens/s. Verify exact Q4 output and compare four fresh 10K requests. If performance falls, restore default caching; this will also test whether cross-tile L1 reuse matters more than avoiding cache pollution.

The `.cg` build passed `test-volta-q4-exact`. Four fresh requests measured 4665.41, 4920.93, 4923.60 and 4959.76 tokens/s; warm median was 4923.60 tokens/s, 1.1% below baseline. Decision: reject L1 bypass. The result suggests the L1 path provides useful locality or that its bypass adds cost.

### Experiment 8: use streaming L1 eviction policy for routed Q4 weights

Since bypassing L1 was slower, test `ld.global.cs` for the same expert Q4 loads. The streaming policy keeps the L1 path available while marking these sequential weight reads for eviction priority. This may preserve short-range reuse and reduce displacement of more reusable data. Change only the cache modifier, keep arithmetic and routing fixed, and compare exact correctness plus four fresh 10K requests to the matched baseline.

The `.cs` build passed `test-volta-q4-exact`. Four fresh requests measured 4687.16, 4933.29, 4935.20 and 4990.44 tokens/s; warm median was 4935.20 tokens/s, 0.9% below baseline. Decision: reject and restore default `ld.global` caching. Both L1 bypass and streaming eviction were slower, so the normal cache policy stays.

### Experiment 9: UVM KV prefetch 32 to 64 MiB

The launcher baseline uses 32 MiB prefetch for paged KV. A previous 512 MiB experiment fell to 3807.64 warm median tokens/s, showing that a large prefetch can displace useful working data or create transfer pressure. Test 64 MiB as a bounded increase: it may reduce repeated UVM faults without the large speculative footprint. Keep model, one-pass, context, KV type, slots and batch fixed. Compare four fresh 10K requests; record UVM profile only if the throughput moves clearly.

On the same build, 64 MiB measured 4664.44, 4939.23, 4950.25 and 4974.74 tokens/s (warm median 4950.25). The matched 32 MiB run measured 4764.63, 4958.17, 4955.54 and 4982.62 (warm median 4958.17). The 64 MiB result was 0.2% slower, within noise. Decision: keep 32 MiB. The 512 MiB failure and neutral 64 MiB run do not support increasing prefetch yet.

### Experiment 10: UVM KV prefetch 32 to 128 MiB

Test one intermediate value between the neutral 64 MiB result and the failed 512 MiB result. The hypothesis is that 128 MiB can cover more nearby KV pages while staying below the footprint that caused the 512 MiB throughput drop. This remains a speculative tuning test because the 10K trace saw only 3,093 faulted pages and fault timing has not been isolated. Compare four fresh requests to the same-build 32 MiB median; do not accept a marginal difference within run variation.

The 128 MiB run measured 4789.35, 4963.69, 4948.28 and 4968.95 tokens/s; warm median was 4963.69, 0.1% above the matched 32 MiB median. Decision: neutral, keep 32 MiB. The 64 and 128 MiB measurements are within noise, while 512 MiB was slower.

### Experiment 11: UVM KV prefetch 32 to 256 MiB

Measure the final midpoint before the previously failed 512 MiB value. The hypothesis is that a larger prefetched working window may reduce faults if 128 MiB is too small, while avoiding the 512 MiB footprint. Keep all other settings fixed and compare four fresh 10K prompts with the same-build 32 MiB baseline. Treat only a repeatable gain beyond run variation as evidence to change the default.

The 256 MiB run measured 4681.46, 4936.74, 4924.39 and 4944.68 tokens/s; warm median was 4936.74, 0.4% below the same-build 32 MiB median. Decision: keep 32 MiB. The 64, 128 and 256 MiB values did not improve throughput; 512 MiB was substantially worse. Further prefetch-size tuning is not justified by these measurements.

## Additional profile analysis

The existing Nsight Systems request window (2.170 s) contains 6,364 CUDA kernels with 1.859 s total non-overlapping kernel time (85.7% of the request window). This rejects a launch-gap-only explanation for the 2x target gap; work inside the kernels must also fall. The largest groups include routed expert kernels, dense Q4 GEMMs and both Volta flash-attention paths. Nsight Compute remains blocked by `ERR_NVGPUCTRPERM`, so instruction-level utilization and occupancy counters are unavailable. `nvidia-smi dmon` sampled the P620 by mistake on the first attempt; that file is invalid for the V100 workload. A corrected run monitored V100 UUID `GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92`, but the 1-second sample cadence is too coarse to infer per-kernel occupancy. The corrected raw trace and samples are under `/tmp/lumen-start-telemetry/`.

### Experiment 12: fast tanh intrinsic in CUDA GELU paths

The Volta expert and dense gated kernels evaluate the same tanh-based GELU approximation in their epilogues. The hypothesis that `tanhf` uses a slow accurate implementation was rejected before benchmarking: the SM70 build already passes `-use_fast_math`, and replacing `tanhf` with `__tanhf` failed compilation because this CUDA 13 toolchain resolved it as a host function in this translation unit. No throughput or correctness data were collected. The source was restored. This avoids repeating the fast-math optimization that the current build already applies.

### Experiment 13: dense Q4 warp-M tile 64 to 32

The call is `launch<M,N,WM,WN,Width,...>`; the third parameter is warp-M, while the CUTLASS K dimension remains 32. This experiment changed M128/N64/WM64/WN32 to M128/N64/WM32/WN32. A smaller warp-M tile may lower per-thread accumulator pressure and improve occupancy, while changing how rows map across warps. Keep block M, N, K and warp-N fixed, and compare exact Q4 correctness plus four fresh 10K requests.

WM32 passed `test-volta-q4-exact`; ptxas reported zero spills. Four fresh requests measured 4639.57, 4881.86, 4898.74 and 4944.19 tokens/s; warm median was 4898.74, 1.2% below the matched WM64 result. Decision: reject and restore WM64. This result is about warp row mapping, not K-loop count or shared-memory K staging.

### Experiment 14: dense Q4 GEMM swizzle width 8 to 1

The combined N32/warp-M32, N128/warp-N64 and N256/warp-N64 shapes did not improve throughput. Test only the CUTLASS identity swizzle width for the dense `n=2816`, `m>=512` branch. Width 1 may preserve nearby row-tile locality in L2; width 8 may distribute CTAs more evenly. Keep M/N/warp-M/warp-N and arithmetic fixed, run Q4 correctness and four fresh 10K prompts, and compare to matched width 8. This isolates CTA order from tile shape.

Width 1 passed `test-volta-q4-exact`. Rates were 4677.26, 4948.41, 4930.79 and 4978.92 tokens/s; warm median was 4948.41, 0.6% below the matched width-8 baseline. Decision: reject width 1. Test the middle width 4 once before closing the swizzle axis.

Width 4 is the final swizzle-granularity point between the tested width 1 and current width 8. Keep every other setting fixed and compare exact correctness plus four fresh requests. This checks whether a moderate CTA-order grouping balances the width-1 locality and width-8 distribution behavior.

Width 4 passed `test-volta-q4-exact`. Four fresh requests measured 4666.74, 4939.64, 4939.59 and 4984.35 tokens/s; warm median was 4939.64, 0.8% below the width-8 baseline. Decision: restore width 8 and close this swizzle axis.

### Experiment 16: CUDA batch/ubatch 2048 to 4096

The source-level dense Q4 tile, K-loop and swizzle tests did not improve throughput. The launcher's 2048 batch/ubatch splits a 10K prompt into five main chunks; 4096 should reduce chunk count and give the CUDA GEMMs more rows, possibly improving weight reuse and SM occupancy. It also increases temporary and KV pressure on the 16 GiB V100. This is a dispatch-shape experiment, with one GPU, one pass, 262144 context, FP16 activation, paged FP8 KV, four slots, and batch=ubatch=4096. Measure startup/allocation success and four fresh 10K requests against the existing 2048 baseline. Do not keep it if memory faults or request latency outweigh the larger GEMMs.

The server started with ubatch 4096 and completed all requests, but rates fell to 2477.49, 2764.74, 2833.56 and 2831.54 tokens/s; warm median was 2831.54. This result is invalid as a GPU batch comparison: `start.sh` selected `-ncmoe 6` because the automatic all-GPU MoE condition only applies to ubatch 1152 or 2048. The CPU-offload change confounded the result. The same issue affected experiment 17 at 3072. Keep both raw records, but exclude them from batch-size conclusions.

### Experiment 17: CUDA batch/ubatch 2048 to 3072

The 3072 run measured 2314.53, 2476.54, 2478.67 and 2488.91 tokens/s, with CPU MoE offload active as described above. Do not interpret these values as a CUDA batch-size effect. Rerun 4096 with `N_CPU_MOE=0` explicitly set so the model remains on GPU; record whether the larger batch fits and its matched throughput. If it fails allocation, that is the relevant GPU-only constraint.

### Experiment 18: batch/ubatch 4096 with CPU MoE offload disabled

Repeat the 4096 run from experiment 16 with `N_CPU_MOE=0` explicitly set. This holds expert placement constant with the 2048 baseline and fixes the confound discovered in experiments 16 and 17. Do not draw conclusions from those earlier rates. Measure startup allocation, four fresh prompts and any UVM activity; retain 4096 only if it improves on the 2048 baseline without moving experts to CPU.

With CPU offload disabled, 4096 measured 4039.92, 4118.14, 1538.71 and 4633.29 tokens/s; warm median was 4118.14, 17% below baseline. The server log reported `failed to find a memory slot for batch of size 4096` twice. This gives a concrete cause for the unstable latency: the configured row batch exceeds available server memory slots and triggers retries. Reject 4096. Test 3072 with `N_CPU_MOE=0` to determine whether the same limit applies below 4096.

### Experiment 19: batch/ubatch 3072 with CPU MoE offload disabled

Rerun 3072 from experiment 17 with `N_CPU_MOE=0`. This separates the server memory-slot limit from the earlier CPU offload confound. The same one-GPU, one-pass, long-context, FP8 KV workload applies. Record allocation warnings and four fresh rates; keep the 2048 setting unless 3072 is both stable and faster.

With CPU offload disabled, 3072 measured 4232.80, 4612.64, 4625.51 and 4671.60 tokens/s; warm median was 4625.51. The server emitted five `failed to find a memory slot for batch of size 3072` warnings and retried with a smaller batch. This confirms the memory-slot issue below 4096 and explains the loss. Reject 3072. Test 2560 with CPU offload disabled to locate whether there is a usable batch between 2048 and 3072.

### Experiment 20: batch/ubatch 2560 with CPU MoE offload disabled

Set batch=ubatch=2560 and explicitly set `N_CPU_MOE=0`, keeping all other settings fixed. This tests the nearest moderate increase over the known-good 2048 while avoiding the CPU offload confound. Record slot warnings and four fresh rates. Do not retain a size that triggers KV-slot retries.

2560 measured 4291.64, 4702.66, 4685.42 and 4685.10 tokens/s; warm median was 4685.42. The server reported failed memory-slot allocations at 2560 and 2320, then retried smaller batches. Reject 2560. Test 2304 with CPU offload disabled as the closest remaining point above 2048; if it retries too, close batch sizes above 2048.

### Experiment 21: batch/ubatch 2304 with CPU MoE offload disabled

Run batch=ubatch=2304 with `N_CPU_MOE=0`. This is a narrow test around the observed slot threshold, with the same fixed one-pass GPU workload. Keep it only if the server does not retry and the warm throughput beats the 2048 baseline.

2304 measured 4128.00, 4471.32, 4475.88 and 4519.94 tokens/s; warm median was 4475.88. The server logged repeated memory-slot failures at batch 2304 and retried smaller. Reject 2304. Test 2176 once to confirm the practical boundary immediately above 2048.

### Experiment 22: batch/ubatch 2176 with CPU MoE offload disabled

Run batch=ubatch=2176 with `N_CPU_MOE=0` and the same one-pass workload. This final small increment checks whether 2048 is a hard slot boundary or whether a narrow range above it fits. Record server retry warnings and four fresh rates; do not keep a size that triggers retries.

2176 measured 4131.98, 4500.79, 4500.13 and 4530.15 tokens/s; warm median was 4500.79. The server reported repeated memory-slot failures, including retry sizes 1296 and 2176. Reject 2176 and close the batch-size sweep for context 262144: 2048 is the stable upper setting.

### Experiment 23: context 16384 with batch/ubatch 4096

The context-16384 run with batch 2048 previously improved warm median by about 1.8%, while batch 4096 under context 262144 triggered KV slot retries. Test context=16384, batch=ubatch=4096, and `N_CPU_MOE=0`. A smaller KV allocation may permit the larger CUDA batch without slot retries and could combine the two gains. Verify no retry warnings and compare four fresh 10K requests against the context-16384/2048 result (about 5032 tok/s warm median). This experiment is workload-specific to 10K prompts and must not change the launcher's long-context default.

The run measured 3564.23, 2229.54, 3970.77 and 3807.05 tokens/s; warm median was 3807.05. The server still logged failed memory-slot and KV-cache allocation retries for batch 4096, despite the smaller context. Reject this configuration. Test `PARALLEL=1` with 4096 to determine whether fewer slots permit the larger batch; compare to the existing context-16384/parallel-1/2048 measurement.

### Experiment 24: context 16384, one slot, batch/ubatch 4096

Use `CTX_SIZE=16384`, `PARALLEL=1`, `BATCH_SIZE=4096`, `UBATCH_SIZE=4096`, and `N_CPU_MOE=0`. This tests whether the four-slot KV layout caused the 4096 slot failure. Keep only if allocation retries stop and throughput exceeds the matched one-slot/2048 run.

The run measured 4234.85, 4690.42, 4693.49 and 4690.38 tokens/s; warm median was 4690.42. The server logged repeated batch-4096 slot failures with only one slot. Reject 4096 and close larger-batch tuning: the KV slot limit is not fixed by slot count or context alone.

### Experiment 25: dense Q4 M tile 128 to 64

The current dense Q4 `n=2816`, `m>=512` branch uses M128/N64/K64 and ptxas reports 220 registers with no spills. Test the already-supported M64/N64/K64 CUTLASS configuration. Smaller M may reduce accumulator/register pressure and improve active CTAs, but it doubles row tiles and repeats Q4 weight loads. Record ptxas resource use, exact Q4 test, and four fresh 10K requests against matched M128. Keep M64 only if model throughput improves beyond run variation.

The M64 build passed `test-volta-q4-exact`; ptxas reported 126 registers, 24,576 bytes shared memory and zero spills for the target packed-Q4 shape, versus M128's 220 registers and zero spills. Rates were 4719.87, 4912.05, 4908.26 and 4950.71 tokens/s; warm median was 4908.26, 1.4% below M128. Lower register use did not offset repeated weight loads and additional row tiles. Reject M64 and restore M128.

### Experiment 26: dense Q4 N64 to 32 with fixed warp tile

The previous N32 run also changed warp-M and cannot isolate N. Test `launch<128,32,64,32,8,...>`: keep CTA M128, warp-M64, warp-N32, K32, and swizzle 8 fixed; change only CTA N64 to N32. This uses fewer output columns per CTA and may improve occupancy at the cost of twice as many N tiles. Run the exact test and four fresh 10K prompts against matched N64. This corrects the earlier combined-shape experiment.

The isolated N32 build passed `test-volta-q4-exact`. Rates were 4595.28, 4878.70, 4868.09 and 4912.40 tokens/s; warm median was 4878.70, 2.0% below N64. Reject N32. Test N128 with the same warp tile fixed to N32 to separate CTA N from warp-N.

### Experiment 27: dense Q4 N64 to 128 with fixed warp tile

Use `launch<128,128,64,32,8,...>`, keeping M128, warp-M64, warp-N32, K32 and swizzle 8 fixed while changing only CTA N64 to N128. This differs from the earlier N128 experiment, which also changed warp-N32 to warp-N64. Build resource use, exact correctness and four 10K runs determine whether the larger CTA N helps by reducing CTA count.

The isolated N128 build passed `test-volta-q4-exact`. Four fresh requests measured 4663.58, 4931.89, 4904.79 and 4947.86 tokens/s; warm median was 4931.89, 0.9% below baseline. Reject N128. With isolated N32 and N128 both slower, retain N64.

### Experiment 28: CUDA graph chunk size 512 to 0

The baseline CUDA backend captures graphs in chunks of 512 ggml nodes. Nsight Systems showed 85.7% kernel-active time over the 10K request window, leaving at most about 14% for launch and synchronization overhead. Test `GGML_CUDA_GRAPH_CHUNK_SIZE=0`, which captures the whole supported graph, to reduce chunk launch gaps. This is a runtime CUDA graph change with no source edits. Use the same one-GPU, one-pass, 262144-context, 2048 batch/ubatch, FP16 activation, FP8 KV workload; verify that graph capture succeeds and compare four fresh 10K requests. The possible gain is bounded by the measured non-kernel portion, so this is not expected to close the full 2x gap alone.

Whole-graph capture completed. Four fresh requests measured 4715.03, 4889.43, 4922.13 and 4950.18 tokens/s; warm median was 4922.13, 1.1% below the matched 512-node baseline. Reject chunk size 0. Test 1024 nodes once to check if moderate chunking reduces overhead without the whole-graph regression.

### Experiment 29: CUDA graph chunk size 512 to 1024

Set `GGML_CUDA_GRAPH_CHUNK_SIZE=1024` with the same one-GPU one-pass workload. This halves the expected graph-launch count relative to 512 while keeping capture size below the whole-graph candidate. Compare four fresh 10K requests and confirm there are no capture or memory errors. Keep 512 unless 1024 yields a clear improvement.

Chunk 1024 completed with rates 4725.89, 4915.05, 4920.90 and 4955.99 tokens/s; warm median was 4920.90, 1.1% below the 512-node baseline. Reject 1024 and retain the default 512. Larger graph chunks did not reduce end-to-end launch overhead for this model.

### Experiment 30: disable CUDA unified memory

The 10K Nsight trace saw 3,093 UVM faulted pages, but increasing prefetch did not help. Test `GGML_CUDA_ENABLE_UNIFIED_MEMORY=0` with `N_CPU_MOE=0`, one V100, one pass, 2048 batch/ubatch, paged FP8 KV and 262144 context. If the model and runtime buffers fit in device memory, removing managed-memory faults may improve prefill. If allocation fails, record the exact error and retain UVM. Compare four fresh requests only after a clean startup.

The non-UVM server failed during `warm_decode_buckets` with `failed to allocate compute pp buffers`; no benchmark requests completed. This is consistent with the 16 GiB device being unable to hold the model and full-context compute buffers without managed memory. The failure was captured in `/tmp/lumen-start-uvm0/server.log`. Retry with context 16384, still enough for a 10K prompt, before rejecting resident-only placement.

### Experiment 31: disable UVM at context 16384

Repeat experiment 30 with `CTX_SIZE=16384`, keeping `N_CPU_MOE=0` and batch/ubatch 2048. The smaller slot allocation may allow model weights and compute buffers to stay resident on the V100. Measure only if startup succeeds; compare four fresh 10K prompts with the context-16384 UVM-enabled baseline.

Context 16384 still failed during warm decode with `failed to allocate compute pp buffers`; no request benchmark completed. Managed memory is required even when the KV context is reduced to 16K. Reject non-UVM placement for this device/model.

### Graph capture diagnostic

The chunk-size 0 and 1024 tests were slower than default 512. Before drawing a source-level conclusion, run one 10K request with `GGML_CUDA_GRAPH_DEBUG=1` to confirm whether the serving graph is eligible for CUDA capture or falls back due to an unsupported node. Preserve the debug log; graph chunk comparisons are not meaningful if the path is disabled.

With `-v`, the debug run showed CUDA graph warmup/reuse for decode and no `disabling CUDA graphs due to unsupported node type` message. The prefill request itself reported zero graph reuses, so the graph-chunk results are still cold-capture measurements. The raw debug log is `/tmp/lumen-start-graph-debug-verbose/server.log`.

### Experiment 32: dense Q4 CUTLASS pipeline stages 2 to 3

The dense Q4 target uses a two-stage `MmaPipelined` shared-memory pipeline. Test three stages for only the `n=2816`, `m>=512` shape. A third stage may overlap Q4 load/dequant with MMA for longer K loops, but it increases shared memory to the 48 KiB limit and may reduce resident CTAs. Add a `Stages` template parameter defaulting to 2 so other kernels remain unchanged. Inspect ptxas registers/shared memory/spills, run `test-volta-q4-exact`, and measure four fresh 10K requests. Reject if resource limits or end-to-end time worsen.

CUTLASS 3.5.1 did not instantiate the SM70 tensor-op `Gemm` specialization with `Stages=3`; compilation failed with an incomplete `DefaultGemm` type before ptxas or tests. No runtime measurements exist. The source experiment parameter can now be used to test the supported one-stage path; if that fails too, remove the parameter and close pipeline-depth tuning.

### Experiment 33: dense Q4 CUTLASS pipeline stages 2 to 1

Use the same isolated `n=2816`, `m>=512` branch with one stage. Fewer shared-memory buffers may allow more resident CTAs, at the cost of losing producer/consumer overlap. Build resource use, exact Q4 correctness and four fresh 10K requests decide whether the smaller stage helps. Keep the default two stages unless a clear model-level gain appears.

CUTLASS 3.5.1 also failed to instantiate the SM70 tensor-op `MmaPipelined` specialization with `Stages=1` (`too few arguments for class template cutlass::gemm::threadblock::MmaPipelined`), followed by dependent `Gemm` type errors. No ptxas, correctness or runtime measurements exist. Remove the stage parameter and shape dispatch; keep CUTLASS's original two-stage configuration. The one-stage attempt failed for a template interface reason, not a measured performance reason.

After restoring the original two-stage source, rebuilding `/tmp/av70` succeeded and `ctest --test-dir /tmp/av70 -R volta-q4-exact --output-on-failure` passed. A fresh 4-request run with one V100, one pass, context 16384, batch/ubatch 2048, `N_CPU_MOE=0`, paged FP8 KV and exact 10000-token requests measured 4968.49, 5231.30, 5215.37 and 5212.91 tok/s. Warm median: 5215.37 tok/s. This re-establishes a source-restored baseline; it is about 3.6% above the earlier 5032 tok/s context-16384 sample, but remains about 48% below target. The log is `/tmp/lumen-start-restored/server.log`.

### Experiment 34: inspect a vLLM SM70 AWQ kernel for Lumen Q4 reuse

User requested trying vLLM kernels. Inspect and attempt to reuse the Volta path from `Z841973620/vLLM-Volta` at commit `2dd32968f9e308da0232420ebb11247180f72360`, specifically `csrc/quantization/awq/awq_sm70_gemm.cu` and `csrc/quantization/awq/tm_registry_sm70.cu`. The fork's V100 path calls LMDeploy TurboMind's SM70 `s884h` GEMM and is Apache-2.0. Determine whether the compute kernel can consume this model's Q4_0 blocks and whether it can be built as a ggml CUDA kernel; only integrate and measure if weight encoding and launch contract match without adding a model-wide repack.

The source spike did not yield a drop-in for this workload. `awq_sm70_gemm.cu` is a PyTorch operator wrapper, depends on TurboMind runtime types/registry/workspace, and accepts AWQ `int32` weights plus per-group scales and packed zero points. Lumen is GGUF Q4_0: signed symmetric 4-bit values with one FP16 scale per 32 K values and no zero-point tensor. The fork's `awq_sm70_prepare()` explicitly converts AWQ weights and scales into TurboMind's packed layout, including temporary dense `[K,N]` FP16 tensors. The server has only a 16 GiB V100 and currently uses managed-memory expert weights, so that conversion path cannot be inserted without a separate streaming repack and a different ggml operator contract. No build or performance result is claimed; the incompatible wrapper is rejected as a direct import. Reuse of only the underlying TurboMind `s884h` device kernel remains a possible isolated port, but requires extracting its source/dependencies and implementing a Q4_0 adapter before it can be compared fairly.

The fork also contains an SM70 Triton unified-attention path, but its explicit SM70 tuning hook splits query heads only for `max_seqlen_q == 1` decode. The current workload has long prefill sequences (`max_seqlen_q > 1`), so that hook does not apply. Porting the general PyTorch/Triton paged-attention operator into ggml would require a separate runtime and KV-layout integration, not a kernel substitution.

This source and dispatch study is a feasibility experiment, not a throughput result. It does not close the 10K tok/s target. Keep the existing packed-Q4 CUDA path unchanged while pursuing a kernel-level optimization with a direct ggml contract.

### Experiment 35: routed expert GEMM output tile N128 to N64

The Nsight Systems profile attributes the largest request-time CUDA groups to routed expert GEMMs. The current expert CUTLASS kernel uses an N128 CTA tile, four warps and up to 248 registers/thread with 32 KiB shared memory. Test N64, which halves the accumulator/output tile and uses two warps per CTA. This may lower per-thread register use and allow more active CTAs; it doubles CTA count and may increase weight traffic. Exact baseline is the restored 5215.37 tok/s warm median in experiment 33 on one V100, one pass, 16K context, batch/ubatch 2048, four fresh 10K prompts, paged FP8 KV and `N_CPU_MOE=0`. Build for SM70 with `/tmp/av70`, run the exact expert/Q4 correctness coverage, record ptxas registers/shared memory/spills, then compare four fresh prompts. Reject if correctness fails or median regresses.

## 2026-12-21 one-pass 10K follow-up

The existing experiment 35 log at `/tmp/lumen-start-expert-n64/server.log` contains 4857.32, 5068.97, 5081.23 and 5082.02 tok/s with a 16K context and three slot retries. Its warm median of 5081.23 is below experiment 33. The checkout has the original N128 source. Do not promote N64 or use a 16K context as the production reference.

### Installed reference and first hypotheses (12:20 UTC)

- Checkout `395f66ea85972b31a4d42f4d5dec260169298ec5`. The installed `build-paged/bin/libggml-cuda.so.1` SHA-256 was `fba8a729a1282224479de29ceb5050f4b54a8a3ce62bc915049520d4caa0595b`. Preserve an independent copy before testing. The previous scratch build in `/tmp/av70` has different contents.
- One Tesla V100-SXM2-16GB (physical index 2, UUID above), unchanged 180 W limit, observed SM clock around 1050 MHz, driver 580.196.07. NVCC 12.4.131, Release, SM70, native CPU, CUDA graphs, CUTLASS 3.5.1, NCCL unavailable. Build and test outside the installed directory. Host artifacts for this series live at `d=/tmp/lumen-10k.nRFYi2AN`.
- `LUMEN_GPUS=1 LOOP_PASSES=1 HOST=127.0.0.1 PORT=22749 /mnt/openwebui/AIKAR/Lumen-4-Pulsar/start.sh` with the original GEV Q4_0 model and embedded decision LoRA, mmproj-F16-volta, FP16 activations, paged E4M3 K/V, 262144 context, 4 slots, 2048 batch and microbatch. Do not change the launcher's four-pass default. Use identical input to the existing probe. Tokenize ten concatenated copies of README.md with special tokens, change the first token to 10000 + request index and send the first 10000 IDs to /completion with cache_prompt=false, n_predict=1, temperature=0 and return_tokens=true. Require prompt_n=10000 and cache_n=0 on every request. Record tok/s from prompt_per_second, discard the first for the warm median, and compare complete FP32 logit vectors before promoting any candidate.
- `"$d/bench" installed-a -lv 4` verified the one-pass override and offload of 31/31 layers. Results in order were 4677.62, 4940.79, 4937.25, 4981.97, 5016.85, 5004.11 tok/s (warm median 4981.97). All returned 21570. Idle slots were reclaimed at the original settings, including batch-2048 retries on the last three requests.
- `NSYS=1 LENS=10000 "$d/bench" baseline-nsys` used Nsight Systems 2023.4.4 with `--trace=cuda --sample=none --cpuctxsw=none`. The single traced request measured 4635.13 tok/s. From the first post-load pair_dense_q4 through the final kernel, the trace spans 2115.19 ms, 1963.88 ms summed kernel time. Experts took 647.97 ms, dense Kernel/Kernel2/gated_mma 584.52 ms and D512/D256 attention 221.21/150.52 ms. Four large gaps between microbatches total 124.58 ms. H2D copies total 251.26 MB and 53.76 ms and overlap the gaps. See `baseline-nsys/trace.nsys-rep`, `trace.sqlite` and `summary`. A separate two-request trace with GPU UM faults enabled failed in libcupti.so.12.4 on request two. Discard it. Hardware counters remain restricted (RmProfilingAdminOnly=1, prior ERR_NVGPUCTRPERM).
- Build with `"$d/config" && cmake --build "$d/build" --target llama-server test-volta-q4-exact test-volta-q4-raw-logits test-paged-flash-attn test-backend-ops -j 17`. The config uses `cmake -S . -B "$d/build" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_BUILD_RPATH_USE_ORIGIN=ON -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_NCCL=ON -DGGML_NATIVE=ON -DGGML_CUDA_VOLTA_CUTLASS=/home/user/volta-fp8/cutlass-3.5.1 -DLLAMA_OPENSSL=OFF -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=ON`.

### Experiment 36 - reduce paged mask traffic

The last H2D copy is 37027840 bytes, exactly 1808 x 10240 FP16 mask elements. The paged plan already expresses each visible interval as a span. Generate the existing blocked-bit representation directly from these spans for compatible CUDA prefill, including padding and the rotated SWA ring. Check the output against FP16 mask construction. Keep decode, other backends and unsupported layouts on the existing path. Compare the same workload and trace before accepting this change. This only addresses part of the inter-batch gap. Expert data movement, attention and dense MMA throughput require separate experiments.

The clean source rebuild produced CUDA SHA-256 `2e46775c814672aa3852857c2ab95dfe4927dc9585caeb4033d10404f1e793b3`. The original installed binary and clean source build differ in their dispatch, so measure both. `DUMP=1 "$d/bench" installed-logits` interposed on llama_get_logits_ith, recording each 262144-float vector before sampling. The six vectors occupied 6291456 bytes, SHA-256 `cbf2d28eddda3cff1b60a2f436694095f9f4ee2e163b6eb74998149ebed6a284`. The following samples each reproduced all six byte for byte.

| Run, 2026-12-21 UTC | 10K tok/s in request order | Warm median |
| --- | --- | ---: |
| installed-logits | 4678.64, 4954.87, 4948.38, 4969.05, 5009.05, 4992.68 | 4969.05 |
| source-ref | 4680.80, 4941.51, 4926.93, 4976.64, 4989.70, 4976.37 | 4976.37 |
| mask1 | 4836.29, 5104.42, 5107.18, 5150.48, 5181.19, 5172.41 | 5150.48 |
| source-ref-b | 4774.26, 4934.80, 4935.27, 4962.95, 4989.58, 4981.71 | 4962.95 |
| mask1-b | 4849.56, 5115.81, 5123.12, 5154.20, 5161.28, 5156.13 | 5154.20 |

Commands were `LUMEN_BIN_DIR="$d/base" "$d/run" source-ref`, `"$d/build-candidate" mask1`, `LLAMA_PAGED_KV_PACKED_MASK=1 "$d/run" mask1` and repeats with the -b suffix. The prototype patch is `$d/mask1.patch`. `LLAMA_PAGED_KV_PACKED_MASK=1 "$d/profile" mask1-nsys` measured 4825.98 tok/s. The same post-load interval now shows 99.96 MB H2D over 14.67 ms. The four inter-batch gaps total 54.23 ms. The effective reduction of 151.30 MB corresponds to the masks for the four later batches. Keep the mask change for broader validation.

### Experiment 37 - final cache writes for prompt chunks without outputs

The mask1 trace still runs 25 global attention kernels, including the last layer on all five microbatches, but executes only 145 large shared FFNs. For causal, paged Lumen evaluation with zero output rows, graph expansion should stop after writing the final K and V, as in the existing Raon1 no-output path. Do not skip any cache write or change the batch, head, pass or reduction order. Check the attention count, raw logits and the 10K model rate against mask1. Disable the optimization when output embeddings, callbacks or other consumers require the full graph.

`LUMEN_BIN_DIR="$d/base" "$d/raw" base-2048 base-2048 prefill 2048` and `LLAMA_PAGED_KV_PACKED_MASK=1 "$d/raw" mask1-2048 base-2048 prefill 2048` ran test-volta-q4-raw-logits on README.md, 1024-token microbatches, 1023 scored positions and the GEV adapter. Mask1 matched, with max_logit_diff=0, KLD=0, cosine=1, top1_flips=0, changed_vectors=0 and PPL=39.686242410.

The first experiment 37 build needed the algorithm header for std::none_of. The rebuilt `cacheonly.patch` returned directly after the KV writes. With LLAMA_PAGED_KV_PACKED_MASK=1 it measured 5046.46, 5147.02, 5169.61, 5208.57, 5200.53, 5204.50 (median 5200.53). All tokens agreed but all six logit vectors changed, maximum absolute difference 0.37289858. Reject this version. `"$d/profile" cacheonly-nsys` confirmed 21 D512 attention launches, 150 KV stores and three graph reallocations. Comparing kernel sequences with `python3 "$d/seq.py" mask1-nsys cacheonly-nsys` revealed a switch from Q8_1 activation quantization and mul_mat_vec_q to pack_vector and q4_mma_vec in the last shared FFN and output head. CUDA restores packed weights for unsupported zero-row matmuls when it prepares the graph. Test bypassing just the unneeded attention projections while retaining the existing zero-row FFN and output-head graph.

At 12:32 UTC, `"$d/build-candidate" cache2` and `LLAMA_PAGED_KV_PACKED_MASK=1 "$d/run" cache2` yielded 4928.97, 5173.16, 5173.70, 5195.57, 5215.37, 5207.82 (median 5195.57). The repeat cache2-b yielded 4919.29, 5160.81, 5154.83, 5179.71, 5204.76, 5202.58 (median 5179.71). Both matched all six installed vectors and the separate 1023-position cache2-2048 comparison to base-2048 was exact at PPL=39.686242410. The cache2-nsys trace shows 150 KV stores, 21 D512 calls (193.42 ms), but three same-size graph reallocations per request. The four largest gaps grew to 72.99 ms. Try keeping the final Q, attention and WO in the allocation order with ggml_build_forward_order. Require their computation only when reachable through an output, and retain the existing KV writes and zero-row FFN.

`cache3.patch` kept the same nodes in evaluation order using ggml_build_forward_order, with an alternate empty GET_ROWS source. On the same machine at 12:33 UTC, `"$d/build-candidate" cache3 && LLAMA_PAGED_KV_PACKED_MASK=1 "$d/run" cache3` gave 5053.86, 5271.28, 5249.44, 5258.87, 5280.05, 5263.65 (median 5263.65), all six vectors identical. The cache3-nsys trace shows zero graph reallocations, the four largest gaps sum to 56.62 ms, 150 KV stores, 125 D256 calls, 21 D512 calls and 1895.03 ms kernel time on a cold 4973.40 tok/s request. Keep this version pending broader validation.

### Experiment 38 - routed down projection stores

On the same GEV build with the original expert kernels, `LUMEN_BIN_DIR="$d/base" LD_PRELOAD="$d/capture.so" ROUTE_FILE="$d/routes.bin" LENS=10000 "$d/bench" routes && python3 "$d/routes.py"` recorded all 145 expert assignment matrices. The 2320000 token-expert pairs occupy 18560 expert groups. The median group has 41 rows, 8.74 percent are empty, the 90th percentile is 336 and the maximum is 1999. The dispatch issues 14476 x 128, 6404 x 64 and 11219 x 32 row tiles, with 13.01 percent extra padded work. The 128-row tiles contain 78.45 percent of useful rows.

A tall down CTA uses 244 registers/thread in cache2-nsys, taking 187.19 ms in aggregate. Try to remove the shuffle and scattered float2 output path by staging the accumulator in the existing shared memory. Compare against unchanged CUTLASS 3.5.1, SM70 release, 128-thread CTAs, N128 K32. A standalone replay uses the real 145 routing matrices and synthetic values, times only the four expert kernels with CUDA events and compares every output bit against the source-ref library. Use this for screening and repeat any faster version in llama-server. Do not interpret the replay as model throughput.

The cache3-b repeat of experiment 37 gave 5047.38, 5233.85, 5248.03, 5259.67, 5284.07, 5285.90 (median 5259.67) and the same 6 MiB SHA-256. The cache3-2048 test matched all 1023 positions at PPL 39.686242410.

At 12:37 UTC the replay used `cd "$d/lab" && ./compile orig && ./check orig`. Store full per-kernel milliseconds and resource reports as NAME.results and NAME.build. Each timing pass covers all 145 layers. Unchanged orig totals 651.06, 652.85, 654.62, 653.85, 653.39 ms with zero mismatched output bits. The first sm32 store assigned the wrong columns to lanes and failed comparison. Fix lane bit 3 to select column 8, and the next group of 16 accumulators to select column 4. The corrected sm32b matched, but NVCC generated a 512-byte stack frame on the unrelated gate and runtime ballooned to 9535.24, 9536.41, 9540.01 ms before cancellation. Moving the original gate unmodified to its own constexpr branch (sm32c) eliminated this. With no shuffles, directb measured 680.45, 682.11, 681.14, 680.11 ms vs another orig at 655.41, 656.42, 656.06, 655.41 ms. sm32c measured 656.74, 655.70, 656.80, 656.40, 656.86 ms. Both passed the full comparison and had zero spill stores or loads. Reject both. sm64c attempted to use 32 KiB in the 24 KiB short CTA and failed with illegal memory access. Test only 32 rows for the short CTA in sm64d.

### Experiment 39 - balance the warp tile for routed GEMMs

The M128 N128 CTA uses a 128x32 warp fragment, requiring a 160-element operand span per K step. Try two warp rows and two warp columns of 64x64 instead to cut this to 128. Keep the original 32x32 warp for 32-row tiles. Test both 64x32 and 32x64 on the 64-row tail. Also try 8 warps per M128 CTA at 64x32 to lower register pressure if the weight iterator fits. Use the same commands and full bit comparison as experiment 38.

At 12:38 UTC, `cd "$d/lab" && python3 warp.py && ./sweep sm64d balanced balanced2 eight` compiled without spills and all four variants matched all outputs. Replay times in ms follow.

| Variant | Tall gate/down registers | Five replays, ms |
| --- | --- | --- |
| sm64d, 64 shared rows for tall CTAs only | 248/246 | 653.97, 653.30, 655.91, 656.84, 657.09 |
| balanced, 64x64 warp for M128 only | 245/241 | 637.05, 634.74, 636.57, 636.87, 637.18 |
| balanced2, also 32x64 for M64 | 245/241 | 636.44, 637.37, 633.62, 637.46, 636.52 |
| eight, 8 warps of 64x32 for M128 | 145/145 | 684.18, 682.38, 682.55, 684.92, 683.92 |

Reject the shared epilogue and eight warps. The two four-warp results effectively tie, so limit the source change to the M128 instantiation. Compare this to cache3 at 5263.65 and 5259.67 tok/s with the same server workload and no other changes.

### Experiment 40 - D512 attention on the packed paged cache

In cache3-nsys the packed D512 kernel accounts for 193.54 ms across 21 calls. Its 512-thread CTA uses 4 query-key producer warps and 12 consumer warps, including 3 consumer slices of width 176, 176 and 160. Try two 256-wide consumer slices to reduce synchronization and use the register capacity released by 4 warps, and separately screen prefetch and skip-range changes. The four-way partition of the dot products, iteration order (second half of K first), mask, reduction and accumulation type must be preserved. First use an isolated SM70 harness with the same -use_fast_math flag as fattn.cu, 16 query heads, 2 KV heads, actual query and KV lengths, blocked-bit causal masks and deterministic synthetic packed inputs. Compare all output bytes against the original kernel. Verify a winning candidate in llama-server.

Experiment 39 server follow-up at 12:41 UTC. `"$d/build-candidate" warp1` and `CUDA_VISIBLE_DEVICES="$gpu" ctest --test-dir "$d/build" -R 'volta-q4-exact|paged-flash-attn' --output-on-failure` passed. With LLAMA_PAGED_KV_PACKED_MASK=1, run the following in order. The 6 MiB of output logits matched the installed reference in all three.

| Run | 10K tok/s in order | Warm median |
| --- | --- | ---: |
| warp1 | 5023.51, 5249.08, 5258.40, 5290.43, 5337.78, 5308.86 | 5290.43 |
| cache3-c using LUMEN_BIN_DIR="$d/cache3-lib" | 4955.92, 5186.37, 5197.86, 5213.20, 5256.44, 5227.51 | 5213.20 |
| warp1-b | 5061.86, 5237.14, 5246.55, 5273.63, 5313.15, 5301.26 | 5273.63 |

The warp1-nsys cold trace (4968.31 tok/s) measured 249.685 ms tall gate and 170.737 ms tall down, vs 260.662 ms and 166.602 ms on cache3-nsys. Only the tall gate shows a clear reduction here. Keep the 64x64 variant for the following trials, recheck the down kernel separately.

For experiment 40, `cd "$d/fa" && ./compile orig && RECORD=record ./check orig` produced a 317 MiB reference for Q/K lengths 2048/2048, 2048/4096, 2048/6144, 2048/8192, 1808/10240 and a partial 133/512. Report the first five CUDA event times weighted 4,4,4,4,5 for 21 calls. Per-shape timings are in *.results. `python3 variants.py`, then compile the variants with their matching .inc file and `REPS=15 ./check skip two skip2 orig`. Every output bit matched. Orig was 188.96 ms and 189.01 ms, skip (warp ballot to locate the last visible tile) 186.81 ms, two (12 warps, 2x256 consumers per producer) 222.74 ms, skip2 (both changes) 221.46 ms. Two increased the register count from 128 to 168 and performed worse. The skip versions used an 8-byte stack frame. Reject two and skip2. Try reducing the active barrier scope from all 16 warps to one group of four, reducing duplicate consumer code, and prefetching next-tile data. Preserve all arithmetic and compare with the same checks.

At 12:44 UTC `cd "$d/fa" && python3 groups.py && REPS=10 ./sweep grp shuffle unit compact pre2 pre4 all` produced 185.11, 246.11, 190.91, 201.79, 201.06, 197.78, 184.56 ms respectively. Per-group barriers (grp), reordered groups (shuffle), a shorter producer loop (compact) and the combined variant (all) spilled registers. The merged consumer branch (unit) and explicit L1 prefetch at two depths (pre2/pre4) were slower. `python3 flags.py && REPS=8 ./sweep smf smfg regbar scale skipwarp roll8 roll16 roll32 sgc` gave 194.61, 181.46, failed PTX parsing of the thread identifier, 195.09, 191.28, 288.29, 238.60, 226.44, 181.97 ms. smf and smfg cache mask flags in shared memory, sgc also combines the producer and consumer changes. scale skips unit rescaling, skipwarp removes a warp fence, roll variants limit the compiler unroll factor. The faster smfg and sgc versions each spilled 8 bytes of stores and 28 bytes of loads. All compiled versions agreed byte for byte with the synthetic reference. Reject all of these builds.

### Experiment 41 - pipeline independent D512 dot products

At 13:14 UTC the same V100 and model, original clocks and limits, warp1 baseline and experiment 40 standalone harness are still in use. With 64 dependent dot products per warp and key block, an independent second set of accumulators could reduce stalls and reuse each 32-query shared load twice. Try handling two consecutive visible blocks in the QK producer, preserve softmax update order and test both 1 and 2 blocks per synchronization. Keep the original full CTA memory fence before combining warps. Require the original result bytes, no spills and a reproducible saving.

`cd "$d/fa" && python3 pair.py && REPS=10 ./sweep pair pairg pair32 twin twing twin32 twin16 twin1` gave 228.25 ms for single-block delivery, a stalled pairg (stopped locally, inconsistent barrier scope at the loop exit), 265.79 ms for 32-step unrolling, 180.63 ms for paired delivery, 182.75 ms for paired delivery with small barriers, 214.46 and 219.55 ms for shorter unrolls and 179.18 ms for the same-slice merged branch. Corrected pairfix used one exit barrier per group. `REPS=12 ./check pairfix twin1 orig` yielded 233.07, 179.28, 189.30 ms. All completed versions matched. pairg's corrected version, pair32, twing and twin16 spilled registers. Only twin and twin1 are candidates. Keep the original nonpacked implementation. Revisit code size and integration after testing the shorter final attention.

### Experiment 42 - single output on the last attention layer

At 13:16 UTC warp1-nsys measured about 14.9 ms for each D512 call at 1808 queries and 10240 keys. The last layer still runs all 1808 queries, then discards all except the last. For a single output at the last row, a single packed paged slice, retained K/V writes and no layer observers, try a view of the last 128 queries and the same mask columns. Keep 128 rows to preserve the existing CUDA prefill reduction and Q4 matmul path. Exclude unaligned query counts and check that graph reuse verifies the output position. Compare to warp1 at 5290.43 and 5273.63 tok/s and verify all output logits.

### Experiment 43 - paged sliding window prefill

The 125 D256 calls in warp1-nsys account for 152.02 ms with 228 registers per thread, 256 threads per CTA and 89600 bytes of shared memory. They decode paged E4M3 repeatedly. The existing contiguous-input dispatch has another path that can convert K/V once into head-major FP16, then use the same MMA and accumulation order. On the original SM70 settings, time both the conversion and attention, and check output bits for widths 2048 and 3072 with the original 1024-token window, the 6144 ring crossing and a partial query tile. Test adapting the existing path before writing a different kernel.

At 13:19 UTC `"$d/build-candidate" tail1 && LLAMA_PAGED_KV_PACKED_MASK=1 "$d/run" tail1` yielded 5029.00, 5293.41, 5265.74, 5299.66, 5348.97, 5335.83 (median 5299.66). The kernel count comparison using `python3 "$d/seq.py" warp1-nsys tail1-nsys` confirmed only the last D512 tile changed (904 to 64 CTAs) and the output projection plus rank-16 adapter reduced M from 1808 to 128. `"$d/diff" installed-logits tail1` found a maximum difference of 0.009037495 for request 3 and 0.011048317 for request 5. Reject. Try restoring M with left padding after attention and keep the views in the graph for zero-output batches to reduce reallocations. Test the small view only with the same confirmed late recurrent adapter.

For experiment 43 use `cd "$d/swa" && ./compile orig && ./compile prepack prepack.inc && RECORD=record REPS=30 ./check orig && REPS=50 ./check prepack orig prepack`. The two original totals were 147.21, 147.40 ms and the two packed totals were 132.48, 132.47 ms, including the conversion. All synthetic outputs matched. Verify this dispatch in the server separately from the tail changes.

Experiment 42 follow-up. Tail2 yielded 5051.07, 5295.75, 5272.44, 5303.60, 5347.94, 5350.69 (median 5303.60), with all six vectors matching. The full projection shape fixed the correctness issue. However, 29 same-size graph reallocations across six requests and cold trace gaps of 26.52, 27.69, 29.89 and 30.41 ms overshadowed the 15 ms kernel saving. Set aside both graph views and the new reuse check. Scope a future test to the existing full-size graph.

At 13:22 UTC inspect Q4 shapes with the local gguf.GGUFReader and count the matrix products with `python3 "$d/work.py" installed-logits warp1 warp1-b cache3-c`. The 30 layers consist of 25 x 256-wide and 5 x 512-wide attention, respectively with 8 and 2 KV heads, 16 query heads. The global layer ties K and V. There are 29 full FFNs of dimension 2816 x (2112 + 8 x 704), plus one output row. With multiply-add counted twice and no avoidable work, the expert, shared FFN, SWA projections, global projections, SWA attention, global attention and routers account for about 27.596, 10.348, 17.302, 3.979, 3.980, 6.555 and 0.209 TFLOP. This is 69.97 TFLOP for the selected major products. Counting the observed expert padding, the main dense row padding and the actual final attention query count raises this estimate to about 75 TFLOP. This estimate omits the adapters, output head, normalization, partial attention tiles, data movement, synchronization, and other operations. The medians of SM clocks for samples at >=90% utilization were 1042, 1035, 1027 and 1027 MHz. Assuming 80 SM x 8 Tensor Cores x 128 FP16 multiply-add FLOPs per clock yields around 84-85 TFLOP/s at these clocks. The padded products alone would require about 89% of this ideal figure for a 1-second request. This is a throughput budget, not an impossibility proof or an end-to-end benchmark.

### Experiment 44 - tied token embeddings on GPU

The original CPU_Mapped 396 MiB region matches the tied 2816x262144 Q4_0 embeddings. The model loader can reuse the same tensor when assigned to the same buffer type. Test `-ot '^token_embd[.]weight$=CUDA0'` with the original 262144 context and the swa1 candidate. Expect the four late H2D embedding copies (about 89.5 MiB) and CPU GET_ROWS to go away. CUDA restores packed weights on GET_ROWS, so check short prompts on a fresh server as well as 10K. If dispatch changes or raw logits differ, reject that setting. Keep existing tensor overrides intact.

Experiment 43 server follow-up at 13:22 UTC. `"$d/build-candidate" swa1` uses the original D512 packing option and screens a bounded 1024+ query, <=4096 KV row D256 path. With LLAMA_PAGED_KV_PACKED_MASK=1, `"$d/run" swa1` measured 5048.72, 5313.55, 5315.74, 5364.67, 5363.75, 5371.03 (median 5363.75) and swa1-b 5098.69, 5314.33, 5337.97, 5337.94, 5375.84, 5354.77 (median 5337.97), each matching the entire reference file. Both CTests passed. `"$d/profile" swa1-nsys` yielded 5004.16 tok/s, D256 130.702 ms and conversion 5.422 ms (136.124 ms vs 152.018 ms in warp1-nsys), leaving D512 unchanged. Keep with targeted D256 tests.

### Experiment 45 - shared FFN and dense Q4 throughput

The same single-pass model uses approximately 133 ms across 145 shared GEGLU GEMMs in warp1-nsys, in addition to the shared down projection. The shared FFN uses a 128x128 CTA with 8 warps of 64x32 (155 registers per thread). Repeat the balanced 64x64 warp approach on this pairing while preserving the 32-column gate/up layout. Try paired half2 writes and alternate register scheduling. Use the original SM70 flags without fast math and compare to the unchanged source library on deterministic synthetic weights for all relevant (M,N,K) tuples. Check every output bit and static spills. Check actual launcher behavior after screening.

Experiment 44 at 13:24 UTC. `LLAMA_PAGED_KV_PACKED_MASK=1 "$d/run" gpuemb1 -ot '^token_embd[.]weight$=CUDA0' -lv 4` gave 5172.03, 5371.49, 5350.76, 5408.96, 5434.76, 5410.85 (median 5408.96) with all six long-prompt logit vectors identical. The CPU_Mapped 396 MiB allocation vanished and GPU model size stayed at 13646.11 MiB. gpuemb1-nsys at 5161.33 tok/s measured 10.42 MB H2D over 3.01 ms, down from about 100 MB. The four largest inter-batch gaps totaled 35.11 ms. On fresh processes using `LENS='32 127 128 512 1024 2048'`, refshort1 (installed) yielded 304.31, 959.46, 1233.15, 3509.59, 4793.60, 5329.49 and swa1-short 328.86, 957.24, 1243.55, 3556.02, 4864.61, 5604.11, both with logits SHA-256 `f69fce74a46207b4d22007142aac06a3808b54c54d93b278fca4e29f7717c965`. gpuemb1-short yielded 344.70, 979.65, 1258.22, 3509.64, 4866.41, 5642.06 with all vectors different (max abs 0.1436553), despite all tokens matching. Reject the placement override alone. Short prompts have no empty output batch restoring the output weight before its first use. Try a packed Q4 GET_ROWS operation for contiguous token IDs that leaves the original weight layout intact and uses FP32 dequantization like the CPU. Keep the standard access for raw weights and other layouts.

Experiment 45 replay at 13:24 UTC. `cd "$d/dense" && python3 shape.py`, compile each named variant with ./compile, then `REPS=70 ./check base pair square square2 wide wide2 base`. Times weighted for 116 x 2048 and 29 x 1808 queries were 130.67, 127.36, 127.72, 125.87, 129.03, 127.39, 129.63 ms. Matched both output buffers for all configurations. 64x64 warps with half2 stores (square2) used 254 registers, one fewer than the register ceiling. 32x64 (wide) and 64x32 (base) used 155. Shorter M64 square CTA (sq64) spilled 68 bytes of stores and loads and was not run. Hold the paired writes for a second round of screening.

Experiment 44 follow-up, 13:27 UTC. The gpuemb2 patch adds direct FP32 GET_ROWS for unpaired packed matrices and leaves other operations on the raw fallback. `LLAMA_PAGED_KV_PACKED_MASK=1 LENS='32 127 128 512 1024 2048' REF=refshort1 "$d/run" gpuemb2-short -ot '^token_embd[.]weight$=CUDA0'` matched the installed output at 345.27, 984.02, 1265.66, 3629.10, 4903.89, 5597.80 tok/s. The original 10K workload with that -ot gave 5125.95, 5381.63, 5377.43, 5396.14, 5426.02, 5410.20 (median 5396.14), then 5095.74, 5382.58, 5364.01, 5407.75, 5423.15, 5435.31 (median 5407.75). Both matched all logit bytes. `"$d/build-candidate" extras bench-volta-q4 test-volta-fp16 test-paged-flash-attn` and CTest with both PAGED_*_PACK flags enabled passed the three tests including packed masked SWA and D512 vs F16 masks and a Q4 lookup that checks repeated, first and last row IDs, FP32 results and unchanged device weight bytes.

### Experiment 46 - scope and combine server defaults

At 13:28 UTC the combined baseline is gpuemb2 above. Set the compatible standalone server defaults for paged masks, the tied GPU embedding and existing D256/D512 packing. Require V100 and the existing Gemma 4 MoE Q4 geometry checks, respect user tensor overrides, require the tied Q4 matrix without a separate output and skip split GGUFs for automatic placement. Preserve the zero-output computation change only when the paged optimization is active. Check native short prompts, full-context 10K, repeated generation, non-recurrent weights, four passes and user opt-outs before deployment.

Experiment 46 first check, 13:32 UTC. `"$d/build-candidate" defaults1 llama-server bench-volta-q4 test-paged-flash-attn test-volta-q4-exact test-volta-fp16 test-volta-q4-raw-logits && "$d/run" defaults1 -lv 4` yielded 5148.59, 5387.27, 5373.51, 5401.00, 5443.98, 5427.04, warm median 5401.00. The server log shows 13646.11 MiB on CUDA0, no CPU mapped embedding and zero graph reallocations. `LENS='32 127 128 512 1024 2048' REF=refshort1 "$d/run" defaults1-short` yielded 334.23, 970.73, 1250.62, 3534.54, 4901.28, 5586.17. All output vectors matched. See defaults1.full.patch and defaults1.regress. The first part of `"$d/multitest" defaults1` used deterministic pseudo-random token IDs, 20 lengths from 1 to 10000, 8 generated tokens per request and no prompt cache. All 160 full FP32 logit vectors matched the installation byte for byte (SHA256 285265c86fbf25e6e84f907b1688b721482afb16b80ae80e4c34db17f2ab2a98).

### Experiment 47 - narrow the optimized path and measure residual cost

At 13:33 UTC the reference is defaults1. Check mask geometry and cache ownership once at construction, keep original graph ordering for unpacked masks, use typed host staging and read the warp geometry from the actual CUTLASS policy. Preserve the numerical path. Repeat 10K, verify overrides, collect a fresh Nsight Systems trace and compare remaining kernel time with experiment 39. The largest residual targets are routed Q4 and dense Q4, followed by attention, KV stores and intermediate activation traffic.

### Experiment 48 - permute expert columns before the matrix multiplication

At 13:35 UTC use experiment 39's 64x64 warp and experiment 38's standalone replay with the same route file, compiler and elapsed-time harness. For the down projection exchange output column bits 1 and 2 in the packed weight iterator so each thread owns a naturally aligned float4. For the gate projection exchange bits 0 and 1 so each pair can be written as half2 in the chained layout. These permutations affect independent columns and leave the contraction order and storage format intact. Check against all 2320000 reference rows and inspect registers and spills.

Experiment 46 regressions completed 13:35 UTC. The same multitest compared the installed and defaults1 servers. Four-pass Lumen at lengths 128, 2048, 4097, 10000 produced 12/12 equal vectors. Gemma 4 26B Q4_0 with no decision adapter at lengths 32, 128, 2048, 4097, 10000 produced 15/15. Lumen F16 KV with backend greedy disabled for the interposer produced 15/15 at those lengths. The CPU tensor override and disabled mask and GET_ROWS flags produced 6/6 over lengths 128, 2048 and 10000. In total 208 full logit vectors matched, with 262144 FP32 values per vector. Per-request raw timings, hashes and compared output tokens are in defaults1.regress and the corresponding results.jsonl files.

Experiment 47 at 13:36 UTC. `"$d/build-candidate" narrow1 llama-server bench-volta-q4 test-paged-flash-attn test-volta-q4-exact test-volta-fp16 test-volta-q4-raw-logits && "$d/run" narrow1 && "$d/profile" narrow1-nsys` measured 5050.26, 5296.11, 5319.74, 5358.66, 5397.58, 5389.73, median 5358.66 with every logit bit equal. Busy SM clock means were 1022.35 MHz here and 1029.35 MHz for defaults1. The cold trace in narrow1-nsys/trace.nsys-rep has a 1963.85 ms CUDA span, 1898.53 ms total kernels, 613.45 ms for routed projections, 584.48 ms for dense and gated GEMMs, 200.39 ms D512, 135.72 ms D256, 55.68 ms cache writes and 10.42 MB H2D. The four chunk gaps were 9.25, 9.02, 8.80, 11.36 ms. `CUDA_VISIBLE_DEVICES="$gpu" GGML_CUDA_VOLTA_PAGED_FP8_PACK=1 GGML_CUDA_VOLTA_PAGED_F16_PACK=1 ctest --test-dir "$d/build" -R 'volta-q4-exact|paged-flash-attn|volta-q4-packed|volta-fp16' --output-on-failure` passed all six. Retain restricted defaults. Profile the third fresh 10K request in the same process to isolate first-use costs with UM event tracing still disabled.

Experiment 48 replay at 13:38 UTC. `cd "$d/lab"; python3 permute.py; for x in p0 pg pd pp; do ./compile "$x"; done; REPS=6 ./check p0 pd pg pp p0; python3 med.py p0 pg pd pp`. CUDA event medians, in ms for tall gate, short gate, tall down, short down and total respectively were p0 277.69/148.83/142.49/74.84/643.88, gate-only 270.06/149.60/143.63/75.50/638.82, down-only 277.59/148.39/138.21/73.99/638.13, both 269.80/149.48/139.78/74.83/633.94. All reference bits matched and no spills. Implement both, with gate remap only for chained outputs and the same down permutation for the two expert weight layouts.

Experiment 47 tracing follow-up. `"$d/profile-warm" narrow1-steady` ended with nsys-launcher SIGSEGV during the second request even with UM event tracing disabled. The first request ran at 5015.60. The same requests completed outside the profiler. Try `"$d/profile-range" narrow1-range` using cuProfilerStart and cuProfilerStop around the third request.

Experiment 48 backend result at 13:40 UTC. `"$d/build-candidate" perm1 llama-server bench-volta-q4 test-paged-flash-attn test-volta-q4-exact test-volta-fp16 test-volta-q4-raw-logits && "$d/run" perm1` gave 5086.89, 5356.09, 5368.67, 5397.10, 5446.54, 5440.63, median 5397.10, bit-exact. Retain for further testing.

Experiment 47 profile recovery. narrow1-range recorded 5129.31 and 4047.72 (includes profiler initialization), then nsys-launcher again received SIGSEGV. A temporary CUPTI activity subscriber in cupti.cpp captures only concurrent kernels and copies, flushes at llama_get_logits_ith and has no dependency on nsys-launcher. `"$d/cupti" perm1-cupti` succeeded at 4988.99, 5332.88 and 5298.50 with zero lost events reported. Kernel sums are 1874.20, 1802.11 and 1806.00 ms. See perm1-cupti/events.tsv and summary. The third request includes 572.78 ms expert GEMMs, 574.17 ms dense and gated GEMMs, 196.96 ms D512, 133.16 ms D256, 35.20 ms cache stores, 32.29 ms in 752 activation conversions, and four CPU gaps between cache writes and copies of 7.55, 7.80, 8.84 and 9.21 ms in sorted order. The trace contains 6630 operations including transfers.

### Experiment 49 - share activation conversion for Q, K and V

The current perm1 server uses three conversions of the same FP32 input on sliding-window layers. Reuse the existing adjacency optimization and CUDA QKV fusion guards for 1024+ rows of the packed paged path. Keep all three existing matrix multiplication shapes, padded reads, output checks and rank-16 decision additions. The predicted upper bound from the perm1-cupti trace is about 10 ms. Check the conversion count, bytes, logits and peak memory, including the shorter last chunk.

### Experiment 50 - split short expert tiles

The perm1-cupti short gate and down kernels need 156 and 158 registers per thread, with 24576 bytes per CTA even for 32 live rows. The 145 routing matrices have 6404 64-row and 11219 32-row tiles. Hypothesis: splitting those sizes into separate launches lets the compiler specialize the short case and trims excess grid slots. Use perm1, the same synthetic output oracle and routing matrices as in experiment 48. Measure all four groups including any extra launches and check for mismatches, compiler spills and speed.

Experiment 49 at 13:42 UTC. `"$d/build-candidate" qkv1 llama-server bench-volta-q4 test-paged-flash-attn test-volta-q4-exact test-volta-fp16 test-volta-q4-raw-logits && "$d/run" qkv1 && "$d/cupti" qkv1-cupti` gave 5185.36, 5433.58, 5417.31, 5443.22, 5477.96, 5472.57, median 5443.22 with all logit bytes equal. Profile requests were 5092.58, 5341.89, 5339.90. Conversion launches per third request fell from 752 to 502 and time from 32.29 to 22.47 ms, removing 250 conversions of 2816 floats per row for 25 layers on 10000 tokens, 8.448 GB of nominal read plus write traffic. Both unprofiled runs peaked at 15820 MiB in nvidia-smi and reported zero graph reallocations. Keep.

Experiment 50 at 13:43 UTC. `cd "$d/lab"; python3 split.py; for x in split split1 split2 split8; do ./compile "$x" "$x.inc"; done; REPS=5 ./check pp split split1 split2 split8 pp; python3 med.py pp split split1 split2 split8`. The 32-row kernels use 95/106 registers, no spills. The short gate/down medians in ms were 149.20/74.68 combined; split group sizes 4, 1, 2 and 8 gave 151.22/75.92, 152.04/76.50, 152.68/76.62, 153.18/76.81. Total times 632.65 (combined, all 16 samples), 632.12, 636.32, 637.81, 639.07 ms. Each replay passed. Reject because the affected kernels got slower and the overall difference is within clock variation.

### Experiment 51 - grouped dot product delivery in packed D512 attention

At 13:43 UTC use qkv1 and the D512 harness from experiment 41. Compare two and three consecutive visible tiles per producer barrier, retaining the original per-tile softmax recurrence and descending query traversal. The shared-memory budget includes 33280 bytes for Q and up to 15360 bytes for probabilities and scales before the output metadata starts at byte 51200. Keep one-tile delivery for unpacked KV. Check odd counts, sparse masks, position padding, spills and the full 10K server.

Experiment 51 screening at 13:48 UTC. `cd "$d/fa"; python3 groupk.py; REPS=12 ./sweep two three twoa twob` gave one stalled kernel (two, terminated in isolation), 178.14, 182.45 and 183.53 ms. All four spilled to local memory, 8 bytes of stores and 44-52 bytes of loads. Reject. `python3 deliver.py; REPS=9 ./quick deliver sync apart offx` gave 180.22, 180.57, 180.78 and 180.77 ms, same spill problem. `python3 mix.py; ./batch-compile ct pt bt fp ck pd` isolated the zero-spill variants ct and bt to increments in the consumer loop. `REPS=30 ./check orig ct bt ct` gave 189.34, 177.79, 178.54, 177.80 ms. `python3 clean.py; ./batch-compile clean plain` confirmed inlining the cursor increments avoids 8 bytes of stack. With sparse.inc and the original kernel recording sparse.raw, plain_sparse matched all eight sparse causal masks with lengths 129 through 795 and padded key lengths 256 to 10240. `REPS=130 ./check plain` matched at 177.93 ms. `python3 apply51.py; ./compile minim; REPS=40 ./check minim` preserved the original source order and matched the full fixture at 178.51 ms with 128 registers, zero spill stores and loads. Integrate minim on the server and test again.

### Experiment 52 - in-place batched NeoX rotary embeddings

At 13:49 UTC the latest complete profile qkv1-cupti has 271 D256/D512 RMS with scale kernels totaling 19.43 ms, plus 250 D256 rotary kernels totaling 16.37 ms. The scheduler dump `LAYOUT="$d/qkv1.layout" LD_PRELOAD="$d/layout.so" LUMEN_BIN_DIR="$d/build/bin" LENS='10000 1024' "$d/bench" qkv1-layout` shows adjacent RMS, learned multiply and NeoX rotation for both Q and K with shapes 256x16x2048 and 256x8x2048. The existing in-place SM70 implementation only accepts matrices and uses pos[0]. Test a 2D grid over heads and tokens with the token-specific position. Keep aligned vector loads, FP32 precision, same RMS reduction and the original data dependency checks. Compare the two and three kernel paths across prefill/decode and with different positions and check the compiler report.

Experiment 51 integration, 13:50 UTC. `"$d/build-candidate" d512pair1 llama-server test-paged-flash-attn`, paged CTest with both pack options, then `"$d/run" d512pair1 && "$d/cupti" d512pair1-cupti` passed with 5238.12, 5480.22, 5456.07, 5485.60, 5517.12, 5497.51, warm median 5485.60 and every logit byte equal. The profile requests at 5085.22, 5389.89 and 5382.53 gave 184.20 ms for the 21 D512 operations on the third prompt vs 197.25 in qkv1. Screening of the synchronization instructions continues below.

Experiment 52 integration, 13:51 UTC. `"$d/build-candidate" nrope1 llama-server test-backend-ops bench-volta-q4 test-paged-flash-attn test-volta-q4-exact test-volta-fp16 test-volta-q4-raw-logits && "$d/run" nrope1 && "$d/cupti" nrope1-cupti` yielded 5227.58, 5509.57, 5528.18, 5535.75, 5556.91, 5553.11, median 5535.75 with all logit bytes identical. Profile requests at 5172.70, 5437.98 and 5411.23 gave 15.08 ms in 250 batched 256-dimension RMS+RoPE kernels and 3.14 ms in 21 scaled D512 RMS calls. D256 Q and K avoided the separate rotation. Continue verification before deployment.

### Experiment 53 - verify named barriers on Volta

At 14:10 UTC the baseline is nrope1. `cd "$d/fa"; ./compile san_minim san.inc; ./san_orig 1 record; compute-sanitizer --tool memcheck ./san_minim 1; ./validate-sync minim orig`. The fixture uses eight sparse causal masks, 5-127 query rows and 256-512 keys. Memory checking reported zero errors. The synchronization checker found 512 divergent thread reports on minim and 800 on the unmodified implementation, starting at BAR.SYNC 2 with 512 threads in a warp-specialized branch. Test the unaligned PTX barrier.sync form for warps taking distinct instruction paths, keeping the original named barriers, participant counts and shared memory lifetimes. Compare an alternative two-barrier protocol, check for races and rerun the streaming benchmark. Do not enable a candidate with unresolved errors.

Experiment 53 screening, 14:10 UTC. `cd "$d/fa"; python3 barrier.py; for x in unal duplex signal; do ./compile "san_$x" san.inc; done; ./validate-sync unal duplex signal`. The three direct runs matched, unal and signal both passed synccheck. duplex did not finish its instrumented pass and was rejected. The simpler unal switches the warp-specialized instruction spelling from bar.sync to barrier.sync. `for t in memcheck synccheck racecheck; do compute-sanitizer --tool "$t" --error-exitcode 6 ./san_unal 1; done; ./compile unal; REPS=100 ./check unal` gave zero memory errors, zero synchronization errors and zero race hazards. Timing for the original six-geometry D512 fixture was 178.42 ms, byte-exact. Implement that change for all named barriers in this D512 code. Source index DFveloper/aikar-engine at 7c9aac5c predates the active tree, so use the working diff to supplement its call graph.

### Experiment 54 - direct aligned output from dense Q4 GEMMs

At 14:12 UTC use the same hardware, clocks, workload, nrope1 profile and CUTLASS Q4 path with experiment 49 in effect. `python3 "$d/shapes.py" nrope1-cupti` and qkv1.layout reveal 125 x N4096, 250 x N2048, 21 x N8192, 25 x N1024 with K2816. There are also 90 x K4096, 16 x K8192, 105 x K2112 with N2816. The 2048-row Q and K/V GEMMs average 0.795 and 0.445 ms respectively. Hypothesis: the aligned float4 direct stores proven for the expert down matrix in experiment 48 can replace the shared-memory CUTLASS epilogue. Keep the contraction order and test on all seven dense shapes and both 2048 and 1808 row counts. Time the largest candidates under the same SM70 release flags and use byte comparison against the original library before any server change.

Experiment 53 server result at 14:14 UTC. `"$d/build-candidate" barrier1 llama-server test-backend-ops bench-volta-q4 test-paged-flash-attn test-volta-q4-exact test-volta-fp16 test-volta-q4-raw-logits && "$d/run" barrier1 && BIN_DIR="$d/build/bin" "$d/multitest" barrier1` yielded 5250.02, 5544.07, 5542.82, 5603.67, 5596.02, 5592.00, median 5592.00. All six final vectors and all 208 regression vectors matched. Zero reallocations during the 10K test. Retain the synchronization change.

Experiment 54 screening, 14:14 UTC. `cd "$d/dense"; python3 direct.py; ./batch legacy d1 d2 d8 d64 dhalf c8; REPS=48 ./check legacy d1 d2 d8 d64 dhalf c8 legacy; python3 table.py legacy d1 d2 d8 d64 dhalf c8` gave weighted totals 387.42, 376.30, 378.03, 376.64, 436.23, 416.42, 381.59 ms. The 128x128 direct 64x64 warp with 239 registers/thread (d1) saves about 11 ms in isolation. Smaller 128x64 and 64x128 CTAs were slower on most shapes. All matched. Screen alternative widths, operand cache policy and vectorized weight fetch next.

Experiment 53 correctness addendum. `LLAMA_PAGED_KV_PACKED_MASK=1 "$d/raw" barrier1-2048 base-2048 prefill 2048` compared 1023 complete scored positions with the original source reference. NLL 3.681004589, PPL 39.686242410, KLD 0, max_logit_diff 0, cosine 1, no top1 flips or changed vectors. Both versions log buffer size estimate differences on cleanup. The broader `test-backend-ops test -b CUDA0 -o RMS_NORM_MUL_ROPE` gave 490/492 on barrier1 twice and 490/492 then 491/492 on the original base library. Only the strided Q8_KV SET_ROWS fixtures for [256,8,7,1] and [512,8,7,1] exceeded 1e-7. NMSE on the first candidate run was 1.12e-7/3.41e-7, second 1.55e-7/4.03e-7, first base 1.81e-7/3.11e-7, second base below threshold/3.81e-7. These calls do not enter the new contiguous in-place F32 path. Preserve the threshold and report this pre-existing failure separately from the FP8 launcher checks.

Experiment 54 loads replay at 14:15 UTC. `cd "$d/dense"; python3 loads.py; ./batch l1 ldg both ear d4 dwide drow aligned; REPS=85 ./check legacy d1 l1 ldg both ear d4 dwide drow aligned d8 legacy`. Totals 394.59, 379.05, 380.11, 379.15, 380.81, 394.23, 380.36, 406.41, 392.41, 380.87, 378.98, 392.75 ms. See dense-loads.table for per-shape medians including the earlier 48-sample replay. All outputs matched. Use d1 to avoid group arithmetic and K padding changes. Restrict to large rows and aligned outputs. CTA 128x128x32 with 64x64 warps covers the tested shape family. Check larger groups of direct calls with the original FFN, same server and launch flags.

Experiment 54 first server measurement. `"$d/build-candidate" dense1 llama-server bench-volta-q4 test-volta-fp16 test-volta-q4-exact test-paged-flash-attn test-volta-q4-raw-logits && "$d/run" dense1 && "$d/cupti" dense1-cupti` gave 5293.45, 5579.90, 5549.96, 5597.98, 5617.80, 5594.32, median 5594.32, full logits identical. This is too close to barrier1 at 5592.00 for a latency conclusion. Compare with interleaved repeat measurements to test the replay gain.

### Experiment 55 - avoid graph planner churn on mixed input lengths

At 14:18 UTC the controller in experiment 49 groups Q, K and V only for decode or for packed masks with 1024+ tokens. The mixed workload in barrier1-varied had 19 same-size graph reallocations compared to 9 for defaults1-varied and ref-varied. The first additional reallocation occurs at the first 1024-row prompt. Use consistent ordering for every graph on that same packed-mask-capable cache, including mixed lengths and graph reserve. Limit the CUDA conversion optimization to 1024+ rows. Compare the varied regression sample, all logit bytes and graph reallocations.

Experiment 54 follow-up, 14:20 UTC. `"$d/abba" direct-ab barrier1 dense1 dense1 barrier1` produced the following unprofiled rates in execution order, with identical installed logit bytes on each run:

- direct-ab-1-barrier1.rates 5264.76, 5498.86, 5487.13, 5537.06, 5569.02, 5553.42, warm median 5537.06

- direct-ab-2-dense1.rates 5237.19, 5565.12, 5530.76, 5541.78, 5593.70, 5572.96, warm median 5565.12

- direct-ab-3-dense1.rates 5192.31, 5511.37, 5479.60, 5552.35, 5547.68, 5563.98, warm median 5547.68

- direct-ab-4-barrier1.rates 5166.23, 5466.32, 5442.42, 5497.90, 5534.32, 5543.67, warm median 5497.90

The dense1 profile ran at 5136.80, 5476.65, 5459.08. On its third prompt the 632 matching Q4 launches took 377.09 ms vs 389.09 ms on the last nrope1 profile. Keep the direct stores. The two A and B medians vary with clock and temperature, so use a separate final A/B run against the installation.

### Experiment 56 - direct SM70 sliding-window K/V tile reads

At 14:20 UTC start from dense1. D256 costs about 132 ms of GPU time plus 5.5 ms to gather and unpack 125 sliding-window caches. The current fused attention CTA loads each K and V tile to shared memory and synchronizes several times while processing 32 keys. Use the same per-head fragment layout as D512 at packing time to eliminate those barriers, keeping the two-way key partition, 32 keys per tile and exact softmax, rescaling and reduction order. Compare with the D256 standalone reference from experiment 43, including rotations and partial rows, then run server and correctness tests if faster.

Experiment 55 result, 14:23 UTC. Built with `"$d/build-candidate" order1`, ran `"$d/varied-only" order1` then `LUMEN_BIN_DIR="$d/order1-lib" "$d/run" order1`. All 160 varied vectors and six benchmark vectors matched. Rates were 5185.55, 5465.29, 5472.09, 5534.97, 5563.40, 5567.58 tok/s (warm median 5534.97). Graph reallocations reached 28 in order1-varied and 0 on the fixed benchmark. Reject the short-input reorder. Restored dense1 exactly.

### Experiment 57 - verify the combined dense1 server before installing it

At 22:36 UTC, the current common, ggml, src, tools and tests diff matches dense1.patch byte for byte. The deployed files still match installed.sha256. No server was running and both Voltas were free. The running target remains GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92 at 180 W, the same full GEV model, decision adapter, one loop, context 262144, ubatch 2048, fresh 10000-token requests. Hypothesis: the combined fixes retain the benefit measured in 54 and the divergent-barrier fix in 53 with 208 exact vectors and zero drift on full-position prefill. Rebuild after the rejected graph order, run the full matrix against the saved installation, test named barriers, repeat the raw-logit comparison, measure the launcher, and use the combination only after correctness passes. Continue experiment 56 separately.

Experiment 57 result at 22:40 UTC. `"$d/build-candidate" verified1 llama-server test-backend-ops bench-volta-q4 test-paged-flash-attn test-volta-q4-exact test-volta-fp16 test-volta-q4-raw-logits`, `cmp "$d/verified1.patch" "$d/dense1.patch"`, `cp -a "$d/build/bin" "$d/verified1-lib"`, `"$d/multitest" verified1`, `LLAMA_PAGED_KV_PACKED_MASK=1 LUMEN_BIN_DIR="$d/verified1-lib" "$d/raw" verified1-2048 base-2048 prefill 2048`, `CUDA_VISIBLE_DEVICES="$gpu" GGML_CUDA_VOLTA_PAGED_FP8_PACK=1 GGML_CUDA_VOLTA_PAGED_F16_PACK=1 ctest --test-dir "$d/build" -R 'volta-q4-exact|paged-flash-attn|volta-q4-packed|volta-fp16' --output-on-failure`, `LUMEN_BIN_DIR="$d/verified1-lib" "$d/run" verified1`. Server and runtime libraries matched dense1 byte for byte. All 208 full vectors matched across 20 mixed inputs, 4 passes, Gemma 4, F16 KV and explicit CPU and mask opt outs. All six CTests passed. 1023 scored positions matched with NLL 3.681004589, PPL 39.686242410, KLD=0, max_logit_diff=0, cosine=1, top1_flips=0, changed_vectors=0. Same context cleanup buffer estimate warning as experiment 53. Bench results were 5313.30, 5561.95, 5546.52, 5612.20, 5647.42, 5623.80, median 5612.20, byte-exact.

`"$d/install-verify" verified1 installed` verified the saved SHA256s and exchanged the staged and original directories atomically. The unmodified original remains at build-paged/pre-verified1. The launcher and its four-pass default were left unchanged. `DUMP=1 "$d/launcher" deployed-verified1 -lv 4` (LUMEN_BIN_DIR unset, LUMEN_GPUS=1 LOOP_PASSES=1) gave 5257.82, 5555.40, 5544.36, 5575.00, 5627.84, 5623.45, warm median 5575.00, 11.90% above 4981.97. All 6 prompt_n=10000 cache_n=0, all six vectors SHA256 cbf2d28eddda3cff1b60a2f436694095f9f4ee2e163b6eb74998149ebed6a284 equal installed reference. One pass confirmed in log, 0 graph reallocations. Still below 10000 tok/s.

Experiment 56 result at 22:40 UTC. In `"$d/swa"` ran `python3 streams.py`, `./batch both onlyk onlyv kouter vouter uncached`, `REPS=24 ./check prepack both onlyk onlyv uncached prepack`. Weighted timings in ms were 132.6539, 135.6213, 137.8997, 144.5099, 135.6053, 132.5429. All outputs matched six geometries including rotated masks and partial rows. Register usage 255/255/253/255 for no-spill variants, kouter and vouter spilled 520/388 and 120/92 bytes of stores/loads. Reject direct global reads for D256, keep existing staged prepack.

### Experiment 58 - eliminate fragment resets at the end of the K pipeline

At 22:45 UTC the new baseline is verified1 (5575.00 installed, 5612.20 staged). Same hardware, model, configuration and full workload as 57. `cuobjdump -sass lab/pp` and `cuobjdump -sass dense/d1` followed by `python3 loops.py dense/d1.sass lab/pp.sass` show 11 and 12 CS2R instructions in the two 128x128 tile loops containing 512 HMMA instructions. CUTLASS clears both fragments every iteration before predicated loads because the last next-tile fetch would be out of bounds. Test redirecting that fetch to a valid tile of A, B or both, and a private header copy to evaluate the cost of clearing. Compare routed replay (pp), seven dense geometries (d1), spills, exact outputs and, if promising, server timing. No installed CUTLASS files will be changed.

### Experiment 59 - page residency for full attention KV

At 22:45 UTC start from the same verified1 server. The 150 volta_store_kv events on the third dense1-cupti prompt cost 46.29 ms. Each sixth layer takes 1.0-2.4 ms for 1024 channels vs 0.08-0.10 ms for 2048 channels on the sliding-window layers. Experiments 9-11 adjusted a threshold on allocation size before the run. The global pools each occupy 512 MiB and that threshold prefetched none of them. Test whether touching only the active global KV region before a write or reusing the same physical pages on a fresh prompt can avoid faulting. Preserve positions, context, prefix cache correctness and memory limits. Measure a no-cache diagnostic and inspect page allocation before changing any policy.

Experiment 58 first result at 22:48 UTC. `python3 tailfetch.py`, then `./batch lastA lastB lastAB`, `./modbuild noclear` for lab and dense. The first private header attempt double-defined MmaPipelined, resolved by putting the same relative header path first via -I. `REPS=6 ./check pp lastA lastB lastAB noclear pp` averaged 621.01, 619.72, 619.49, 624.98, 613.41, 623.42 ms on the 145 routed matrices. `REPS=56 ./check d1 lastA lastB lastAB noclear d1` gave 374.4843, 381.2032, 377.7725, 401.2414, 375.2445, 376.4716 ms on the dense shapes. All compared equal. Drop the redirected reads. Investigate retaining the last initialized A and B fragments locally for the routed GEMMs only. K >= 704 guarantees at least one prior prefetch.

Experiment 59 first result at 22:48 UTC. `"$d/cupti" nocache-cupti --no-cache-prefix-gpu` ran at 5196.03, 5573.97, 5608.16 tok/s. KV stores still took 41.57 ms, although host gaps fell. Use the default prefix cache. llama_block_manager takes the highest free id first. `PREFILL_TEST_MB=32 "$d/kvcupti" tailkv32-cupti` and the equivalent with 96 used the temporary prekv.c CUDA interposer to prefetch only the high-address part of the 5 x 512 MiB managed pools. `python3 kvtime.py dense1 nocache tailkv32 tailkv96` shows store times 12.37/25.57/38.57 ms (32) and 12.26/12.34/12.34 ms (96). Throughputs were 5257.45/5535.84/5527.03 and 4598.45/5592.87/5571.11. Reject allocation-time speculation due to the cost of the first request and dependence on the request history. Test prefetching the exact contiguous range of next writes in apply(), before the host prepares the graph. Skip fragmented or small batches. Only use V100 managed buffers and the packed mask profile.

Experiment 59 second result at 22:51 UTC. `"$d/build-candidate" prep1 llama-server`, `"$d/run" prep1`, `"$d/cupti" prep1-cupti`. Exact logits, 5390.70, 5671.70, 5618.25, 5635.62, 5633.96, 5644.10 tok/s, median 5635.62. Traced 5265.51, 5562.84, 5557.74 tok/s, 12.339/12.420/12.423 ms KV stores and 1725.28 ms kernels on prompt 3. The KV time improvement survived the first request. Compare ABBA before accepting.

### Experiment 60 - vector loads for the 32-row routed Q4 weight group

At 22:51 UTC start from the pp replay of the installed verified1 expert path with the same 145 captured route sets, Tesla V100-SXM2-16GB SM70, CUDA 12.4, Release flags in lab/compile. In each K step the four routed weight fetches per thread access rows r, r+8, r+16 and r+24. Packing those rows together can replace four LDG.U16 with one LDG.64 for scales and four LDG.32 with one LDG.128 for codes. Test scales and codes independently and together at constant 576 bytes per group. Preserve K order, nibble order and FP16 dequantization. Check exact output, spills and timing. Require an appreciable gain before modifying other consumers of this private layout.

Experiment 58 second result at 22:53 UTC. `cd "$d/lab" && python3 retained.py && ./batch keepA keepB keepBoth keep0 && REPS=9 ./check pp keepA keepB keepBoth keep0 noclear pp`. Means in order were 621.021, 619.063, 622.289, 614.995, 615.864, 616.365, 624.314 ms (e58b.rates). All 2320000 rows matched. A local fragment wrapper initialized once, retaining values on the unused last fetch, merits an end-to-end trial after 60.

### Experiment 61 - explicitly uncached completion and default prefix reuse

At 22:53 UTC on the same hardware and build as prep1, read the server-side schema after the --no-cache-prefix-gpu trace reduced host idle time. tools/server/server-schema.cpp:525 overrides explicit cache_prompt=false with true after schema evaluation. This has not invalidated earlier fresh-token measurements because each request changed token zero, and every reported cache_n=0 and prompt_n=10000 was checked. However the server takes synchronized intermediate snapshots on these explicitly uncached requests, contrary to the documented cache_prompt field. Hypothesis: honoring the per-request opt out should avoid the extra snapshots, host gaps and page pressure. Keep the enabled default, full prefix cache budget, and synchronization for publishing a prefix. Compare with cache_prompt omitted on identical fresh inputs. Repeat an identical prompt on the same and another slot to verify that default prefix caching and explicit opt out work. Do not count a prefix hit as fresh throughput.
