# Gemma 4 Loop inference

The native `looped_gemma4` loader uses Gemma 4 metadata and physical weights, and requires the embedded version 1 recurrent adapter. It runs the prelude once, reuses the same core weights for each pass, and runs the coda once. Later core passes read first-pass KV without writing it. SWA and physical KV sharing use the existing cache source mapping.

The adapter applies the trained workspace seed, stream read/write, normalized entry, anchor/entry/mixer gates, pass entry conditioning, and pass-conditioned q/o/router deltas. One pass still applies the workspace and projection deltas. `--loop-passes 1` does not disable the adapter.

`--loop-passes N` accepts 1 through 4 and explicitly overrides `gemma4.recurrent.default_passes`. With no override, the embedded model uses its GGUF default. Adapter version 2, adaptive KV, independent pass KV, paged KV, training/calibration graphs, incomplete core graphs, incorrect tensor names/shapes/types, and duplicate active recurrent adapters are rejected.

## Build and launch

The validated build is `/home/user/aikar-engine/build/bin/llama-server`. Its existing configuration includes CUDA SM70 and SM61, CPU, and Vulkan. CPU and CUDA layer/expert execution have now been validated. The corrected CUDA runtime is validated in reproducibility mode; see the corrected CUDA validation section for measured errors and scope.

```sh
cd /home/user/aikar-engine
cmake --build build --target llama-server llama-cli test-gemma4-loop -j 6

AIKAR_LOOP_ENGINE=/home/user/aikar-engine/build/bin/llama-server \
CUDA_VISIBLE_DEVICES='' GPU_LAYERS=0 HOST=127.0.0.1 PORT=11435 \
CONTEXT=128 BATCH=8 UBATCH=4 THREADS=8 \
/mnt/openwebui/AIKAR/Lumen-4-Pulsar/start-loop.sh
```

The launcher now leaves pass depth to GGUF metadata. Add `--loop-passes 1` or `--loop-passes 3` after the script name to override it. The launcher's release JSON records the historical launcher hash. The corrected launcher selects a separate runtime bundle and defaults to `GGML_CUDA_HIGH_PRECISION=2`; the original model and training runtime bundle are preserved.

## External adapter on a plain Gemma 4 base

The hidden environment variable `AIKAR_GEMMA4_LOOP_ADAPTER` selects a standalone recurrent adapter GGUF for a plain Gemma 4 26B-A4B model. It is not a QLoRA/LoRA path. An embedded Loop model rejects this variable to prevent duplicate application.

```sh
AIKAR_GEMMA4_LOOP_ADAPTER=/absolute/path/recurrent-adapter.gguf \
CUDA_VISIBLE_DEVICES='' build/bin/llama-server \
    -m /absolute/path/gemma4-26b.gguf --device none -ngl 0 -fit off \
    -c 128 -b 8 -ub 4 -t 8 --loop-passes 3
```

The standalone format follows the version 1 `export_adapter()` serializer: `general.architecture=gemma4`, `adapter.type=recurrent`, the recurrent core/settings/lineage metadata, and tensor names without the `recurrent_adapter.` prefix. F32 and F16 standalone tensors are accepted; embedded tensors must be F32. If the standalone exporter omits `default_passes`, the external adapter defaults to 3. An explicit CLI override still takes precedence.

A base with lineage metadata must match the adapter lineage. A plain base without that metadata produces a warning that lineage cannot be verified, while adapter tensor shapes and settings are still checked. Loading the release's Loop adapter on an ordinary base does not reproduce the release's merged QLoRA weights. The release GGUF already contains both the merged base and embedded Loop and needs no external adapter.

The December 4 training run used the packed base `gemma-4-26b-a4b-no-claude-Q4_0-Q8_0-BF16.gguf`, with 265 Q4_0, one Q8_0, 30 BF16, and 362 F32 tensors. The currently supplied `gemma-4-26b-a4b-heretic-mixed-qat-ud-q4-k-xl.gguf` has no lineage key and contains 265 Q4_0, one Q6_K, and 392 F32 tensors. These weight representation differences remain numerical differences even when the architecture and tensor values are otherwise equivalent.

For this adapter, the equivalent external-adapter launch uses `/mnt/openwebui/AIKAR/gemma4-qlora-loop-20261204/qlora-loop-replay.gguf` as `-m`. Restart any existing server after replacing the binary so the lineage check is active.

## Model and runtime provenance

The checked release is `/mnt/openwebui/AIKAR/Lumen-4-Pulsar/Lumen-4-Pulsar-step003000-Loop3-Q4_0-Q8_0-BF16.gguf`.

- SHA256: `d0f92207930ea19587424d3ed541e6dff626b5211b1d43e2caf7c89e4114da45`.
- Base: 265 Q4_0, 1 Q8_0, 30 BF16, 362 F32 tensors, totaling 658.
- Embedded adapter: 157 F32 tensors, totaling 815 with the base.
- Core `[6,24)`, default 3 passes, 4 workspace streams, entry/mixer rank 128, LoRA rank 16, alpha 32, coda enabled, adaptive KV disabled.

The model hash matches both `release-checkpoint-003000.json` and `.package-checkpoint-003000/package-prepared.json`. All nine runtime manifest file hashes matched both the bundled runtime and `build-research-sm70/bin` in the research tree. The loader validates and loads the 157 embedded tensors once and accounts for their buffers separately from the physical base weights.

## CPU validation

Local artifacts are under `build/loop-validation/`, including `comparisons.json`, `loop-model-audit.json`, runtime manifest checks, server responses, and build/run logs. This directory is a build artifact, not source.

Each full logits comparison covers 7,864,320 F32 values: all prompt positions plus four single-token decode steps for each of three requests. The first request is repeated after another prompt, with KV cleared between requests; the harness requires bitwise identical results on that repeat.

| Comparison | Result |
| --- | --- |
| GGUF default 3 vs pristine research runtime, batch/ubatch 8/4 | Bitwise equal, max absolute error 0 |
| Explicit 3 at 4/2 vs default 3 at 8/4 | Bitwise equal, max absolute error 0 |
| Explicit 3 at 1/1 vs pristine research runtime at 1/1 | Bitwise equal, max absolute error 0 |
| Explicit 1 vs reference with its workspace-selection bug corrected | Bitwise equal, max absolute error 0 |
| SWA window 4 fixture, 8/4, vs pristine reference | Bitwise equal, max absolute error 0 |
| Physical sharing fixture `KVSHARER_MAP=7:6`, 8/4, vs pristine reference | Bitwise equal, max absolute error 0 |
| Plain Gemma 4 without an adapter vs pristine reference, 8/4 | Bitwise equal, max absolute error 0 |
| Plain Gemma 4 plus external recurrent GGUF | CPU completion and request reset passed |

The release metadata has `shared_kv_layers=0`; the physical sharing fixture explicitly exercises an existing same-type KV alias. The shortened SWA fixture crosses window boundaries without a long prompt. A full 1024-token SWA rollover has not been tested.

The pristine native reference only selects the recurrent adapter when `passes > 1`. The Python training reference applies it at one pass too. The one-pass comparison used a temporary reference module with exactly two changes: remove that adapter-selection condition and disable shared-layer output pruning when an adapter is active. The copied source and module are retained in the validation artifacts; the original research tree and runtime were not modified. This comparison is separate from the pristine three-pass comparisons.

The malformed-header test rejects unsupported version, adaptive KV, invalid stream count/core bounds, wrong tensor shape/type, and missing/extra adapter tensors. CLI passes 0 and 5 are rejected, and 4-pass CPU completion passed. `test-arg-parser` and the Llama tokenizer regression test also passed.

### Batch consistency limitation

Full batch invariance is not established. Changing ubatch from 4 to 1 changes prompt logits and some generated tokens, including in the pristine reference. On the same 18 teacher-forced prompt positions, excluding divergent generated continuations, the release model had max absolute error 15.2547359, RMS error 1.3543793, and 15/18 matching greedy choices. Plain Gemma 4 also varied across this boundary (max absolute error 6.8413844, 18/18 matching greedy choices). Changing CPU repacking also changed results; the cause has not been isolated.

The server's cold prefill and BOS-cached prefill can therefore return different text. Repeated requests with the same BOS-cached execution boundary reproduced their results after other prompts and a chat request. Explicit full KV clears in the C++ harness also reproduced their results. These checks do not establish invariance across all prompt-cache/batch boundaries.

### Reproduce comparisons

```sh
model=/mnt/openwebui/AIKAR/Lumen-4-Pulsar/Lumen-4-Pulsar-step003000-Loop3-Q4_0-Q8_0-BF16.gguf
CUDA_VISIBLE_DEVICES='' build/bin/test-gemma4-loop "$model" /tmp/default.f32 0 8 4
CUDA_VISIBLE_DEVICES='' build/bin/test-gemma4-loop "$model" /tmp/pass3.f32 3 4 2
CUDA_VISIBLE_DEVICES='' build/bin/test-gemma4-loop "$model" /tmp/pass1.f32 1 8 4
CUDA_VISIBLE_DEVICES='' build/bin/test-gemma4-loop "$model" /tmp/swa.f32 3 8 4 0 layer 4
KVSHARER_MAP=7:6 CUDA_VISIBLE_DEVICES='' build/bin/test-gemma4-loop "$model" /tmp/shared.f32 3 8 4
PYTHONPATH=gguf-py python3 tests/test-gemma4-loop-validation.py \
    /home/user/aikar-engine/build/bin/test-gemma4-loop "$model"
```

To build the same harness against the pristine reference headers and library:

```sh
ref=/mnt/openwebui/Unsloth/research/looped-gemma4/experiments/aikar-engine
c++ -std=c++17 -O2 tests/test-gemma4-loop.cpp \
    -I "$ref/include" -I "$ref/ggml/include" \
    -L "$ref/build-research-sm70/bin" -Wl,-rpath,"$ref/build-research-sm70/bin" \
    -lllama -lggml -lggml-base -o /tmp/test-gemma4-loop-reference
CUDA_VISIBLE_DEVICES='' /tmp/test-gemma4-loop-reference "$model" /tmp/reference.f32 3 8 4
python3 - <<'PY'
import numpy as np
x = np.fromfile('/tmp/default.f32', dtype=np.float32)
y = np.fromfile('/tmp/reference.f32', dtype=np.float32)
assert x.shape == y.shape
print('values:', x.size, 'max_abs:', np.max(np.abs(x-y)), 'equal:', np.array_equal(x, y))
PY
```

## Initial CUDA validation (superseded)

These measurements describe the initial implementation before the backend corrections below. They are retained as the failure baseline.

On 2026-12-10, after training released the GPUs, both V100 SXM2 16GB devices were selected explicitly by UUID. Tests used context 128, batch/ubatch 8/4, F16 KV, full layer offload, and the launcher's disabled CUDA graph/fusion settings. The P620 was excluded. The existing CPU server was left running; temporary GPU test servers were shut down afterwards.

| Current engine test | Result |
| --- | --- |
| Layer split, passes 1/2/3/4 and GGUF default 3 | Completion, finite logits, exact repeat after full KV clear passed |
| Expert split, passes 1/2/3/4 | Completion, finite logits, exact repeat after full KV clear passed |
| Layer/expert at batch/ubatch 4/2; expert at 1/1 | Execution and request reset passed; cross-boundary logits differ |
| Short SWA rollover and physical sharing `7:6`, both splits | Execution and request reset passed |
| External Loop adapter on plain Gemma 4, expert split | Completion and request reset passed |
| Launcher completion/chat/request transitions, both splits | API execution and same-boundary BOS-cached repeats passed |

The expert audit records 18 microbatches with 1,188 routing nodes: prelude/coda execute once and every core layer executes three times. Expert sets changed from pass 0 to 1 in 215/324 core groups and from pass 1 to 2 in 132/324 groups. There were exactly 1,080 physical KV writes, one write to each of 60 K/V caches per microbatch. Later recurrent passes did not add writes. The observer-enabled run had bitwise identical logits to the ordinary expert run.

GPU execution success does not establish numerical parity. The pristine reference's expert path aborts during graph reservation with `unsupported ADD split states: node=Qcur-6 ... axis=0 ... axis=10`; the current expert path runs. The native layer reference runs, but the current layer result does not match it. Comparisons below use the same 18 teacher-forced prompt positions, excluding divergent generated continuations (4,718,592 logits):

| Comparison | Max absolute error | RMS error | Matching greedy prompt rows |
| --- | --- | --- | --- |
| Current layer vs pristine GPU layer reference | 8.8230953 | 0.9703850 | 16/18 |
| Current expert vs current layer | 13.2267895 | 1.2776411 | 14/18 |
| Current layer vs CPU | 16.2273941 | 1.4661481 | 14/18 |
| Current layer, ubatch 4 vs 2 | 13.9439869 | 1.1764573 | 16/18 |
| Current expert, ubatch 4 vs 1 | 13.9327860 | 1.2528681 | 14/18 |
| Plain Gemma 4 current GPU vs reference GPU | 3.8260348 | 0.5806329 | 18/18 |

The plain Gemma 4 comparison generated identical tokens despite different logits. Pinning the reference engine to current GGML libraries in an isolated diagnostic directory did not remove the Loop numerical difference. Its graph also placed substantially more intermediate storage on the host. These differences were not harmless rounding; the corrected validation below identifies the backend faults. Cold vs BOS-cached prefill still changed server responses in both GPU split modes. At this initial checkpoint, numerical equivalence, batch/cache-boundary invariance, full 1024-token SWA rollover, and large-context behavior remained incomplete acceptance items.

GPU artifacts are `gpu-runs.json`, `gpu-additional-runs.json`, `gpu-final-runs.json`, `gpu-comparisons.json`, `gpu-routing-audit-summary.json`, `gpu-expert-routing.jsonl`, `gpu-server-responses.json`, plus raw logits and logs under `build/loop-validation/`. The native reference failure is retained in `gpu-reference-expert-p3.log`.

### Reproduce GPU runs

`CUDA_VISIBLE_DEVICES` numeric ordering can differ from `nvidia-smi` ordering. Set `CUDA_DEVICE_ORDER=PCI_BUS_ID` or use GPU UUIDs. The actual validation selected `GPU-273978e4-75bc-9522-1b04-2f7314704d05` and `GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92`.

```sh
AIKAR_LOOP_ENGINE=/home/user/aikar-engine/build/bin/llama-server \
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 GGML_VK_VISIBLE_DEVICES='' \
GPU_LAYERS=99 CONTEXT=128 BATCH=8 UBATCH=4 THREADS=8 \
HOST=127.0.0.1 PORT=18435 \
/mnt/openwebui/AIKAR/Lumen-4-Pulsar/start-loop.sh \
    --device CUDA0,CUDA1 --split-mode expert --tensor-split 1,1
```

Replace `expert` with `layer` for layer splitting. To capture full logits and expert/KV-write traces with the test harness:

```sh
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1,2 GGML_VK_VISIBLE_DEVICES='' \
GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_DISABLE_FUSION=1 GGML_CUDA_DISABLE_VOLTA_FUSION=1 \
build/bin/test-gemma4-loop "$model" /tmp/gpu-expert.f32 \
    3 8 4 99 expert 0 0 CUDA0,CUDA1 /tmp/gpu-routing.jsonl
```

The harness device list and audit output are optional trailing arguments. Large context and batch values were not stress-tested; the release launcher's much larger defaults are outside this validation scope. The corrected results and remaining limits are recorded below.

## Corrected CUDA validation

The 2026-12-10 correction fixes per-expert scale lookup after expert sharding, missing AllReduce at terminal graph boundaries, slicing of a full mirrored ADD operand, and the split axis of reshaped scheduler dependency views. F32 communication is preserved by default; lossy BF16 communication is opt-in. The native reference expert path now completes when linked to the corrected backend, without modifying the reference source or original runtime.

`GGML_CUDA_HIGH_PRECISION=2` additionally uses FP64 accumulation for contiguous 2D projections, F32 routed-expert inputs, ordered F16 attention for 256/512-dimensional heads, immediate expert reductions, and mirrored shared FFNs. This mode trades speed for reproducibility. Mode 1 alone did not resolve long-prefill batch drift, so it is not the validated launch default.

All 24 model cases completed on two NV6-connected V100 SXM2 GPUs. Every case required an exact repeated request after a full KV clear. Each comparison includes 30 full-vocabulary rows (7,864,320 logits); the greedy column uses the 18 prompt rows, excluding autoregressive divergence.

| Comparison | Prompt max absolute error | All-row max absolute error | Matching greedy prompt rows |
| --- | --- | --- | --- |
| `layer-p1` vs `expert-p1` | 0 | 0 | 18/18 |
| `layer-p2` vs `expert-p2` | 0 | 0 | 18/18 |
| `layer-p3` vs `expert-p3` | 0 | 0 | 18/18 |
| `layer-p4` vs `expert-p4` | 0 | 0 | 18/18 |
| `layer-p3` vs `reference-layer-p3` | 0.0151715279 | 0.0158395767 | 18/18 |
| `expert-p3` vs `reference-expert-p3` | 0.0119857788 | 0.0135990977 | 18/18 |
| `layer-p3` vs `layer-p3-b1` | 0 | 0 | 18/18 |
| `layer-p3` vs `layer-p3-b2` | 0 | 0 | 18/18 |
| `layer-p3` vs `layer-p3-cached-bos` | 0 | 0 | 18/18 |
| `layer-long-b128` vs `layer-long-b32` | 0.00283908844 | 0.00283908844 | 18/18 |
| `expert-p3` vs `expert-p3-b1` | 0 | 0 | 18/18 |
| `expert-p3` vs `expert-p3-b2` | 0 | 0 | 18/18 |
| `expert-p3` vs `expert-p3-cached-bos` | 0 | 0 | 18/18 |
| `expert-long-b128` vs `expert-long-b32` | 0.00283908844 | 0.00283908844 | 18/18 |
| `layer-shared` vs `expert-shared` | 0 | 0 | 18/18 |
| `layer-long-b128` vs `expert-long-b128` | 0 | 0 | 18/18 |
| `heretic349-layer` vs `heretic349-expert` | 0 | 0 | 18/18 |

The native reference comparison retains its independent graph implementation and uses the corrected current GGML libraries. It is not a comparison to a pristine reference backend. The remaining roughly 0.012-0.016 maximum errors are reported explicitly; reference parity is not bitwise.

Long inputs contain more than 1,100 tokens with context 2,048, crossing the real 1,024-token attention window. Ubatch 128 versus 32 has maximum error 0.00283909 and identical greedy choices in the sampled rows. Layer/expert logits are bitwise equal at each tested ubatch size. The test uses full-size SWA storage: it does not cover physical cache-ring reuse beyond cache capacity, 262,144-token context, every batch size, or other GPU architectures.

The `heretic349-*` cases use `gemma-4-26b-a4b-heretic-mixed-qat-ud-q4-k-xl.gguf` plus the standalone Loop exported from the paused step-349 checkpoint. Layer/expert output is bitwise equal. Training stays paused, with adapter and optimizer checkpoint retained.

The corrected runtime is packaged separately at `/mnt/openwebui/AIKAR/Lumen-4-Pulsar/runtime-loop-corrected-sm70/bin`, with SHA256 hashes in `manifest.json` in its parent directory. `start-loop.sh` defaults to this bundle and precision level 2, while preserving explicit engine and environment overrides. The original `runtime-loop-sm70` remains intact for the paused trainer. The launcher enables P2P/internal peer AllReduce defaults; `install.sh` detects NVLink and applies the same peer defaults to installed launchers. No GPU selection is forced.

```sh
CUDA_VISIBLE_DEVICES=GPU-273978e4-75bc-9522-1b04-2f7314704d05,GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92 \
GGML_VK_VISIBLE_DEVICES='' GPU_LAYERS=99 CONTEXT=2048 BATCH=128 UBATCH=128 \
/mnt/openwebui/AIKAR/Lumen-4-Pulsar/start-loop.sh \
    --device CUDA0,CUDA1 --split-mode expert --tensor-split 1,1
```

Validation commands, per-case settings, raw logits, and comparisons are retained in `build/loop-fix/mode2/`. The original failures remain in `build/loop-validation/`, and the earlier mode-1 long-context drift remains in `build/loop-fix/validated/`.

The packaged server passed cold versus BOS-cached completion, repeated completion, and chat-to-completion transitions in both split modes. Both split modes returned the same completion and chat responses for these smoke requests. This verifies API and cache behavior, not model task accuracy.

Representative long-input harness times for mode 2 were 52.63 seconds at ubatch 128 and 120.63 seconds at ubatch 32 for layer splitting. Mode 1 took approximately 33 and 59 seconds respectively but failed the long-input numerical consistency check. These are complete local harness runs, not throughput benchmarks.

Final component regressions passed against the CPU reference: eight fused per-expert/per-channel scale cases in each of modes 0 and 2, the FP64 matrix multiplication case crossing the 64 MiB weight-chunk boundary, and four F16 attention cases covering 256/512-dimensional heads. Repeated meta-backend lifetimes, reshape dependency views, mirrored RHS slices, and terminal partial reductions passed in both modes with NVLink peer/direct communication enabled. Installer fixture tests passed NVLink detection, PCIe fallback, explicit overrides, opt-out, library links, and arguments/paths containing spaces. Final logs and commands are in `build/loop-fix/final-components.json` and its neighboring logs.

The packaged harness with routing observers matched the ordinary build's complete logits bitwise. Its audit recorded 15 decode API calls, 18 microbatches, 1,188 routing nodes, and 1,080 physical KV writes. Each of the 60 physical K/V caches was written exactly once per microbatch. All 324 core layer/microbatch groups had three route selections; expert sets changed in 228 groups from pass 0 to 1 and in 129 groups from pass 1 to 2. The audit summary is `build/loop-fix/routing-final-summary.json`.


## Loop precision=2 CUDA optimization (2026-12-13)

Two changes reduce work in the validated `GGML_CUDA_HIGH_PRECISION=2` path. Q4_0 weights are decoded into the temporary FP64 GEMM operand with the existing Q4_0 decoder template. The decoder still evaluates its scale/code expression in FP32 before conversion to FP64. The FP64 specialization assigns 16 threads to each Q4_0 block in a 256-thread CTA, with two contiguous output planes per group. This combines the previous FP32 dequantization and FP32-to-FP64 copy and removes the Q4_0-only FP32 scratch allocation, up to 32 MiB for the existing 64 MiB FP64 weight chunk. FP64 accumulation, chunk dimensions, source weights, and activation precision are preserved.

The host MoE fallback counts selected rows per expert, calculates prefix offsets, and scatters them in token/slot order. Its grouping work is O(experts + selected rows), replacing a complete token/slot scan for every expert. The sorted row order, duplicate IDs, skipped slots, expert offset, ID strides, and inverse output map are preserved. Routing and activation conversion still use the existing stream and pool. This path still performs its existing host/device synchronization.

The earlier candidate that shared workspace read weights between recurrent passes passed bitwise checks but had no established throughput gain. That candidate was removed.

### Single V100 full-model throughput

Measurements use the release `Lumen-4-Pulsar-step003000-Loop3-Q4_0-Q8_0-BF16.gguf`, its GGUF default three passes and core [6,24), GPU UUID `GPU-273978e4-75bc-9522-1b04-2f7314704d05`, full single-device offload, `-sm none -ngl 99 -b 2048 -ub 1024 -fa on -r 5`, and precision level 2. Each benchmark has five timed samples. CUDA Graph execution retains precision level 2's existing disabled policy. The pre-change shared libraries were copied before editing and used with the same benchmark executable for the baseline. Model runs were serial. Sampled SM clocks reached 997 MHz under the same 150 W policy and were not locked.

Cells show median / mean +/- sample standard deviation, in tok/s.

| Case | Before | Optimized | Mean change |
| --- | ---: | ---: | ---: |
| PP64 | 36.337 / 36.984 +/- 1.276502 | 61.696 / 62.553 +/- 1.802839 | +69.13% |
| PP512 | 124.174 / 123.718 +/- 2.227129 | 172.762 / 172.273 +/- 2.663065 | +39.25% |
| PP1024 | 154.828 / 154.633 +/- 0.947764 | 202.897 / 202.669 +/- 0.943248 | +31.06% |
| TG32 | 2.650 / 2.650 +/- 0.000192 | 4.806 / 4.806 +/- 0.000420 | +81.35% |

Both versions completed without OOM. Peak device memory sampled every 100 ms was 15848 MiB before and 15836 MiB after the change. These sampled maxima can miss short peaks. The model's logged CUDA weight buffer is 13905.29 MiB. PP2048, PP6000, and TG128 were not measured in this optimization run.

The smaller-batch comparison used `-b 128 -ub 32 -fa on -p 32 -n 8 -r 5` on the same model and GPU. Mean PP32 was 22.797 +/- 0.491 tok/s before and 39.791 +/- 0.956 after. Mean TG8 was 2.637630 +/- 0.000153 before and 4.817149 +/- 0.001545 after. These values are separate from the production-batch table.

### Correctness and reproduction

`test-cuda-q4-f64` checks all 63488 finite FP16 scales and every INT4 code, totaling 2031616 decoded values. Every FP64 output matches the previous FP32 GPU decoder followed by FP64 conversion bitwise and the CPU decoded value numerically. Cases with 1/7/8/9/15/16/17 blocks test grid tails. CUDA Graph capture and repeated replay pass. Compute Sanitizer reports zero errors for this conversion test. The direct FP64 decoder uses 16 registers/thread, zero stack/local allocation, and no shared memory; the previous FP32 decoder uses 22 registers.

The 1/3/4-pass full-model harnesses each match all 7864320 captured FP32 logits bitwise against the pre-change runtime, including the repeated request after KV reset. The total is 23592960 matching values across the three pass counts. All ten CUDA CTest configurations pass, including the existing G16 and NVFP4 regressions. The CPU-reference backend suite passes 24 Q4_0 expert cases with repeated IDs, skipped IDs including all-skipped cases, and strided ID tensors. Those cases run with precision level 2 to exercise the host fallback.

Build with `cmake --build build --target llama-bench test-gemma4-loop test-cuda-q4-f64 -j 8`. Run the conversion check with `CUDA_VISIBLE_DEVICES=<V100 UUID> build/bin/test-cuda-q4-f64`. The model benchmark command is `GGML_CUDA_HIGH_PRECISION=2 CUDA_VISIBLE_DEVICES=<V100 UUID> build/bin/llama-bench -m MODEL -dev CUDA0 -sm none -ngl 99 -b 2048 -ub 1024 -fa on -p 64,512,1024 -n 32 -r 5 -o jsonl`.

Temporary artifacts are `/tmp/loop-prod-{base,optimized}.jsonl`, `/tmp/loop-prod-*-memory.csv`, `/tmp/loop-{base,coalesced}-p{1,3,4}.f32`, `/tmp/loop-convert-test.log`, `/tmp/loop-convert-memcheck.log`, `/tmp/loop-mmid-regression.log`, and `/tmp/loop-final-ctest.log`.

The matched GPU trace uses `-b 128 -ub 32 -fa on -p 32 -n 8 -r 1` for the original and optimized runtimes. It includes warmup and timed execution. GPU time sums are as follows.

| Bucket | Before | Optimized |
| --- | ---: | ---: |
| Q4_0 decoding | 2264.164 ms / 27895 calls | 1070.144 ms / 27895 calls |
| FP32-to-FP64 copying | 1704.802 ms / 64678 calls | 210.000 ms / 36783 calls |
| All GPU kernels | 6019.056 ms | 3335.300 ms |

The optimized trace removes 27895 weight-copy launches. Q4_0 decode plus FP64 copy time falls by 67.7%, and total GPU kernel time by 44.6%. FP64 GEMM/GEMV, remaining Q4_0 decoding, and the host routing synchronization remain the main work. Traces are `/tmp/loop-mode2.sqlite` and `/tmp/loop-coalesced-profile.sqlite`. These GPU time sums are separate from the production-batch throughput table.


## Normal CUDA throughput baseline (2026-12-13)

The production-speed baseline uses `GGML_CUDA_HIGH_PRECISION=0`, the same Loop3 release, one V100, and `-dev CUDA0 -sm none -ngl 99 -b 2048 -ub 1024 -fa on -p 64,512,1024 -n 32 -r 5`. The FP64 optimization above applies to the reproducibility mode. The numbers below measure the existing normal execution path.

| Case | Median tok/s | Mean tok/s | Sample standard deviation |
| --- | ---: | ---: | ---: |
| PP64 | 505.703 | 501.321 | 13.850350 |
| PP512 | 1106.880 | 1101.087 | 13.082232 |
| PP1024 | 1274.330 | 1274.823 | 3.451170 |
| TG32 | 40.767 | 40.709 | 0.128078 |

PP512 and PP1024 exceed 1000 tok/s in normal execution. The earlier 202.669 tok/s PP1024 result belongs to precision=2 and is not the normal throughput baseline.

A separate comparison scores the same 2044 next-token positions from four WikiText contexts of length 1024, token hash 15786215935971385826, using raw FP32 logits without clipping. Precision=2 has NLL 5.354123324 and PPL 211.478496980. Normal execution has NLL 5.308419383 and PPL 202.030642830, with KLD(reference || normal) 0.183524094 and KLD standard error 0.017473921. PPL is lower in the normal run, while the KLD shows a changed output distribution. The bitwise reproducibility checks above apply to precision=2. These measurements do not establish output equivalence between precision modes. Quality logs are `/tmp/loop-precision-{ref,normal}.log`; normal speed samples are `/tmp/loop-normal.jsonl`.
