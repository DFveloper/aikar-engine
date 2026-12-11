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

A base with lineage metadata must match the adapter lineage. A plain base without that metadata produces a warning that lineage cannot be verified, while every adapter tensor shape and setting is still checked. Loading the release's Loop adapter on an ordinary base does not reproduce the release's merged QLoRA weights. The release GGUF already contains both the merged base and embedded Loop and needs no external adapter.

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
