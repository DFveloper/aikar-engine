# llama.cpp — Native QLoRA Training

The training CLI uses `--output` for a model or QLoRA adapter and `--resume-ckpt` for checkpoints. Native optimizer choices are `qlion`, `qlion2`, `adamw`, `adamw_8bit`, and `bada`; QLoRA also supports `bada` and `adamw_8bit`. BADA keeps only the 6.5 bpw Gen57 state. The old QAT-prefixed flags and optimizer spellings are removed. Use `--grad-accumulator`, `--momentum-type`, `--residual-type`, `--static-graph`, `--adapter-out`, `--adamw-group`, `--lr-scale`, `--lr-scale-tau`, and `--lr-scale-warmup` for the corresponding settings. `--beta1` and `--beta2` apply to the selected native optimizer. Use `--activation-recompute on` instead of the deprecated checkpoint alias, and `--output '' --adapter-out adapter.gguf` for adapter-only saving.

KL training is a separate `llama-kl-distill` binary. Extract a cache with `llama-extract-logits --teacher-cache teacher.dat --student-model student.gguf --temp 1 --top-k 512`, then train with `llama-kl-distill --teacher-cache teacher.dat`. Both commands also require their model, dataset and context settings. Extraction options include `--plan` and `--resume-extraction`; dataset caps are `--max-windows` and `--validation-windows`. KL training reads temperature and top-k from the cache.


Native QLoRA + Reward-Weighted SFT training pipeline for quantized GGUF models.

## Native full-parameter QAT (`llama-finetune-qat`)

CUDA training supports fused backward operations for tanh, erf and Quick GELU, including on SM70/V100 GPUs. No extra CLI flag is required.

For offline teacher extraction and pure top-k plus tail KL training with QLion2, see [logit distillation](../../scripts/logit-distillation/README.md). Use `llama-kl-distill --teacher-cache teacher.dat` for this loss; the cache must match the packed dataset and validation partition.

The QAT trainer updates MXFP4 or Q4_0 model tensors directly. It does not create LoRA adapters or a persistent floating-point master model. Each trainable tensor keeps these authoritative states:

```text
Q = MXFP4 or Q4_0 model weight
M = Q8_0 QLion momentum
R = Q4_0 error-feedback residual
```

One update decodes a 32-value block from each state, applies the QLion update, requantizes Q, stores `target - dequant(Q)` in R, and requantizes M. The update direction is the sign of `beta1 * M + (1 - beta1) * gradient`. The stored momentum is `beta2 * M + (1 - beta2) * gradient`. Set these independently with `--beta1` and `--beta2` (defaults 0.9 and 0.99). Dense parameter gradients are consumed by an in-graph update operation without a persistent full-model gradient accumulator. Routed MoE weights use a fused sparse update from routed activations, upstream gradients, and expert IDs, so `OUT_PROD_ID` does not materialize a full F32 expert gradient. Routed dX reads the native quantized expert weights without a whole-expert F32 transpose.

```bash
./build/bin/llama-finetune-qat \
  --model model-mxfp4.gguf \
  --train-file train.jsonl \
  --quant-type mxfp4 \
  --optimizer qlion \
  --momentum-type q8_0 \
  --residual-type q4_0 \
  --output trained-mxfp4.gguf \
  -c 512 -b 512 -ub 64 \
  -lr 1e-6 -lr-min 1e-7 --lr-scheduler cosine --epochs 1
```

Use `--quant-type q2_0` for a Q2_0 input model, or any comma-separated combination of `mxfp4`, `nvfp4`, `q2_0`, `q4_0`, `q8_0`, `f16`, `bf16`, and `f32` for mixed input models. Each format must be unique. BF16 and NVFP4 weights require AdamW STE or BADA. BADA keeps an FP32 master for reduced-precision weights and reuses the model storage for FP32 weights. CUDA reads accumulated Q8_0 gradients directly and fuses the update with contiguous model writeback for F16, BF16, Q4_0, NVFP4, Q8_0 and MXFP4. Q2_0 uses a separate CUDA writeback because its blocks contain 64 values. With a cosine schedule, `--lr-decay-steps N` makes the learning rate reach `-lr-min` at logical step N instead of stretching decay over the entire run. Periodic checkpoints contain an ordinary inference GGUF plus a sibling `.qat-state.gguf` file with the selected momentum and residual tensors (Q8_0 and Q4_0 by default), optimizer step, scheduler step, epoch, and dataset window. Checkpoints are saved at the first packed-context boundary after `--save-every` optimizer steps so resume does not need an in-progress gradient or activation state. `--save-first-at N` adds one earlier checkpoint for a fresh native QAT run; subsequent checkpoints retain the `--save-every` interval. Resume with `--resume-ckpt checkpoint.gguf`. The final `--output` file contains only inference weights.
Q2_0 native updates use the same QLion path on CPU and CUDA. One warp owns one 64-element Q2_0 block and applies separate LR scales to its two 32-element groups.

Both trainers enable `--preserve-thinking` by default. For chat templates that support preserved reasoning, prior assistant reasoning remains in the training context for every model architecture. Use `--no-preserve-thinking` to disable it.

The finetune progress bar reports `loss` and `acc` for the latest graph evaluation, without cumulative averaging or EMA. Single-sequence Gemma4/Lumen native QLion and QLion2 training uses fixed 512-token projection tiles and 256-token query/FFN/head tiles inside one differentiable window graph, including when `-ub == -b`. This keeps the arithmetic graph and gradient reduction order independent of `-ub`. The requested `-ub` must be at least `min(256, context)` and is logged separately from the fixed tile size; smaller values fail explicitly. Partial final tiles are supported, and the context need not be divisible by the requested ubatch. Shared K/V remains connected, and the optimizer advances once per window or accumulated group of windows. Bit equality applies to changes of ubatch on the same backend with the same thread count and other training settings; it does not imply equality across hardware, backends, or older variable-tile checkpoints. FlashAttention converts differentiable K/V to F16 once before splitting queries, so query tiles share the conversion instead of each reserving a full-window copy; gradients remain F32. Mask tiles are shared across layers to reuse their device copies. Full-window K/V, attention masks and layer boundaries remain allocated; use activation recomputation to retain layer boundaries and replay attention, FFN and head activations. Routed FFN tiles use nested replay boundaries to release their intermediate activations before the next tile. Training disables pipeline buffer copies. GPU layer boundaries are copied to RAM in F32 through differentiable `CONT` nodes; backward uses separate reload views so the scheduler can release the forward GPU copies. With `--grad-accumulator cpu`, dense tile gradients are reduced incrementally on their compute backend in the original F32 order, then the result is copied to RAM before the native update or Q8_0 window accumulation. Only the reduced gradient crosses to RAM. This bounds live gradient storage instead of retaining a full parameter gradient for every tile. Other architectures and parallel training retain the truncated KV backward path. Quantized normalization parameters receive gradients through temporary F32 dequantization. The default native trainer uses F32 KV caches.

The KL distillation trainer also accepts the existing `lumen-mixed-cache-v1` manifest as both `--train-file` and `--teacher-cache`. It interleaves the original packed source windows, keeps their train/validation boundaries, and reads teacher rows from their original files. No tokenization or copied logit cache is needed. With activation recomputation, distillation consumes head logits, softcapping, predictions and KL loss per fixed tile, then replays head tiles for backward instead of retaining context-by-vocabulary tensors. Loss tiles use the full-window denominator, including masks and partial final tiles. Add `--full-context-recompute` to the integration check to cover recomputation.

Joint snapshot validation counts correct top-1 predictions over supervised tokens, excluding prompt and padding positions. This accuracy compares predictions with dataset labels, while distillation KL compares predictions with the teacher distribution.

Drag across a WebUI chart to show the selected interval's upper and lower trendlines and SMA20. Each trend line extends the widest segment of the lower or upper convex hull, touching at least two distinct steps and bounding all selected samples. These use the displayed, downsampled EMA samples; SMA20 averages up to 20 preceding samples within the selection, including the current sample. Comparison charts calculate Train and Val separately. Selection survives polling; click the chart or press Escape to clear it.

Both trainers accept `--chat-template-file template.jinja`. The file overrides the template used by every dataset worker. QLion keeps the input GGUF metadata and original chat template when it saves checkpoints and the final model.

QLion requires `-b == -c`. Outside the single-sequence Gemma4/Lumen full-context path described above, `-b` must be divisible by `-ub`; when `-ub < -b`, gradients are accumulated in Q8_0 and one optimizer update is applied per packed context. This adds 8.5 bits per trainable weight instead of the 32 bits required by an F32 accumulator. F16 and F32 targets use F32 momentum and no error-feedback residual. A Loop model automatically selects its recurrent adapter tensors and freezes the base model.

Without microbatching, raw persistent state is 17.25 bits per weight for MXFP4 and 17.50 bits per weight for Q4_0. Q8_0 gradient accumulation raises these totals to 25.75 and 26.00 bits per weight. These figures exclude model metadata, activations, and backend workspaces. The CPU, CUDA, and Vulkan paths share the same Q8_0 accumulation contract. The V100 CUDA and Vulkan correctness tests cover MXFP4 and Q4_0 state updates, routed MoE dX, and routed MoE optimizer updates. A100 execution has not been measured in this repository environment.

The base model weights remain **frozen** (quantized tensors are skipped by `llama_set_param` because they are not `GGML_TYPE_F32`). Only freshly-allocated F32 LoRA A/B tensors are trained. The saved adapter GGUF is directly compatible with the existing `llama_adapter_lora_init` loader and `llama-export-lora` merge tool.

### QLion targets and replacement adapters

`--freeze-layers N` also applies to native QLion: it excludes `blk.0` through `blk.N-1`. A Loop model automatically selects only its recurrent adapter tensors. A negative/out-of-range count, an unsupported selected quantization type, or an empty selection is an error. Unselected weight types can remain in the base model. Tied token embeddings/output are excluded by automatic targeting. The trainer reports actual optimizer registrations, shapes, and state memory.

```sh
llama-finetune-qat -m base.gguf --train-file train.jsonl --quant-type q4_0,q8_0 \
    --optimizer qlion2 -c 256 -b 256 -ub 256 --freeze-layers 2 \
    --output trained.gguf --adapter-out adapter.gguf
llama-export-qlion -m base.gguf --adapter adapter.gguf -o merged.gguf
```

`--adapter-out` adds an atomic GGUF export containing only tensors whose final bytes differ from the captured original base. The default `--adapter-units full` writes v1 full tensors in their original quantization type. `rows` and `experts` write v2 changed units; expert mode uses rows for tensors without an expert axis. Unchanged units are omitted. Full tensors can be very large for MoE models. Hashing and comparison stream through bounded host buffers. Original and payload SHA-256 hashes, architecture, targets, generator, and tied logical names are recorded. Each adapter is relative to the on-disk model loaded at the start of this run, including when training resumes from a checkpoint.

Use `--output '' --adapter-out adapter.gguf` to save adapter checkpoints without full models. `--save-every N` and `--save-first-at N` save adapters at packed-context boundaries as `adapter.gguf.stepN.gguf`, and the final adapter is saved to `adapter.gguf`. With both intervals set to zero, only the final adapter/state pair is written. Adapter-only mode skips the full model and saves a sibling `.qat-state.gguf` for every periodic and final adapter, including momentum, optional residual, learning-rate state and training position. Keep each adapter and its state file together.

To resume with the existing trainer, merge the adapter into its original base with `llama-export-qlion`, copy the state file to `merged.gguf.qat-state.gguf`, then use `--resume-ckpt merged.gguf` with the original training settings. Passing the adapter itself to `--resume-ckpt` is unsupported. Regular full checkpoints and optimizer resume retain their existing format. See [export and runtime loading](../../tools/export-qlion/README.md) for compatibility and conflict handling.

`--static-graph on` retains compatible CPU/CUDA forward, backward, and optimizer graphs, including microbatching, gradient accumulation, and multiple sequences. Microbatch graphs reuse the existing KV capacity buckets; inputs and masks are refilled for each microstep. A capacity-bucket transition rebuilds the graph. Supervised output selection is unchanged. Shape, output-count, optimizer-phase, or train/eval changes rebuild the graph. MTP, critical weighting, source embeddings, and compact routing use the dynamic path. Loop training can retain graphs with activation recomputation; other recomputation paths remain dynamic. The default is off. Use `--verbosity 5` to see actual reuse. Single-sequence Gemma4/Lumen QLion training keeps a complete window graph with projection/query tiles. Other architectures and parallel training retain the truncated KV backward path.

Routed MoE gradients select the existing automatic dense/fused path from routing capacity, tensor size and backend support. Large CPU gradients and sparse routing use fused accumulation when supported. Unsupported or multiple-contribution graphs fall back to dense accumulation. No CLI mode override is exposed. The compact API remains available internally; its extra routing pass is not selected by default because it can increase step time.

Adapters are applied by the core model loader before backend repacking. Resident, mmap, and lazy loading use the same validated replacements. See [loader validation](../../docs/superpowers/reports/2026-11-03-qlion2-three-scopes.md) and [runtime API](../../tools/export-qlion/README.md).

The local integration suite needs `gguf-py`, NumPy, `/usr/bin/time`, and the existing fixture artifacts. It performs no downloads:

```sh
PYTHONPATH=gguf-py python3 examples/qlora_training/test_qlion_integration.py \
    --bin-dir build/bin --fixtures /path/to/QLion2-test/artifacts --output-dir /tmp/qlion-checks
```

Use a CUDA build and append `--gpu-layers 99 --gpu-index 0` for a single-GPU run. The physical NVML index must identify the GPU used by the trainer. GPU runs record the device identity and sample whole-device VRAM every 10 ms using the installed NVML library; this includes background allocations and can miss shorter peaks. CPU/GPU timing fields are separate, and correctness success does not imply the performance ratio goals passed.

It checks dense/MoE training, merge byte equality, core-loader inference, lazy overlays, repacking, K/V momentum, frozen weights, graph reuse and fallback, and automatic MoE microbatch trajectories. Reports include exact commands, step statistics, effective supervised tokens/s, and peak process RSS. A CPU run does not validate GPU throughput or peak VRAM. The small MoE fixture uses four experts with two selected and a shared dense FFN; its generation recipe is in `QLion2-test/build_gemma4_moe_smoke.py`. Add `--full-context-only` to require byte equality of packed projection weights and all optimizer tensors at ub256/512/768/1024, with identical loss trajectories over 16 updates for both optimizers and fixtures. The default test LR is `1e-6`; `--full-context-learning-rate` overrides it. `test-logit-distillation --full-context` requires bit-exact Q/K/V gradients and checks last-token-to-prefix K/V gradients; `--full-context-cuda` runs this check on CUDA0.

For limited VRAM, use explicit tensor placement with `--no-op-offload` to keep other host operations on CPU. The tested ordinary `-ngl 1` configuration placed the large output layer on GPU. Frozen output weights still need activation gradients. Large contiguous non-Q4 quantized CUDA `OUT_PROD` now limits F32 conversion scratch to 64 MiB when a decoded row fits; Q4_0 keeps its existing tiled path. See the [P620 report](../../docs/superpowers/reports/2026-11-03-qlion2-p620.md) for the working hybrid 26B command, changed adapter, memory measurements, and unmet small-model time goal.

### QLion2

Select `--optimizer qlion2` (case-insensitive) for QLion2. Scaling defaults to `off`. Use `--lr-scale 32` for 32-element adaptive scaling, `--lr-scale element` to scale from each old momentum magnitude, or `--lr-scale element-current` to scale from the magnitude of the beta1 update interpolation. Both element modes avoid group reduction and require fixed tau. QLion2 maps `layer` and `256` to its 32-element mode. QLion2 shares QLion's quantized update and gradient accumulation paths.

QLion2 state formats are selectable: `--momentum-type q8_0|iq4_nl` and `--residual-type q4_0|iq4_nl|q8_0`. IQ4_NL stores 18 bytes per 32 values against 34 bytes for Q8_0, so `--momentum-type iq4_nl` roughly halves momentum memory. Measured on a tiny Q4 byte-LM at LR 0.01, mean validation cross-entropy was 1.9118 for Q8_0 momentum/Q4_0 residual, 1.9027 for IQ4_NL/IQ4_NL, and 1.8930 for IQ4_NL momentum/Q8_0 residual, the best of the three. The numbers above use QLion2; CPU and CUDA implement every combination, and Vulkan falls back to the CPU path for IQ4_NL state.

In 32-element mode, QLion2 computes old-momentum RMS inside the update kernel. CPU updates use local decoded blocks; CUDA assigns one 32-element group to a warp and uses register values plus shuffle reductions. Fixed-tau updates allocate no FP32 group-statistics tensor and launch no separate statistics pass. Optional `--lr-scale-warmup N` retains the layer-RMS threshold estimate using a ten-float result and two persistent floats per tensor, without a per-group FP32 array. Q2_0 updates apply separate LR scales to the two 32-element groups in each 64-element weight block. CUDA supports MXFP4, Q2_0, Q4_0 and Q8_0 weights; Vulkan falls back to CPU for QLion2.

The `cosine-warmup` scheduler increases LR with a cosine ramp for `--warmup-steps`, then holds the base LR constant. It works with both trainers and advances per optimizer update, including gradient accumulation and checkpoint resume.

### Grouped and reconstructed AdamW STE

Use `--optimizer adamw --adamw-group 32 --momentum-type f32` to store one FP32 second moment per group. Add `--adamw-reconstruct` to reconstruct each coordinate's second moment from its squared bias-corrected first moment and a shared variance. Reconstruction defaults to groups of 32 if no group size is supplied. Groups may contain 8, 16, 32, or 64 elements and reset at tensor boundaries. The final group uses its actual element count.

The first moment may use `f32`, `bf16`, or `q8_0` storage. The current update uses the FP32 first moment before rounding for the next step. Grouped AdamW keeps the FP32 STE master and the usual projection back to model weights. The CUDA optimizer kernel updates the master without allocating a reconstructed velocity tensor or casting accumulated Q8 gradients to a separate F32 tensor. CUDA also uses a bounded GEMM tile for large tied-embedding accumulations in grouped modes. Checkpoints retain the group size, reconstruction mode, AdamW betas, and typed state tensors.

For a Lion comparison, use `--optimizer qlion2 --momentum-type bf16 --lr-scale off`. BF16 stores the momentum of quantized weights, and F32 trainable tensors retain F32 momentum.

### Cyclic parabolic search

Pass `--optimizer qlion2 --parabolic` to search along the two-beta QLion direction after each optimizer batch. Use `-lr` for the minimum radius. `--parabolic-cycles` defaults to 5 and `--parabolic-ratio` defaults to 100. The phase uses the consumed compute units divided by `--parabolic-budget`. A zero budget sets seven units per scheduled update. A gradient accumulation pass costs three units. The baseline and each search evaluation cost one unit, so a search consumes up to seven units.

The trainer evaluates the original weights, the two radius probes, and the fitted parabolic minimum when it falls inside the bracket. All evaluations use the same training windows. The direction falls back to the normalized negative gradient when the momentum direction is non-descending. The trainer projects trial weights to the model format and updates momentum once per batch. The accepted trial stores the corresponding quantization residual. Checkpoints retain the consumed search budget and dataset position.

The search uses a full context batch after alignment and supports the hard-label objective with Q4_0, F16, and F32 trainable weights. Use a constant LR without warmup, weight decay, adaptive scaling, or fast state-scale reuse. Trial projection runs on the host, and the forward evaluations use the trainer's configured backend.

### Gradient-adaptive QLion learning rate

Native QLion optionally scales the learning rate using the RMS of the Q8_0 momentum restored at the start of the optimizer step:

```text
G = sqrt(mean(momentum * momentum))
scale = G / (G + tau)
target = weight + residual - learning_rate * scale * (direction + weight_decay * weight)
```

Use `--lr-scale layer|256|32` to select one trainable tensor, 256 contiguous elements, or 32 contiguous elements. `layer` means one parameter tensor, including the entire expert tensor for routed weights. Groups use flat tensor indices, and a final partial 256-element group uses its actual element count. The default is `--lr-scale off`, which allocates no adaptive state.

`--lr-scale-tau F` selects a finite, nonnegative fixed threshold (default: 0.001). Alternatively, `--lr-scale-warmup N` estimates a separate threshold for each tensor as the arithmetic mean of its layer RMS over the first N updates, then freezes it. These warmup updates use the original learning rate. The estimate includes zero-momentum samples; an all-zero estimate is floored at `1e-30`. Collection happens once per optimizer update, after microbatch accumulation. LR schedule warmup (`--warmup-steps`) is independent.

Scaling uses the old restored momentum; the direction uses the beta1 interpolation of the current gradient and old momentum. Consequently, the first fixed-threshold update with initially zero momentum has scale zero while momentum is initialized. Zero RMS always gives scale zero, including when tau is zero. A zero gradient can still produce an update when momentum remains nonzero. Weight decay is scaled together with the original update; residual feedback is added unchanged.

CPU, CUDA, and Vulkan reduce Q8_0 momentum before updating it, without a full F32 momentum copy. Temporary statistics use `4 * (10 + number_of_elements / 32)` bytes per active tensor. The update kernel computes the scale directly from those statistics. The only new persistent data is two F32 values per tensor (warmup mean and sample count); checkpoints save these values and the scaling settings. Resume requires matching settings. Existing checkpoints remain usable with scaling off.

For example, append `--lr-scale layer --lr-scale-tau 0.01` to the native trainer command. A warmup estimate is optional and does not guarantee that the resulting threshold will suppress oscillation. See [the LR=1 comparisons](gradient-adaptive-lr.md) for measurements and their limits.

## Gemma MTP assistant training

`llama-finetune-qlora` and `llama-finetune-qat` can train a Gemma 4 MTP assistant GGUF alongside the target `--model`. The assistant reads the target's shared KV cache and receives one `h_nextn` row per input token, including masked training positions. CUDA can fuse the input embedding scale and concatenation in both training and inference. Use `joint` to train the target and assistant together, or `only` to leave the target frozen and train only the assistant LoRA.

```bash
./build/bin/llama-finetune-qat \
  --model base-Q4_0.gguf --quant-type q4_0 --optimizer qlion \
  --mtp-mode joint --mtp-model base-MTP-BF16.gguf \
  --mtp-lora-out mtp-adapter.gguf --mtp-lora-rank 16 --mtp-ubatch 64 \
  --train-file train.jsonl -c 512 -b 512 -ub 512
```

`--mtp-ubatch` must divide the target `-ub`. The assistant is saved as a separate LoRA GGUF because its weights belong to the MTP GGUF, not the target model. MTP training is unavailable with GRPO.

## KV quantization targets during training

Training defaults to F32 K/V cache for maximum compatibility. Selecting cache types or a TurboQuant/Hadamard policy automatically enables training with those settings, including `q4_0` with normalized Hadamard transforms and `turbo3_0`/`turbo4_0`:

```bash
  --flash-attn on \
  --cache-type-k q4_0 --cache-type-v q4_0 \
  --k-cache-hadamard --v-cache-hadamard

  # or TurboQuant (do not add Hadamard flags)
  --flash-attn on \
  --cache-type-k turbo3_0 --cache-type-v turbo4_0
```

Quantized V training uses the CUDA FlashAttention backward path; K/V are dequantized in-kernel and are not staged through CPU memory. TurboQuant already includes its transform, so the context validation rejects it together with either Hadamard flag.

**Status:** Working. Phase 1 (QLoRA SFT) and Phase 2 (Reward-Weighted SFT) are implemented and functional. Training speed is currently limited by full backprop through quantized weights — see [Known Limitations](#known-limitations).

---

## Build

```bash
cd /mnt/w/llm-trading-arena/unsloth-api/llama.cpp

# First time (CUDA build):
cmake -B build -DGGML_CUDA=ON -DBUILD_SHARED_LIBS=ON -DLLAMA_CURL=OFF
cmake --build build -j$(nproc)

# Incremental rebuild (after code changes):
cmake --build build --target llama-finetune-qlora -j$(nproc)
# If llama-adapter.cpp or llama-context.cpp changed, rebuild all:
cmake --build build -j$(nproc)

# ROCm build:
./ROCm-build.sh

# Optional: compile for a specific AMD GPU architecture:
GPU_TARGETS=gfx1100 ./ROCm-build.sh

# Radeon 680M (gfx1035, unsupported test configuration):
# ROCm's packaged rocBLAS kernels target gfx1030, so use a separate build.
BUILD_DIR=build-rocm-gfx1030 GPU_TARGETS=gfx1030 ./ROCm-build.sh

# Incremental ROCm rebuild:
cmake --build build-rocm --target llama-finetune-qlora -j$(nproc)
```

Run the Radeon 680M compatibility build with:

```bash
HSA_OVERRIDE_GFX_VERSION=10.3.0 \
GGML_CUDA_DISABLE_GRAPHS=1 \
./build-rocm-gfx1030/bin/llama-finetune-qlora ...
```

The Radeon 680M is not in AMD's supported ROCm GPU matrix. This compatibility
mode is intended for local testing and uses the packaged gfx1030 rocBLAS
kernels. Do not combine gfx1030 and gfx1035 objects in one build directory.

The ROCm build supports the same SFT, reward-weighted SFT, GRPO, resume,
checkpointing, LoRA QAT, partial offload, and optimizer modes as the CUDA build.
HIP compiles the shared `ggml-cuda` training kernels, including quantized
`OUT_PROD`, `OUT_PROD_ID`, and device-resident Q8 AdamW state.

---

## Phase 1 — QLoRA SFT (`llama-finetune-qlora`)

Trains LoRA adapters on a quantized GGUF model.

### Recommended command (1.7B model, 16 GB card)

```bash
./build/bin/llama-finetune-qlora \
  --model ~/qwen3-1.7b-q4_k_m.gguf \
  --train-file data/train.jsonl \
  --lora-rank 16 --lora-alpha 16 \
  -c 4096 -b 4096 -ub 512 \
  --lr-scheduler cosine --warmup-steps 10 --warmup-init-ratio 0.1 -lr-min 1e-6 \
  --save-every 10 \
  --output ~/adapter.gguf \
  --epochs 3 --seed 42
```

### Recommended command (15B model, 16 GB card, partial offload)

```bash
./build/bin/llama-finetune-qlora \
  --model ~/nemotron-15b-q4_k_m.gguf \
  --train-file data/train.jsonl \
  --lora-rank 16 --lora-alpha 16 \
  -ngl 13 -c 14336 -b 14336 -ub 1024 \
  --lr-scheduler cosine --warmup-steps 10 --warmup-init-ratio 0.1 -lr-min 1e-6 \
  --save-every 8 \
  --output ~/nemotron-lora.gguf \
  --epochs 3 --seed 42
```

### All flags

| Flag | Default | Description |
|---|---|---|
| `--model` | *(required)* | Path to quantized GGUF model |
| `--train-file` | *(required)* | JSONL training dataset |
| `-dthr` / `--dataset-threads` | physical CPU cores | JSONL parse, template, and tokenization worker threads |
| `--chat-template-file` | model metadata | Jinja template file used by every dataset worker |
| `--lora-rank` | `16` | LoRA rank r |
| `--lora-alpha` | `0` (= rank) | LoRA alpha; effective scale = alpha/rank |
| `--targets` | see below | Comma-separated internal tensor name substrings |
| `--quant-type` | `mxfp4` | Native QAT weight format, including `q2_0` and Q2_0 mixed forms |
| `--output` | `adapter.gguf` | Output adapter GGUF path (supports `~`) |
| `--resume-ckpt` | *(none)* | Resume weights and training position from a `--save-every` checkpoint |
| `--save-every` | `0` | Save checkpoint every N dataset windows (0 = end only) |
| `--lr-decay-steps` | `0` | Step where cosine reaches `-lr-min` (0 = end of full run) |
| `--freeze-layers` | `0` | Skip LoRA on first N transformer layers (blk.0..N-1); backward already pruned automatically |
| `--activation-recompute` | `off` | Select activation recomputation policy (`on` or `off`) |
| `--train-on-prompt` | off | Compute loss on prompt tokens too (default: response-only loss) |
| `--shuffle-dataset` | off | Shuffle dataset windows at the start of each epoch |
| `--critical-token-mode` | `none` | Critical-Token SFT mode: `none`, `spans`, `confidence`, or `hybrid` |
| `--critical-token-weight` | `3.0` | Weight assigned to automatically selected tokens and spans without an explicit weight |
| `--critical-confidence-threshold` | `0.25` | Select supervised targets whose correct-token probability is below this value |
| `--critical-weight-shape` | `constant` | Confidence weight shape: `constant` or `linear` |
| `--critical-warmup-steps` | `0` | Optimizer steps used to linearly warm up the extra critical weight |
| `--critical-max-fraction` | `1.0` | Maximum automatically selected fraction of supervised tokens per microbatch |
| `--critical-stats-every` | `10` | Print Critical-Token SFT diagnostics every N optimizer steps |
| `--val-split` | `0.05` | Fraction of data to hold out for validation (e.g. `0.1` = 10%); val loss logged per epoch |
| `--eval-initial` | off | Evaluate the validation split once before training starts |
| `--eval-every` | `0` | Evaluate the validation split every N optimizer windows (0 = epoch end only) |
| `-epochs` / `--epochs` | `3` | Training epochs |
| `-c` / `--ctx-size` | `512` | Training context window (tokens) |
| `-b` / `--batch-size` | `2048` | Tokens per `llama_decode` call; set equal to `-c` |
| `-ub` / `--ubatch-size` | `512` | GPU micro-batch tokens; controls VRAM vs. step time |
| `-ngl` | `999` | GPU layers to offload |
| `-lr` / `--learning-rate` | `1e-4` | AdamW learning rate |
| `--lr-scheduler` | `constant` | Learning-rate schedule: `constant`, `cosine`, or `cosine-warmup` |
| `--warmup-steps` | `0` | Linear warmup over N logical training steps |
| `--warmup-init-ratio` | `0.1` | Initial warmup LR as a fraction of peak LR; must be in `(0, 1]` |
| `--verbose-loss` | off | Print one structured loss line per SFT dataset window |
| `-lr-min` / `--learning-rate-min` | `-1` | Cosine floor; values below 0 use 0 |
| `--seed` | `42` | Random seed for LoRA init |

For SFT, one scheduler step is one completed dataset window. For GRPO, it is
one completed GRPO iteration. The recommended `-b == -c` configuration performs
one optimizer update per SFT scheduler step. Micro-batches used for gradient
accumulation do not advance the schedule. Checkpoints store the completed
scheduler step, so warmup and cosine decay continue from the same position after
resume. Use the same scheduler, warmup steps, warmup init ratio, base learning
rate, and minimum learning rate flags when resuming.

During warmup, step 0 starts at `peak_lr * warmup_init_ratio`. Each subsequent
logical step linearly interpolates toward peak LR using
`progress = step / warmup_steps`. The ratio is ignored when warmup is disabled.

With `--verbose-loss`, each completed SFT window prints one line:

```text
epoch=1 window=42 window_loss=1.234567 ema16=1.345678 ema64=1.456789 epoch_mean=1.567890 lr=1e-05
```

`window_loss` is the mean of the ubatch losses in that window. EMA16 uses
`0.8825 * ema16 + 0.1175 * window_loss`; EMA64 uses
`0.9692 * ema64 + 0.0308 * window_loss`. The EMAs continue across epochs,
while `epoch_mean` resets at each epoch.

### Resume from a checkpoint

Use the same model, dataset, context size, and validation split as the original run. `--epochs` is the total target epoch count, not the number of additional epochs.

```bash
./build/bin/llama-finetune-qlora \
  --model ~/qwen3-1.7b-q4_k_m.gguf \
  --train-file data/train.jsonl \
  --resume ~/adapter.gguf.epoch1.ckpt10.gguf \
  --output ~/adapter.gguf \
  -c 4096 -b 4096 -ub 512 \
  --save-every 10 --epochs 3
```

Checkpoint GGUFs contain the LoRA weights and training position. Optimizer moments are not stored, so the optimizer starts fresh after resume. Older checkpoints without embedded position metadata are supported when their original `.epochE.ckptW.gguf` filename is preserved. With `--shuffle-dataset`, completed epoch shuffles are replayed deterministically before continuing at the next window after W.

### VRAM vs. step-time tradeoff

Step time and VRAM both scale linearly with `-ub`:

| Model | `-ub` | VRAM | Step time (approx) |
|---|---|---|---|
| 1.7B Q4_K_M | 512 | ~18 GB | ~120 s (OOM on 16 GB) |
| 1.7B Q4_K_M | 128 | ~6 GB | ~30 s |
| 15B Q4_K_M | 1024 | ~11 GB | ~60 s |

Use `-c` equal to your target sequence length. More context = more windows per sample = more steps per epoch. Reducing `-c` reduces total training time proportionally.

### Default LoRA targets

llama.cpp uses **internal GGUF tensor names**, not HuggingFace names:

| llama.cpp internal | HuggingFace equivalent | Status |
|---|---|---|
| `attn_q` | `q_proj` | ✅ default target, trainable |
| `attn_output` | `o_proj` | ✅ default target, trainable |
| `ffn_gate` | `gate_proj` | ✅ default target, trainable |
| `ffn_up` | `up_proj` | ✅ default target, trainable |
| `ffn_down` | `down_proj` | ✅ default target, trainable |
| `attn_k` | `k_proj` | ❌ not in defaults — zero gradient (KV scatter via SET_ROWS) |
| `attn_v` | `v_proj` | ❌ not in defaults — zero gradient (KV scatter via SET_ROWS) |
| `ssm_in` | `in_proj` | ❌ not in defaults — zero gradient (SSM_SCAN no backward) |
| `ssm_out` | `out_proj` | ❌ not in defaults — zero gradient (SSM_SCAN no backward) |

**MoE models:** Expert tensors (`*_exps`) are excluded regardless of `--targets`. The quantized expert weights are frozen (stop-gradient), but LoRA on the dense FFN layers (`ffn_gate`, `ffn_up`, `ffn_down`) works — backward via `MUL_MAT_ID` + `OUT_PROD_ID`.

### Dataset format (JSONL)

**Chat format** (loss on response only; use `--train-on-prompt` for all tokens):
```json
{"messages": [{"role": "user", "content": "Hello"}, {"role": "assistant", "content": "Hi!"}]}
```

**Prompt/response** (loss on response only):
```json
{"prompt": "What is the capital of France?", "response": "Paris."}
```

**Plain text** (loss on all tokens):
```json
{"text": "The quick brown fox."}
```

**With reward** (Phase 2 — scales gradient by reward):
```json
{"prompt": "...", "response": "...", "reward": 0.85}
```

Rewards are averaged over supervised tokens in each window, clipped to `[-1, 1]`, then min-max scaled to `[0, 1]`. Reward 0 = window ignored; reward 1 = full gradient. Windows without supervised tokens are dropped. If a small validation split leaves only zero-weight training windows, their weights fall back to 1 so training does not become a no-op.

### Critical-Token SFT

Critical-Token SFT increases the contribution of selected response tokens while keeping the overall loss normalized:

```text
loss = sum(active * effective_weight * token_nll) / sum(active * effective_weight)
```

Normalizing by the sum of active weights prevents a batch with more critical tokens from scaling the entire gradient. Prompt, padding, and ignored labels have zero effective weight. The `none` mode uses the original loss graph and does not parse or allocate critical-token metadata.

Explicit annotations use half-open UTF-8 byte offsets into the raw `response` value. A token is selected when its reconstructed response-side byte range has any nonempty overlap with a span. Template-only special tokens cannot overlap a raw response span. Overlapping spans use their maximum weight.

```json
{"prompt":"대한민국의 수도는 어디인가?","response":"대한민국의 수도는 서울입니다.","critical_spans":[{"start":26,"end":32,"weight":4.0}]}
```

`spans` uses only annotations. `confidence` selects supervised targets with `p(correct token) < threshold`. `hybrid` uses the maximum of the span and confidence weights. Constant confidence weighting uses `W`; linear weighting interpolates from 1 at the threshold to `W` at probability zero. When the confidence cap is active, the graph deterministically retains the lowest-confidence targets in each microbatch. Explicit spans are exempt from the cap. Cap selection reuses the target probabilities and the existing backend argsort plus row-scatter operations; its sort cost is `O(n log n)` on CPU and `O(n log^2 n)` for bitonic backend implementations, where `n` is the microbatch token count.

Critical warmup applies only to the extra critical component: `warmed = 1 + scale * (critical - 1)`. The scale uses the resumed global optimizer step, so it does not restart after a checkpoint resume. For reward-weighted data, the single effective weight is `reward_weight * warmed`; the loss is normalized once by the sum of these effective weights.

```bash
./build/bin/llama-finetune-qlora \
  --model model.gguf \
  --train-file train.jsonl \
  --critical-token-mode hybrid \
  --critical-token-weight 3.0 \
  --critical-confidence-threshold 0.25 \
  --critical-weight-shape linear \
  --critical-warmup-steps 100 \
  --critical-max-fraction 0.25
```

### Verify and use the adapter

```bash
# Hot-load for inference (no merge needed)
./build/bin/llama-cli --model base.gguf --lora adapter.gguf -p "Hello"

# Merge into base model
./build/bin/llama-export-lora \
  --model base.gguf --lora adapter.gguf --output merged.gguf
```

---

## Phase 2 — Reward-Weighted SFT

Built into `llama-finetune-qlora`. When the dataset contains a `reward` or `score` field, the cross-entropy loss for that sample is scaled by the reward before backprop. No extra flags needed — detection is automatic.

---

## Phase 3 — GRPO (Online RL via IPC)

`llama-finetune-qlora --grpo-mode` implements a full GRPO training loop where the Python process owns prompt sampling and reward scoring, and the C++ process owns model state, generation, and gradient updates.

### Quick start

```bash
python3 examples/qlora_training/grpo_example.py \
    --model  ~/qwen3-1.7b-q4_k_m.gguf \
    --output ~/grpo-adapter.gguf \
    --rank 16 --n-steps 200 --n-gen 8
```

For verbose output (includes IPC message trace):

```bash
python3 examples/qlora_training/grpo_example.py \
    --model ~/qwen3-1.7b-q4_k_m.gguf \
    --output ~/grpo-adapter.gguf \
    --verbose
```

Resume from a checkpoint:

```bash
python3 examples/qlora_training/grpo_example.py \
    --model ~/qwen3-1.7b-q4_k_m.gguf \
    --resume   ~/grpo-adapter.ckpt50.gguf \
    --output ~/grpo-adapter.gguf
```

### GRPO-specific flags

| Flag | Default | Description |
|---|---|---|
| `--grpo-mode` | off | Enable GRPO IPC mode |
| `--n-gen` | `8` | Rollouts per prompt |
| `--n-steps` | `500` | Total GRPO steps |
| `--grpo-temp` | `0.8` | Sampling temperature for rollouts |
| `--grpo-max-tokens` | `512` | Max tokens per generation |

All standard flags (`--lora-rank`, `-lr`, `-c`, `-ngl`, `--save-every`, etc.) work in GRPO mode too. `--train-file` is **not** required in GRPO mode.

### IPC protocol

The protocol is line-based over stdout (C++ → Python) and stdin (Python → C++). All non-protocol C++ output (timing, debug, model logs) goes to **stderr** and never contaminates the protocol channel.

**C++ → Python (stdout):**

| Line | When |
|---|---|
| `[QLORA:READY]` | Process initialised, model loaded |
| `[QLORA:PROMPT_REQ:<step>]` | C++ requests the prompt for step N |
| `[QLORA:GEN:<k>/<n>] <text>` | One generation (newlines escaped as `\n`) |
| `[QLORA:REWARD_REQ:<n>]` | C++ requests N reward scores |
| `[QLORA:PROGRESS] step=X/Y loss=Z epoch=A/B` | After each weight update |
| `[QLORA:CHECKPOINT] <path>` | After saving a checkpoint |
| `[QLORA:DONE] final_loss=X` | Training complete |
| `[QLORA:ERROR] <message>` | Fatal error |

**Python → C++ (stdin):**

| Line | Meaning |
|---|---|
| `PROMPT <escaped_text>` | Send prompt for the most recent `PROMPT_REQ` |
| `REWARD <r1> <r2> … <rN>` | Send N advantage scores in `[0, 1]` range |
| `STOP` | Request graceful shutdown after current step |

**Text encoding:** newlines in generation text are escaped as the two-character sequence `\n`; backslashes are doubled. Use `unescape()` from `grpo_example.py` (or any equivalent) to recover the original text.

### Writing your own driver

`grpo_example.py` contains two functions you replace with your own logic:

```python
def get_prompt(step: int) -> str:
    """Return the training prompt for step N."""
    ...

def score_generations(prompt: str, generations: List[str]) -> List[float]:
    """Score each generation. Any numeric range — will be normalised."""
    ...
```

The IPC helpers (`escape`, `unescape`, `parse_ipc`, `read_ipc`, `write_cmd`, `wait_for`, `normalise_rewards`) are standalone and have no external dependencies — copy them into your own project if needed.

### Training loop diagram

```
Python                         C++ (llama-finetune-qlora --grpo-mode)
  │                                │
  │◄──── [QLORA:READY] ────────────┤  model loaded
  │                                │
  │  ┌─────────────────────────────┤
  │  │ for each step:              │
  │  │   ◄── PROMPT_REQ:N ─────────┤
  │  │   ──► PROMPT <text> ────────►  generate n_gen rollouts
  │  │        ◄── GEN:1/n <text> ──┤
  │  │        ◄── GEN:2/n <text> ──┤
  │  │        ...                  │
  │  │        ◄── GEN:n/n <text> ──┤
  │  │   ◄── REWARD_REQ:n ─────────┤
  │  │   (score generations)       │
  │  │   ──► REWARD a1 a2 … an ────►  one backward + AdamW step
  │  │   ◄── PROGRESS step=N/M … ──┤
  │  └─────────────────────────────┤
  │                                │
  │◄──── [QLORA:DONE] ─────────────┤  adapter saved
```

---

## Known Limitations & Optimization Roadmap

### Current limitations

**1. Full backprop through frozen quantized layers**
Every backward step dequantizes all frozen Q4_K_M weight tensors to compute activation gradients (needed to propagate loss from the output back to each LoRA layer). For a 28-layer 1.7B model at `-ub 512`, this is ~280 dequantizing matmuls per step → step time is 3–5× slower than inference.

**2. Activation VRAM**
`--activation-recompute on` supports Gemma4 dense FFNs and MoE FFNs. MoE recomputation covers the shared and routed FFN branches and reuses the original expert selection. Attention, KV writes, residual connections, and per-layer embedding branches stay outside the replay region. Unsupported training graphs reject this option. CUDA supports batched router `GET_ROWS_BACK` without a CPU fallback, including strided top-k indices.

For Gemma4 MoE on a V100 16GB, start with `--device CUDA0 --split-mode none -ngl all -ncmoe 0 --activation-recompute on -fa on -c 8192 -b 8192 -ub 64`. Keeping experts on CUDA avoids copying frozen expert weights on every backward microbatch. Use `-ctk f16 -ctv f16` for additional VRAM headroom; this explicitly selects F16 training KV instead of the default F32. Check peak memory for the selected rank and LoRA targets before increasing the microbatch.

For deterministic on/off comparisons, set `GGML_CUDA_DISABLE_FUSION=1` for both runs and keep the microbatch, KV types, seed, and targets identical. Recomputed activation lifetimes can change CUDA fusion choices and floating-point rounding when fusion is enabled.

**3. Full backprop through all layers** *(partially addressed by `--freeze-layers`)*
Gradients propagate through all layers that have LoRA adapters. Use `--freeze-layers N` to skip LoRA allocation for blk.0..N-1 — those layers receive no gradient (the `grads_needed` pruner already skips their backward ops automatically). Only the top (total_layers - N) layers are trained.

### Optimization roadmap

| Priority | Optimization | Expected gain | Status |
|---|---|---|---|
| ✅ Done | **`--freeze-layers N`** — no LoRA on first N layers; backward auto-pruned | Proportional to N/total | Implemented |
| Done | **`--activation-recompute on|off`** - rematerialize Gemma4 dense and MoE FFNs | Lower activation memory | Implemented; original expert selection retained |
| ✅ Done | **`--train-on-prompt`** — compute loss on prompt tokens too | Configurable loss target | Implemented |
| ✅ Done | **`--shuffle-dataset`** — shuffle windows each epoch | Better convergence | Implemented |
| ✅ Done | **BOS separators** — insert BOS between concatenated samples | Correct cross-sample boundaries | Implemented |
| ✅ Done | **Per-epoch loss summary** — log train/val loss after each epoch | Observability | Implemented |
| ✅ Done | **`MUL_MAT_ID` backward** — LoRA on MoE dense FFN layers; `OUT_PROD_ID` for scattered outer product | Unlocks Mixtral/Nemotron-MoE | Implemented |
| Done | **Quantized `OUT_PROD`** - dequantize on GPU + cuBLAS/hipBLAS for backward matmul | Full GPU training (no CPU fallback) | Implemented |
| ✅ Done | **Reuse `ctx_compute_opt`** — allocate tensor metadata context once, `ggml_reset()` across ubatches | Eliminate ~0.5 s/step overhead | Implemented |
| Implemented | **Static training graphs** - reuse within KV/mask capacity buckets | Shape and phase changes rebuild | CPU/CUDA |
| Low | **`SSM_SCAN/CONV` backward** — enable LoRA on Mamba SSM layers | Unlocks NemotronH SSM layers | Planned |
| Low | **GELU backward** — implement `ggml_gelu_back` kernel (UNARY + GLU) | Support GPT-2/Phi-style models | Planned (needs new CUDA/CPU kernels) |

---

## Implementation notes (for developers)

### Modified llama.cpp files

| File | Change |
|---|---|
| `ggml/src/ggml.c` | Backward graph fixes: `GET_ROWS` 3D, `SET_ROWS`, `MUL_MAT_ID`, `SSM_SCAN/CONV`, `FLASH_ATTN_EXT` all stop gradient; inplace-op assert → warn+skip |
| `src/llama-context.cpp` | `opt_init`: scheduler and graph sized with inflated capacity before `ggml_opt_init`; `opt_epoch_iter`: per-ubatch timing instrumentation; reward scaling via `g_reward_weights` TLS |
| `src/llama-adapter.cpp` | Repack-buft fallback for LoRA tensors: tries device-native buft before CPU |
| `common/common.h` | Added `save_every`, `lora_resume`, `lora_freeze_layers`, activation recomputation, `train_on_prompt`, `shuffle_dataset` fields |
| `common/arg.cpp` | Added `--save-every`, `--resume-ckpt`, `--freeze-layers`, `--activation-recompute`, `--train-on-prompt`, `--shuffle-dataset` arguments |
| `include/llama.h` | Added `llama_opt_set_reward_weights()` and `llama_opt_epoch_range()`; activation recomputation fields in `llama_opt_params`; `shuffle` param in `llama_opt_epoch` |
| `ggml/src/ggml-cuda/out-prod.cu` | Shared CUDA/HIP `OUT_PROD` with quantized src0 (dequantize on GPU + cuBLAS/hipBLAS); `OUT_PROD_ID` for MoE backward |
| `ggml/src/ggml-cuda/ggml-cuda.cu` | `supports_op` for quantized `OUT_PROD` and `OUT_PROD_ID`; CPU-resident ids fix in `mul_mat_id` |
| `ggml/include/ggml-opt.h` | Added activation recomputation policy to `ggml_opt_params` |
| `ggml/src/ggml-opt.cpp` | Propagates activation recomputation policy without marking persistent forward nodes |

### Key invariants

- `params.use_mmap = false` — forced; mmap'd tensors can't have data written back
- The requested `params.flash_attn_type` policy is preserved. Flash attention has a backward implementation; use `--flash-attn on` to reduce attention workspace or `--flash-attn off` when it is slower on the selected backend.
- `params.warmup = false` — warmup runs inference with PARAM tensors → segfault
- KV is F32 by default; explicit cache types and TurboQuant/Hadamard policies are retained automatically
- LoRA A/B tensors are marked `PARAM` via `ggml_set_param` on the tensors loaded by `llama_adapter_lora_init`, not on the pre-init scratch tensors in `lt.buf`
- The adapter GGUF is pre-saved and loaded via `params.lora_adapters` BEFORE `common_init_from_params` so that `sched_reserve` includes LoRA graph nodes in its sizing

### Why opt_init inflation matters

`ggml_opt_init` captures `sched.get()` at construction time. The backward graph (`gb_grad`, `gb_opt`) is ~3–5× larger than the forward graph in node count. If the scheduler hash_set is sized only for the forward graph, `ggml_backend_sched_alloc_graph` on the backward graph will overflow it. We recreate `sched` with `inflated = fwd_nodes × 4` slots BEFORE calling `ggml_opt_init`.

### Reward weighting implementation

`llama_opt_set_reward_weights(weights, n)` sets thread-local `g_reward_weights`. In `opt_epoch`, each window reads `g_reward_weights[idata]` and passes it as `reward_scale` to `opt_epoch_iter`. Inside the iter loop, instead of writing `1.0f` for the correct token's label position in the cross-entropy label tensor, it writes `reward_scale`. Since cross-entropy loss = `-mean(label × log(softmax(logit)))`, scaling the label scales both loss and gradient identically.

### Parallel native QAT and gradient accumulation

Native QAT accepts `--parallel P` and `--grad-accum A`. Context (`-c`), logical batch (`-b`), and microbatch (`-ub`) are specified per sequence. Use `-b` equal to `-c`; `-ub` must divide `-c`. Parallel contexts must be divisible by 256 and use separate KV streams. For example:

```sh
llama-finetune-qat -m model.gguf --train-file train.jsonl --optimizer qlion2 \
    --quant-type q4_0,q8_0 -c 4096 -b 4096 -ub 4096 --parallel 2 --grad-accum 4
```

This processes two independent 4096-token windows together and updates after four parallel batches, for eight sequences per effective batch. Sequence positions and attention/KV streams stay separate. Each window's supervised mean loss contributes equally, including partial final batches. Native Q8 accumulators retain gradients between batches; no dense persistent FP32 gradient accumulator is added. Partial accumulation groups are flushed at the epoch boundary. Checkpoints contain completed optimizer updates and dataset positions in individual windows, so parallelism or accumulation can change on resume. Sequence context must stay the same when resuming a checkpoint that records it.

Single-sequence Gemma4/Lumen native QLion training preserves the complete window backward graph with smaller projection/query tiles. Parallel training and other architectures retain previous KV context but detach earlier microbatch graphs, as in the existing truncated backward path. Parallel/accumulated native QAT currently rejects MTP and critical-token weighting combinations. Ordinary supervision masks and per-window reward weights remain supported.

On Pascal CUDA GPUs, eligible F16/F32 attention backward uses cuBLAS with FP32 probabilities and softmax derivatives. Per-head score scratch is reused and capped at 128 MiB; unsupported bias/softcap/type/size cases keep the generic implementation. Quantized normalization tensors use the same conversion-aware backend placement as their forward graph, allowing GPU forward, backward and QLion updates.
