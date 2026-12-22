# Lumen 4 MoE with GEV

The `lumen4moe` GGUF contains the Rocovite Alpha Gemma 4 MoE base, optional Loop weights and an optional Decision head. The packer preserves the original tensor payloads. Loop replays first-pass KV without additional lossy KV compression. The packed GEV LoRA remains switchable per request.

## Convert and pack

Run from the engine root with NumPy, safetensors and the gguf-py dependencies. Use new output paths. The installed model directory contains an exported Loop checkpoint and the packed model.

```bash
D=/mnt/openwebui/AIKAR/Lumen-4-Pulsar
G="$D/GEV-26B-Decide"
BASE=/mnt/openwebui/AIKAR/Rocovite-Alpha/Rocovite-Alpha-it-Q4_0.gguf
MODEL="$D/Lumen-4-MoE-Rocovite-Alpha-long01-GEV.gguf"
LOOP="$G/loop-long01.gguf"
hf download autotrust/GEV-26B-Decide --revision eea849038e792cd09aa731d59d586f0eaf2c18f6 \
    adapter/adapter_config.json adapter/adapter_model.safetensors head.safetensors judge_config.json calibration.json --local-dir "$G"
venv/bin/python scripts/lumen4_gev.py "$G" --adapter "$G/gev-decision.gguf" --head "$G/gev-head.gguf"
venv/bin/python scripts/lumen4_moe.py --base "$BASE" --loop "$LOOP" --head "$G/gev-head.gguf" --lora "$G/gev-decision.gguf" -o "$MODEL"
```

To export the full QLion replacement checkpoint from its original seed, use Python 3.11 or newer.

```bash
R=/mnt/openwebui/AIKAR/Rocovite-Alpha/native-loop-01
venv/bin/python scripts/lumen4_moe.py --export-loop "$R/q4/long01/adapter.gguf" "$R/q4/base.gguf" "$R/init.gguf" -o "$LOOP"
```

## Run and test

The installed `$D/start.sh` links to the engine's `start.sh`. It uses the server in build-lumen/bin, the WebUI in ui/apps/chat/dist and only the CUDA backend from build-volta-fp8/bin. To rebuild that backend in the configured SM70 build with CUTLASS 3.5.1 run `cmake --build build-volta-fp8 --target ggml-cuda`. For a fresh UI build run `npm ci && npx vite build` in ui/apps/chat.

Rebuild the server's libllama from the same source tree for the single-slot prompt memory optimization. The CUDA build alone does not include src/llama-context.cpp.

The default uses one 16 GiB V100, one 262144-token slot, FP16 managed KV, batch and microbatch size 1152, and no context checkpoints. It passes --image-max-tokens 1120, the model maximum. UBATCH_SIZE must be at least 1152. Set `UBATCH_SIZE=2048` to use six CPU expert layers with a 1024 MiB cache. Set CUDA_VISIBLE_DEVICES to a single GPU UUID to change the device. The projector uses the CPU and two MoE layers use CPU storage with a 384 MiB expert cache on CUDA. MMPROJ_DEVICE=CUDA0 moves the projector to CUDA and selects eight CPU expert layers with a 1536 MiB cache. N_CPU_MOE=0 keeps all experts on CUDA when the context fits, and MOE_CACHE_MIB overrides the cache size.

The default `LUMEN_PRECISION=fp16` uses FP16 activations for eligible packed Q4_0 dense projections and enables paired gate/up. Eligible routed experts use the fused CUTLASS FP16 path for 256 to 8192 tokens. Set `GGML_CUDA_VOLTA_Q4_EXPERT_FP16=0` to retain Q8_1 expert activations during prefill. Weights keep their original GGUF precision. Unsupported shapes and CPU-cached experts can still use the standard quantized kernels. The runtime does not convert the entire model to FP16.

For single-token decode, `GGML_CUDA_VOLTA_Q4_VEC_FP16` selects packed dense projections (bit 0) and tiled expert projections (bit 1). The FP16 launcher enables both with value 3. Use 0 to keep the Q8_1 vector path. The SM70 kernel packs activations once per projection, unpacks Q4 to FP16 in registers and accumulates in FP32. Gate and up share one launch when paired. The last group pads missing K blocks with zeros so every lane executes MMA.

Use `LUMEN_PRECISION=q8_1 ./start.sh` to reproduce the original long-context launcher's activation rounding and dense projections. Keep the same GGUF, LoRA, device, request, cache state and pass count. Changing BATCH_SIZE or CTX_CHECKPOINTS can change prompt partitions and logit bits. FP16 and Q8_1 can produce different logits and generated tokens. For single-token indexed FP16 KV with head size 256 or 512, the FP16 launcher selects vector Flash Attention. Set `GGML_CUDA_VOLTA_F16_VEC_ROWS=0` to retain the MMA reduction order.

When the optional expert layout is enabled, the backend interleaves 16 gate and 16 up columns in each eligible Q4_0 expert tile. The down projection uses 32-column groups. The conversion is reversible and leaves the GGUF unchanged. GGML_CUDA_VOLTA_Q4_TRACE=1 logs conversions. GGML_CUDA_VOLTA_Q4_EXPERT_LAYOUT=0 disables this packing. Decode weight streams bypass L1 with cg loads to preserve activation locality.

The fused expert path uses CUTLASS with gate/up and GeGLU in one kernel, then down with scaling in one kernel. Its grid pairs adjacent routing tiles for the same weight tile before advancing to the next output tile. Each row keeps its original M32 or M64 kernel and K reduction order.

For 16 query heads on SM70, Flash Attention specializes D=256 with GQA 2 and D=512 with GQA 8. One warp classifies each 32-key mask tile across the valid query rows, including a partial final tile. All heads share these flags. Fully masked tiles are skipped, zero masks need no bias loads, and mixed tiles use the original FP16 or packed I32 mask. Split Stream-K tiles use the generic kernel.

The D=512 path uses 16 warps: four QK producers and twelve consumers split across three V column ranges. Double-buffered shared tiles and named barriers overlap weight loading with tensor-core work. The D=256 path schedules late queries first and overlaps QK multiplication with V loads. Unsupported shapes and grids fall back to the generic Stream-K path. Run `test-volta-fp16` to compare output bytes against the generic path for causal masks and indexed sliding windows.

Run `ctest --test-dir build-volta-fp8 -R 'test-volta-(fp16|q4-exact|q4-packed)$' --output-on-failure` after building the test targets. The attention check compares all output bytes against the generic kernel using both contiguous and indexed KV. For server regression checks compare all vocabulary logits at every sampled step. Equal token IDs alone do not establish bitwise equality.

Run LOOP_PASSES=1 "$D/start.sh" for a single pass without replay. The embedded Loop adapter stays loaded. The installed model defaults to three passes. BATCH_SIZE changes both batch sizes. Set CTX_CHECKPOINTS to change the count. Long prompts can spill KV pages into host memory and slow down inference. CTX_SIZE sets the context limit. The server listens on 0.0.0.0:11435 without authentication. Restrict access to trusted clients.

```bash
"$D/start.sh"
# From another shell
curl -s http://127.0.0.1:11435/v1/decide -H 'Content-Type: application/json' \
    -d '{"kind":"choice","state":"Paris is in France.","question":"Where is Paris?","options":["France","Italy","Japan"],"loop_passes":2}'
python3 tests/test-lumen4-server.py
```

Pass the same file to -m and --lora for a standalone packed model. The server activates the `gev-decision` LoRA for Decision requests. Chat uses the base and Loop by default. Use `AIKAR_DECISION_LORA` for the adapter path, or override its scale in a request with `"lora":[{"id":0,"scale":0}]`. The original FP32 PEFT factors cover 205 projections at rank 32 and alpha 64. No SVD recovery is needed. Set `AIKAR_GEMMA4_DECISION_HEAD` to override the embedded head with a compatible GGUF. With a plain base, also set `AIKAR_GEMMA4_LOOP_ADAPTER` to the exported Loop file.

* POST /v1/decide accepts GEV System 1 text or JSON state, question and kind. Choice uses 2 to 16 options directly and a tournament for 17 to 256. Score uses 0 to 5. Noul uses false and true. Images are zero-shot. Pass an images array of image data URLs with --mmproj enabled. Adaptive thinking is unsupported.
* POST /v1/systemone and /v1/decisions accept a questions object with type, instructions and criteria. Each choice has up to 16 options. Score criteria label consecutive slots starting at zero. Use the instructions to explain the rubric.
* POST /v1/chat/completions serves OpenAI-compatible chat. The WebUI offers Chat and Decision. All these routes accept integer loop_passes from 1 to 4, default 3 on the installed model.

For standalone inference, stop the server first if VRAM is limited.

```bash
"$D/run-lumen4-decision.sh" choice 'Paris is in France.' 'Where is Paris?' France Italy Japan
export AIKAR_DECISION_LORA="$G/gev-decision.gguf"
python3 tests/test-lumen4-moe.py build-lumen/bin/llama-simple "$BASE" "$LOOP" "$G/gev-head.gguf" "$MODEL" -ngl 0
```

The native implementation uses the bare-v1 prompt with BOS and the last post-norm embedding. llama_gev_score computes active rows of the FP32 projection with bias and a tanh soft cap of 30. Divide by llama_decision_temperature before softmax.

[Autotrust](https://huggingface.co/autotrust/GEV-26B-Decide) publishes the adapter, head and calibration under Apache-2.0. The base retains its own terms. The published calibration used the original Gemma backbone. Validate accuracy and thresholds separately on the quantized Rocovite model with Loop.
