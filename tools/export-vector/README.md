# llama-export-vector

Pack fitted low-rank FFN down-projection updates and RMSNorm gain changes into a GGUF adapter, then bake them into existing tensors in a model GGUF. The resulting model loads directly in llama.cpp. The adapter is an input to this exporter.

The command is available in the build's `bin` directory. It uses Python 3.10 or later and the repository's GGUF Python tools with NumPy (`python3 -m pip install ./gguf-py`).

```sh
cmake --build build --target llama-export-vector
build/bin/llama-export-vector -m base.gguf \
  --fit 11=rank32-layer11.npz --fit 17=rank32-layer17.npz \
  --fit 23=rank32-layer23.npz --fit 28=rank32-layer28.npz \
  -o rank32-vector.adapter.gguf

build/bin/llama-export-vector -m base.gguf --adapter rank32-vector.adapter.gguf \
  --outtype q8_0 -o rank32-q8.gguf
```

The fit archives contain the shared and per-expert input axes, output bases, coefficients, and gain deltas from the Rank 32 fit. The adapter stores them in FP32 and binds them to the base file's SHA-256. Baking uses the reference fit's FP32 matrix multiplication and rounds the updated down projections to Q8_0 by default. Use `--outtype f16` for FP16 down projections. The exporter preserves the base model's metadata, including its chat template. For byte-level reproducibility across machines, use the same NumPy/BLAS configuration and compare the result's SHA-256.

The Vector 88 Rank 32 Q8_0 bake was reproduced byte for byte with NumPy 2.3.5 and `OPENBLAS_NUM_THREADS=2` on the original host. Its SHA-256 before the chat-template update is `345844dfcb7ab4c6b4203b9d4faa36bea500f1cfc46958df4787144826780e54`.

Use repeatable `--target-tensor REGEX` to bake only matching GGUF tensor names. A tensor is selected if any of the supplied expressions matches. Unselected tensors retain their original bytes and types.

Use `--tensor-type REGEX=TYPE` or `--tensor-type-file FILE` to override the output type of selected tensors. As in `llama-export-lora`, the file contains whitespace-separated `REGEX=TYPE` entries and the first matching rule wins across all arguments. The type must be writable by the GGUF Python tools. RMSNorm gains accept F32 and F16.

```sh
build/bin/llama-export-vector -m base.gguf --adapter rank32-vector.adapter.gguf \
  --target-tensor 'ffn_down(_exps)?\.weight$' --tensor-type-file tensor-types.txt \
  -o rank32-down-only.gguf
```

### Direct control-vector bake

```sh
build/bin/llama-export-vector -m base.gguf --control-vector control-vector-88.gguf \
  --scale 1.0 -o cvector-baked.gguf
```

This mode accepts a standard `controlvector` GGUF and applies the existing Gemma 4 attention-output row update from `scripts/bake-vector.py`. For each `direction.N` it adds the scaled direction to every input column of `blk.N.attn_output.weight`. The source tensor type is the default. Both target filtering and type overrides also apply in this mode.

This is a weight-space approximation. The runtime control vector adds a constant at the block output, while the attention-output row update depends on the current attention activations. The calibrated Rank 32 FFN/RMSNorm bake uses the fitted adapter workflow above.

### Logit bias bake

```sh
build/bin/llama-export-vector -m base.gguf --logit-bias-file emoji_bias.json \
  --logit-bias-features last-hidden.npy -o bias-baked.gguf
```

The JSON maps decimal token IDs to finite numeric biases. Provide an FP32 NPY
matrix with shape `(positions, hidden_size)` containing Gemma 4's final
post-RMSNorm activations captured from the same base model. The exporter fits a
shared weight direction and adjusts each selected token's output row. With
softcap, it fits the requested offset at that token's median calibration logit.
The resulting bias varies with context. Gemma 4 models with tied embeddings
also receive the same changes on the input side.

The default keeps the head's source type and copies unselected rows verbatim.
An output type override requantizes the entire selected tensor. `--outtype`
accepts F16, Q8_0, Q4_0, and Q2_0. Q2_0 requires an input width divisible by 64
and a llama.cpp build with Q2_0 support.
