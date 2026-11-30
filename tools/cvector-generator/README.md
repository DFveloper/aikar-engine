# cvector-generator

This example demonstrates how to generate a control vector using gguf models.

Related PRs:
- [Add support for control vectors](https://github.com/ggml-org/llama.cpp/pull/5970)
- (Issue) [Generate control vector using llama.cpp](https://github.com/ggml-org/llama.cpp/issues/6880)
- [Add cvector-generator example](https://github.com/ggml-org/llama.cpp/pull/7514)

## Examples

```sh
# CPU only
./cvector-generator -m ./llama-3.Q4_K_M.gguf

# With GPU
./cvector-generator -m ./llama-3.Q4_K_M.gguf -ngl 99

# With advanced options
./cvector-generator -m ./llama-3.Q4_K_M.gguf -ngl 99 --pca-iter 2000 --pca-batch 100

# Using mean value instead of PCA
./cvector-generator -m ./llama-3.Q4_K_M.gguf --method mean

# To see help message
./cvector-generator -h
# Then, have a look at "cvector" section
```

## Tips and tricks

If you have multiple lines per prompt, you can escape the newline character (change it to `\n`). For example:

```
<|im_start|>system\nAct like a person who is extremely happy.<|im_end|>
<|im_start|>system\nYou are in a very good mood today<|im_end|>
```

Example to use output file with `llama-cli`:

(Tips: The control vector works better when apply to layers higher than 10)

```sh
./llama-cli -m ./llama-3.Q4_K_M.gguf -p "<|start_header_id|>system<|end_header_id|>\n\nYou are a helpful assistant<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nSing a song<|im_end|><|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n" --special --control-vector-scaled ./control_vector.gguf 0.8 --control-vector-layer-range 10 31
```

## Batched activation collection

`--parallel N` packs up to N independent prompt pairs into the same context. With one attention-model pair, the generator evaluates positive and negative prompts together when both fit in the context. Each sign has an independent sequence ID and positions starting at zero. Corresponding positive and negative chunks enter the same expert matrix multiplication, so the CUDA weight tile serves tokens from both inputs. Longer pairs and multi-pair groups use separate passes per sign. Set `LLAMA_CVECTOR_SEPARATE_SIGNS=1` to compare against separate passes. Positive and negative prompts retain the same space padding and token alignment. The combined padded length must fit `--ctx-size`; the generator starts another group when the context is full. Larger `--ubatch-size` values reuse each weight transfer across more tokens, but increase GPU memory use. Multi-sequence collection currently supports attention models.

Activation collection supports prompts longer than the physical microbatch. The mean method accumulates a running sum instead of retaining the whole dataset's differences. Normalizing the sum gives the same direction as normalizing its mean. GPU split mode remains configurable with `--split-mode`; compare layer and tensor modes on the intended inputs.

To collect selected zero-based layer outputs, use `--cvector-layers 11,17,23,28`. Selected vectors use `controlvector.target=layer_output` and tensor names matching these layer indices. Without this option, the existing all-layer format is retained. The final layer is excluded because inference may crop its token rows.

```sh
./build/bin/llama-cvector-generator -m model.gguf --positive-file positive.txt --negative-file negative.txt --method mean --cvector-layers 11,17,23,28 --parallel 4 -c 16384 -b 16384 -ub 2048 --device CUDA0,CUDA1 -ngl 99 --split-mode tensor --tensor-split 1,1 -fa on --fit off
```

## Expert parallel CUDA generation

For Gemma4 MoE, `--split-mode expert --device CUDA0,CUDA1 --tensor-split 1,1` places whole routed experts on each GPU. Attention heads, KV and the shared FFN use the existing tensor-parallel path. Router probabilities are replicated. Each GPU remaps global routing IDs to its local experts, groups token rows by expert and interleaves the two batch halves within each expert. Tokens from concurrent positive/negative inputs then share matrix-multiplication weight tiles, and the routing maps restore their original output positions. Expert activations stay local through GEGLU; down-projection results are summed across GPUs before the next nonlinear layer. This inference-only mode currently requires quantized routed weights and CUDA devices. On Volta, the existing MMA attention kernel can gather separate KV row lists for concurrent sequences; this avoids scanning another sequence's cache.

The CUDA Q4_0 packed gate/up path fuses matrix multiplication and GEGLU for batched inputs, including the 704-row expert width. Set `GGML_CUDA_FUSE_MOE_REDUCTION=1` to also fuse per-expert scales, routing weights and expert summation into MMQ write-back for large batches. This optional path reduces intermediate storage but can cost throughput on Volta, so it is disabled by default. CPU fallback and other split modes remain available. Compare the resulting vectors and elapsed time on the intended workload before selecting this mode for a long run.

The regression tests can be selected with `test-backend-ops -b 'Meta(CUDA0,CUDA1)' -o MOE_EXPERT_PARALLEL`. They cover uneven token counts, the packed gate/up layout, narrow experts and routing all tokens to one GPU's experts. The same operation filter on a single CUDA backend tests the fused path against CPU results.
