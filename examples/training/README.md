# llama.cpp/examples/training

This directory contains examples related to language model training using llama.cpp/GGML.
So far finetuning is technically functional (for FP32 models and limited hardware setups) but the code is very much WIP.
Finetuning of Stories 260K and LLaMA 3.2 1b seems to work with 24 GB of memory.
**For CPU training, compile llama.cpp without any additional backends such as CUDA.**
**For CUDA training, use the maximum number of GPU layers.**

Flash attention is disabled during training because `FLASH_ATTN_EXT` has no backward pass.

Proof of concept:

``` sh
export model_name=llama_3.2-1b && export quantization=f32
./build/bin/llama-finetune --file wikitext-2-raw/wiki.test.raw -ngl 999 --model models/${model_name}-${quantization}.gguf -c 512 -b 512 -ub 512
./build/bin/llama-perplexity --file wikitext-2-raw/wiki.test.raw -ngl 999 --model finetuned-model.gguf
```

The perplexity value of the finetuned model should be lower after training on the test set for 2 epochs.

## BADA Gen57

`--optimizer bada` uses the frozen genome `4dfccdc7776d9c644eac`: Q4_0 momentum and one scaled FP16 statistic per eight elements, 6.5 packed bits per weight on complete blocks. CUDA uses a fused SM70 kernel and CPU uses a bounded 32-element reference. Neither path keeps full-size unpacked momentum or variance.

The QAT trainer accepts the same option and retains its existing FP32 master weights. Only the 6.5 bpw BADA variant is supported. `--optimizer adamw_8bit` stores both AdamW moments in Q8_0 (17 bpw including scales). BARAM is no longer an optimizer option. Historical research artifacts are preserved.

The formula, memory accounting, reproduction commands and measured limitations are in [experiments/bada](../../experiments/bada/README.md). Synthetic proxy improvements do not establish a language-model training improvement.
