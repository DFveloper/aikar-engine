# Volta FP4, FP8 and FP16 GEMM

## Scope and selection

Build with CUDA 11.8 or 12.x and an unmodified CUTLASS 3.5.1 checkout. Set `GGML_CUDA_VOLTA_CUTLASS` to the checkout root. The FP4 and FP8 targets patch their own build-directory headers. FP4 loads A/B at K0/K2 and stores to shared memory at K4/K6. FP8 keeps the cooperative pipeline and the existing W8A8 and W8A16 selection via `GGML_CUDA_VOLTA_FP8`. Without this option the build omits all three CUTLASS targets.

### Lumen-4-Pulsar server

The local launcher uses the V100 UUIDs in `start.sh`. An explicit `LUMEN_GPUS` selects the matching profile. Otherwise it uses `CUDA_VISIBLE_DEVICES` if set and defaults to the primary V100. The two-device profile uses expert parallelism (`-sm expert`) and places the vision projector on the second card.

```bash
./start.sh
LUMEN_MODEL=/mnt/openwebui/AIKAR/Lumen-4-Pulsar/gemma-4-26B_q4_0-it.gguf ./start.sh
LUMEN_GPUS=2 ./start.sh
LUMEN_GPUS=1 LUMEN_FP8_KV=0 LOOP_PASSES=1 PARALLEL=1 ./start.sh
```

Lumen defaults to four passes. Gemma files named `gemma-4-*` or `gemma4-*` use their native pass count and load a decision LoRA only when `AIKAR_DECISION_LORA` is set. Both launcher profiles default to FP8 paged KV. Set `LUMEN_FP8_KV=0` for FP16 or `LUMEN_PAGED_KV=0` for Unified KV.

Standalone `llama-server` selects FP8 paged KV, a microbatch of 2048, and a 512 MiB GPU prefix cache for compatible Gemma 4 MoE Q4_0 models on one V100 with the FP8 CUDA backend. F16 paged KV also uses a 2048 microbatch and packed D512 prefill, with one slot by default to limit KV memory pressure across slots. The prefix cache retains completed text prompts and, in the FP8 profile, intermediate microbatch boundaries within its budget. Use `--no-cache-prefix-gpu` to disable it or `--cache-prefix-gpu-mib N` to change its budget. The single-card profile uses managed memory and limits paged KV prefetch to allocations up to 32 MiB. Use `GGML_CUDA_VOLTA_KV_PREFETCH_MIB` to change this threshold.

For a fresh build, put the CUDA backend and server in the same bin directory. Set `LUMEN_BIN_DIR` to use a different location. The launcher requires the local model, projector and UI assets.

```bash
cmake -S . -B build-paged -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DGGML_CUDA_GRAPHS=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_VOLTA_CUTLASS="$HOME/volta-fp8/cutlass-3.5.1" -DLLAMA_BUILD_SERVER=ON
cmake --build build-paged --target llama-server
```

### Volta Q4 decode and expert packing

The Gemma 4 graph groups independent Q, K and V projections during single-token decode. On V100 the packed Q4 vector path can share one FP16 activation conversion and issue one grid for widths 4096, 2048 and 2048 with input width 2816. The grid reads the original three weight buffers and writes separate outputs. It uses the same MMA and reduction order as three vector launches. Layers that replay cached K/V or share K and V retain their existing path.

For packed Q4 with input width 2816, the QKV grid unrolls six blocks per iteration. The expert grids keep their own unroll factor. The weight layout is shared across these paths.

For eligible single-token rank-16 decision adapters, one cooperative grid packs the activation, computes the modulated FP32 rank vector, runs Q4 GEMV and adds the scaled adapter output. Each 256-thread block processes two independent eight-row tiles. The rank reduction keeps the original 256-thread summation order. A grid barrier makes the packed input and 64-byte rank vector visible to all blocks. Wide projections reuse the same resident blocks. Devices without cooperative launch and incompatible output widths use the two-kernel path.

The SM70 router specializes the bias-free 128-expert top-8 case using the [vllm.cpp register slot strategy](https://github.com/localai-org/vllm.cpp/blob/d6a5a409d2f30f696466babc8516d2216e885c51/src/vt/cuda/cuda_moe.cu#L237-L331). Each lane keeps one output slot. The existing ballot tie break and warp normalization order stay unchanged.

For single-token paged FP8 decode with 16 query heads, SM70 can share K and V between pairs of queries at D256 with eight KV heads or D512 with two KV heads. Both grids must support one partition per tile to preserve reduction order. Other lengths and FP16 KV use the existing vector kernel.

The SM70 expert loader transposes 32 rows by 22 Q4 blocks in 12,672 bytes of shared memory. This changes the transfer pattern at load and readback time. It preserves the packed representation, the scratch allocation and the inference kernels. Time this operation separately from token generation.

Run `ctest --test-dir build-paged -R '^test-volta-q4-exact$' --output-on-failure` with a single V100 visible after building the test target. It compares all 8192 QKV elements byte for byte, checks the cooperative adapter at input widths 2816, 4096 and 8192 against separate rank-16 reductions and checks expert upload, readback and partial writes. For a server trace, count `q4_qkv_vec` and `pack_vector` launches during decode and `volta_repack_experts` during model load.

### Packed Q4 dense prefill on SM70

The paired shared FFN gate/up GEMM and selected dense projections load compressed Q4 weights and FP16 scales ahead of the next K iteration. The iterator expands each tile immediately before writing it to shared memory. The tile shapes, FP16 weight values, FP32 MMA order and GEGLU epilogue match the existing path. The standalone server selects this pipeline through its existing V100 packed Q4 defaults.

For a paired gate/up followed directly by an eligible Q4_0 down projection, the gate/up epilogue writes FP16 activations to the buffer consumed by the down GEMM. This skips the FP32 GEGLU buffer write and the following FP32-to-FP16 conversion kernel. The conversion takes place after the same FP32 GEGLU calculation.

On one V100-SXM2-16GB with Gemma 4 26B A4B Q4_0 and paged FP8 KV, `llama-server` processed prompts with one output token, one slot, a microbatch of 1152 and prompt caching disabled. Two processes per variant ran in baseline, new, new, baseline order. The table uses the median of 20 measured prompt evaluations per variant after discarding the first evaluation of each size in each process.

| Input | Existing pipeline | Delayed unpacking | Change |
|---|---:|---:|---:|
| 512 tokens | 4771 tok/s | 4840 tok/s | +1.45% |
| 1152 tokens | 5750 tok/s | 5828 tok/s | +1.36% |

An isolated paired 4224-by-2816 gate/up GEMM improved by 14.6% at 1152 rows. The raw FP32 model logit comparison used paged FP8 KV at 256, 512, 1024, 1152 and 2048 tokens, paged F16 KV at 512 tokens and a 34-token teacher-forced decode. All scored vectors matched byte for byte.

### Routed Q4 down projections on SM70

The single-token fused FFN uses the [grouped quantized dot warp mapping](https://github.com/localai-org/vllm.cpp/blob/d6a5a409d2f30f696466babc8516d2216e885c51/src/vt/cuda/cuda_quant_dot.cu#L1983-L2018) adapted to SM70 MMA. Four warps share a block, each computing eight outputs for one selected expert. Two FP32 accumulator fragments per lane preserve the old eight-part reduction order without a shared-memory exchange. The last two missing Q4 blocks use zero operands so all lanes execute the same MMA instructions.

### Gemma 4 routed Q4 prefill on SM70

For batches using 128-row expert tiles, compact dispatch builds separate lists for 128-row tiles and 32- or 64-row tails. Gate/up and down share those lists. The maximum launch size for the 128-row list comes from the routed row count, since every tile in that list covers at least 97 rows.

For tiled Q4_0 experts, `GGML_CUDA_VOLTA_Q4_COMPACT_TILES=1` builds a dense tile list from the expert ranges and shares it between gate/up and down. CTAs visit a group of row tiles for each output column tile. The tile boundaries, K iteration order, GEGLU conversion, expert scale and output slots follow the existing kernels. vLLM's Triton MoE uses the same grouped M traversal over its block-aligned expert assignments. [vLLM expert alignment](https://github.com/vllm-project/vllm/blob/81668ca6e597e03ca6c495f215aabd0dbdcc3017/vllm/model_executor/layers/fused_moe/moe_align_block_size.py#L55-L156), [vLLM grouped traversal](https://github.com/vllm-project/vllm/blob/81668ca6e597e03ca6c495f215aabd0dbdcc3017/vllm/model_executor/layers/fused_moe/fused_moe.py#L484-L489)

On one V100-SXM2-16GB with Gemma 4 26B A4B Q4_0, FP16 activations and paged FP8 KV, a 1024-token run requesting one logit vector spent 69.0 ms in routed expert GEMMs, 67.4 ms in dense CUTLASS and shared gate/up GEMMs, and 13.7 ms in D256/D512 Flash Attention. The trace records 175.0 ms of GPU kernel time. Building the original expert tile map took 0.95 ms. These timings measure the local engine. Upstream vLLM's current CUDA installation requires SM75 or later, so a direct V100 comparison needs a compatible fork and matching weights, batch and KV settings. [vLLM GPU requirements](https://docs.vllm.ai/en/latest/getting_started/installation/gpu/)

Median prefill rate over ten warm runs with one logit vector, resetting KV before each run.

| Input | Existing dispatch | Compact dispatch |
|---|---:|---:|
| 256 tokens | 3525 tok/s | 3501 tok/s |
| 512 tokens | 4848 tok/s | 4857 tok/s |
| 1024 tokens | 5583 tok/s | 5572 tok/s |

The differences fall within run variation, so dispatch stays opt-in. Raw FP32 reference comparisons used paged FP8 KV at 256, 512, 1024 and 2048 input tokens, paged F16 KV at 512, and teacher-forced decode at 34 with paged FP8 KV. All scored vectors matched byte for byte. The 2048-token case uses 1024-token microbatches. The CUDA unit test also exercises skipped slots, empty experts and partial tiles.

To compare against a saved run, use the same Volta environment in both commands.

```bash
GGML_CUDA_VOLTA_Q4_COMPACT_TILES=0 build-paged/bin/test-volta-q4-raw-logits "$model" README.md prefill.raw record prefill 1 1024
GGML_CUDA_VOLTA_Q4_COMPACT_TILES=1 build-paged/bin/test-volta-q4-raw-logits "$model" README.md prefill.raw exact prefill 1 1024
```

### Volta MoE output reduction

For contiguous FP32 expert outputs with width 2816 and eight selected experts, SM70 uses a flat output grid based on [vllm.cpp MoeCombineKernel](https://github.com/localai-org/vllm.cpp/blob/d6a5a409d2f30f696466babc8516d2216e885c51/src/vt/cuda/cuda_moe.cu#L671-L694). Each thread computes one output. The specialized kernel applies the optional expert scale before the router weight, rounds the first product, then accumulates seven FMAs in expert order. Combining both scales before multiplication can change the result. Other shapes use the general reduction.

### Paged FP8 and Q4 resource checks

For SM70, compile the CUDA objects with `-Xptxas=-v` and save the compiler output. Run `python3 tests/validate-volta-spills.py fattn.log kernel.log ggml-cuda.log combine.log topk.log` on the logs for `fattn.cu`, `volta-fp16/kernel.cu`, `ggml-cuda.cu`, `moe-weighted-reduction.cu` and `topk-moe.cu`. The check covers the D256 and D512 paged FP8 kernels, Q4 MMA vector kernels, warp-level expert GEMV, grouped expert kernels, both MoE combine variants, fused RMSNorm kernels, paired KV writes, QKV decode, both rank-16 Q4 paths, top-8 routing, paired GQA decode and the four expert repack variants. Dynamic shared memory is separate from the compiler's static allocation. The D512 prefill kernel requests 52,224 bytes per block for packed KV and 95,744 bytes for direct paged KV. The grouped expert kernels request 24,576 bytes for 32- and 64-row tiles and 32,768 bytes for 128-row tiles.

The expert profile mirrors shared FFN activations for the decision LoRA. Both devices hold KV, with managed allocations for long contexts on supported V100s.

Build the `test-volta-q4-raw-logits` target with tests enabled. Compare the same weights, input, visible GPU and activation settings. Use the launcher values for the Volta environment variables. For Lumen export `LOOP_PASSES=1` or `4` and `AIKAR_DECISION_LORA="$model"` to include the decision adapter. Unset both for native Gemma. Repeat with `LUMEN_FP8_KV=0` to test FP16.

```bash
export LUMEN_FP8_KV=1
for mode in decode prefill; do
    n=34
    if [ "$mode" = prefill ]; then n=512; fi
    LUMEN_PAGED_KV=0 build-paged/bin/test-volta-q4-raw-logits "$model" README.md "$mode.ref" record "$mode" 1 "$n"
    LUMEN_PAGED_KV=1 build-paged/bin/test-volta-q4-raw-logits "$model" README.md "$mode.ref" exact "$mode" 1 "$n"
done
```

### Native FP16

On 80-SM SM70 devices the FP16 path handles unbatched dense matrix multiplication with FP16 weights, FP16 compute inputs, FP32 accumulation and FP32 output. It preserves the existing activation conversion policy. The specialized kernels require N = K = 4096, packed rows and 16-byte aligned pointers. Other shapes and strides keep the existing dispatch.

| M | Automatic selection |
|---|---|
| 4, 8 | 8x32 inline PTX tile with four K partitions |
| 32, 64 | 32x64 or 64x64 inline PTX tile with four K partitions |
| 128 | 64x64 CUTLASS tile |
| 512, 1024 | 128x256 CUTLASS tile |
| 2048, 4096 | 128x256 for full groups of 640 rows, then 128x128 |

Split-K uses the stream's ggml pool for up to 4 MiB of FP32 partial sums and a separate FP32 reduction. Split-K and the 128-row path can differ slightly from cuBLAS due to reduction order.

Set `GGML_CUDA_VOLTA_FP16_MODE` before starting the process to compare the following alternatives. Unlisted sizes retain automatic selection.

- `direct` adds M = 1, 2, 16 to the small split-K path. At M = 128, 1024 and 4096 it selects ports of the earlier preexpanded FP16 kernels from gemm_epilogue, gemm_early and gemm_operand3 respectively. These read half8 vectors directly and omit FP4 scaling and packing.
- `square` uses the 128x128x32 CTA, 64x64x32 warp and identity swizzle from bench_noscale at M = 4096. The original benchmark loads packed 4-bit inputs with fixed scale and an epilogue multiplier of 16384. This port reads native FP16 with alpha = 1.

Set `GGML_CUDA_DISABLE_VOLTA_FP16=1` to bypass all of these kernels. Run `ctest --test-dir build -R '^test-volta-fp16' --output-on-failure` with the V100 selected via `CUDA_VISIBLE_DEVICES` to compare ggml graph outputs against cuBLAS in all three modes.

### Experimental Q4_0 weights with FP16 activations

Set `GGML_CUDA_VOLTA_Q4_FP16=1` to unpack Q4_0 in the CUTLASS B iterator for contiguous unbatched 4096x4096 weights and M in {128, 512, 1024, 2048, 4096}. This applies to the FP16 cuBLAS fallback with F32 input and output on an 80-SM V100. Earlier dispatches keep priority. Leave it off by default because large M repeats unpacking across row tiles.

Set `GGML_CUDA_VOLTA_Q4_PACKED=1` before upload to use reversible in-place packing. An eligible 4096x4096 weight occupies 9 MiB after upload. Conversion and restoration temporarily allocate another weight-sized buffer. If packing cannot allocate scratch, the original layout remains active. Raw reads, partial writes and unsupported consumers restore the original bytes before access. A subsequent upload ending at the tensor boundary can pack the tensor again. Changes to the layout invalidate captured CUDA graphs.

Packing requires a contiguous Q4_0 matrix with K divisible by 32, a 16-byte aligned pointer and an unmanaged CUDA weights buffer on an 80-SM V100. Views, parameters and high precision mode are excluded. Packed multiplication accepts contiguous unbatched F32 inputs and outputs at default precision. The packer groups blocks by K and stores FP16 scales separately. Each 32-bit word holds eight values with even and odd positions in separate halves.

- M=1 reuses MMVQ activation quantization and computes two DP4A partial sums per Q4_0 block in the original reduction order.
- For 2 <= M <= 64 and K >= 512, split K into 8, 4 or 2 parts at M <= 16, M <= 32 or M <= 64 respectively. Reduce FP32 partials after MMA.
- For M divisible by 128 and N divisible by 64, use CUTLASS with runtime strides. At N=K=4096 it uses a 128x64x32 CTA at M=128 and 128x256x32 at M in {512, 1024, 2048, 4096}. The iterator decodes four half2 pairs before staging FP16 in shared memory.
- Other supported shapes use warp MMA with masked M and N tails. Set `GGML_CUDA_VOLTA_Q4_SHARED=1` to compare four warps sharing a compressed B tile on this path at M > 8. The default reads B directly into registers. Small multi-row batches use FP16 activations instead of the default quantized activations, so results can differ.

With the V100 selected and other overrides unset, run these commands in the build directory.

```sh
cmake --build . --target bench-volta-q4
bin/bench-volta-q4
GGML_CUDA_VOLTA_Q4_FP16=1 bin/bench-volta-q4
GGML_CUDA_VOLTA_Q4_PACKED=1 bin/bench-volta-q4
GGML_CUDA_VOLTA_Q4_PACKED=1 GGML_CUDA_VOLTA_Q4_SHARED=1 bin/bench-volta-q4
BENCH_EXPANDED_FP16=1 bin/bench-volta-q4
```

Graph latency in microseconds on a V100-SXM2-16GB with a 150 W limit and CUDA 12.4, N=K=4096. Each entry is the median of seven means of 30 synchronous graph calls after 30 warmups. Timings include activation handling and exclude weight upload and packing. The shared variant changes only the generic MMA kernel at M > 8.

| M | Default Q4_0 | In-place Q4_0 | Shared variant |
|---:|---:|---:|---:|
| 1 | 30.46 | 23.85 | - |
| 8 | 52.20 | 42.67 | - |
| 16 | 78.61 | 55.91 | 96.84 |
| 32 | 99.96 | 85.22 | 108.00 |
| 64 | 173.06 | 144.36 | 194.44 |
| 128 | 341.06 | 136.14 | - |
| 512 | 529.07 | 357.03 | - |
| 1024 | 906.36 | 707.57 | - |
| 2048 | 1674.56 | 1429.25 | - |
| 4096 | 3152.32 | 2742.00 | - |

The packed benchmark checks the 9 MiB weight allocation, byte-exact readback, partial updates, reupload and a fallback F32 cast. It also covers (N,K) = (37,96), (37,544), (768,256) and (256,768). At M=128, N=256, K=768, latency increased from 28.38 to 31.31 us. Keep the path opt-in.

On a local 6.82M parameter Gemma 4 Q4_0 fixture, `test-volta-q4-raw-logits` compared 511 scored positions in one 1024-token chunk. Decode logits matched exactly. Prefill had no top-1 changes and a maximum absolute logit difference of 0.00015682. These checks cover one small model.

With `llama-bench -m MODEL -p 128,512 -n 64 -ngl 99 -r 15`, the same fixture measured the following rates in tokens/s (mean +/- standard deviation). The differences are within run variability.

| Test | Default | Packed |
|---|---:|---:|
| pp128 | 61908.79 +/- 11201.75 | 62523.68 +/- 10034.89 |
| pp512 | 70282.55 +/- 5142.93 | 71772.12 +/- 3631.27 |
| tg64 | 1729.85 +/- 27.90 | 1753.43 +/- 61.06 |

### Rocovite-Alpha-it-Q4_0

On the V100-SXM2 16 GB (150 W), this Gemma 4 model uses 30 layers, 128 experts and top-8 routing. The expert gate and up weights already share a tensor. The existing fused MMQ can write to scratch and copy the final GEGLU result when the output overlaps an input. For 512 tokens the grouped Q4_0 kernels keep 32-column tiles and send each expert's last 1-16 columns to a separate 16-column launch. The shared FFN uses a packed SM70 MMA kernel with gate and up in the same accumulator fragment. It writes the GEGLU result directly.

Use one of these settings before loading the model. Leave both unset for the baseline.

- `GGML_CUDA_VOLTA_Q4_GROUPED=1` enables only the expert changes.
- `GGML_CUDA_VOLTA_Q4_PACKED=1` also enables packed dense weights and shared FFN fusion.

Run in the build directory with the device selected and the model path in `MODEL`.

```sh
bin/llama-bench -m "$MODEL" -ngl 99 -p 128,512 -n 64 -b 512 -ub 512 -r 7
GGML_CUDA_DISABLE_GRAPHS=1 GGML_CUDA_GEMM_PROFILE=1 bin/llama-bench -m "$MODEL" -ngl 99 -p 128,512 -n 4 -b 512 -ub 512 -r 2 2>profile.tsv
```

| Mode | PP128 tok/s | PP512 tok/s | TG64 tok/s |
| --- | ---: | ---: | ---: |
| Baseline | 1263.21 | 2339.50 | 100.01 |
| Grouped | 1292.92 | 2384.73 | 100.17 |
| Packed including grouped | 1480.40 | 2686.13 | 105.46 |
| Packed repeat | 1555.28 | 2632.05 | 105.33 |

The profiler prints one tab-separated GEMM record per logical product on stderr. Fields after GEMM are graph number, first node index, skipped node count, node name, weight name, operation, weight type, output ne1, N, K, output ne2, output ne3 and elapsed microseconds. Count each graph and first node pair once for timing. For MUL_MAT_ID, ne1 is top-k and ne2 is the number of tokens. The measured group includes conversion and fused work. CUDA event overhead and graph settings differ from the throughput test.

In two PP512 graphs after warmup, the mean per-graph times across 29 full-length layers were 68.68 to 64.06 ms for expert gate/up, 40.06 to 36.90 ms for expert down and 17.48 to 9.62 ms for shared gate/up. Layer 29 uses one output token for the FFN.

Keep packing opt-in. On one text sample the grouped path matched baseline logits at all 255 scored positions for a 512-token prefill. Packed prefill changed the top token at 15/255 positions for 512 tokens and 59/511 for 1024 tokens. The corresponding mean KL divergences were 0.0500 and 0.1239. Packed teacher-forced decode matched all 511 positions exactly. These samples do not establish model quality.

#### Bitwise comparison with the Q4_0 MMQ baseline

Set `GGML_CUDA_VOLTA_Q4_EXACT=1` before loading the model for hybrid expert dispatch. This takes precedence over packed dense Q4 and the experimental Q4 FP16 iterator. It preserves baseline dense projections and Q8_1 activation quantization. Do not enable other precision overrides when comparing with a baseline. The original packed path is still available separately.

The exact MMA kernel takes unsigned Q4 codes and signed Q8 codes as FP16 integers. Eight SM70 m8n8k4 instructions compute each 32-element dot product. The largest possible absolute sum is 32*15*128 = 61440. All integer partial sums fit exactly in FP32. Apply the stored Q8_1 scale and sum, then accumulate with the Q4 scale in MMQ block order. The gate and up projections share a warp and use the existing GEGLU operation. The expert IDs scatter results back to the original routing slots.

- Mode 1 uses MMA for the last 1-4 columns of a 32-column expert tile, MMQ width 16 for 5-16 and MMQ width 32 for 17-32. Other tile widths keep MMQ.
- Mode 2 runs the exact MMA kernel for all supported expert tiles. This is intended for kernel evaluation. The extra conversions and scale handling made this slower on the V100.
- The dispatch covers SM70 Q4_0 with 128 experts, top-8 routing, 128, 512 or 1024 tokens, fused gate/up K=2816 N=704 and down K=704 N=2816. Local expert offsets and fused reductions keep the original backend.

Use a separate reference for each context length and execution mode. The exact check compares the bytes of every vocabulary logit at each scored position and returns failure on any change, including a signed zero change.

```sh
ctest -R '^test-volta-q4-exact$' --output-on-failure
compute-sanitizer --tool memcheck --error-exitcode 9 bin/test-volta-q4-exact
GGML_CUDA_VOLTA_Q4_EXACT=0 GGML_CUDA_VOLTA_Q4_PACKED=0 bin/test-volta-q4-raw-logits "$MODEL" "$TEXT" ref512.raw record prefill 1 512
GGML_CUDA_VOLTA_Q4_EXACT=1 bin/test-volta-q4-raw-logits "$MODEL" "$TEXT" ref512.raw exact prefill 1 512
GGML_CUDA_VOLTA_Q4_EXACT=2 bin/test-volta-q4-raw-logits "$MODEL" "$TEXT" ref512.raw exact prefill 1 512
```

Initial single-accumulator results on Rocovite-Alpha-it-Q4_0, V100-SXM2 16 GB, batch and microbatch 512. Throughput in tokens/s with profiling off.

| Mode | Repeats | PP128 | PP512 | TG64 |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 7 | 1281.25 | 2320.10 | 99.62 |
| Hybrid | 7 | 1299.49 | 2294.16 | 100.19 |
| All eligible expert tiles on MMA | 3 | 826.18 | 1359.75 | 99.63 |

On one text sample the hybrid path matched all scored vectors byte for byte at PP128 (63), PP512 (255), PP1024 (511) and teacher-forced decode (511). Mode 2 also matched PP512. The PP512 hybrid trace included 29 fused gate/up MMA launches and 29 down MMA launches. The direct test covers both kernels for tile lengths 0 through 32. These checks cover the tested device, model and inputs only.

#### Paired Q4_0 expert MMA

The gate/up kernel loads four consecutive Q4_0 blocks into registers with nine 64-bit loads. The down kernel reads two blocks at a time because K=704 has 22 blocks per row. Each pair uses two independent FP32 MMA fragments for integer dot products. Schedule the even block's scale correction while completing the odd block's HMMA chain. Each block retains its own Q4_0 scale, Q8_1 scale and sum. Applying a common scale after adding two raw dot products would change the result.

A preparation kernel converts each active tile's Q8_1 codes to FP16 integers once. Output column groups reuse those fragments. Workspace is 2*K*tile_count*tile_width bytes with width rounded up to eight. At PP512 the gate/up workspace is 5.5 MiB in hybrid mode and 44 MiB for all expert tiles. These timings use the original GGUF weight layout for decode.

Rocovite-Alpha-it-Q4_0 on Tesla V100-SXM2 16 GB with the same device and precision settings for each run. Run from the build directory with MODEL set to the GGUF file.

```sh
for mode in 0 1 2; do
    GGML_CUDA_VOLTA_Q4_EXACT=$mode GGML_CUDA_VOLTA_Q4_EXPERT_LAYOUT=0 bin/llama-bench -m "$MODEL" -ngl 99 -p 128,512 -n 64 -b 512 -ub 512 -r 7
done
```

The isolated comparison uses CUDA events with seven alternating rounds after warmup. Each sample is the mean of 15 calls. Report the median across rounds. The same synthetic inputs and routing slots are used for both implementations. The four-row case has 16 active expert tiles out of 128. The 32-row case has 128 active tiles out of 256. Timings include preparation of the FP16 fragments and exclude routing and initial Q8_1 quantization.

| Expert projection | Rows | Single accumulator (us) | Paired (us) |
| --- | ---: | ---: | ---: |
| Gate/up | 4 | 196.75 | 167.60 |
| Down | 4 | 96.67 | 83.83 |
| Gate/up | 32 | 5050.10 | 2187.40 |
| Down | 32 | 2218.80 | 1362.13 |

| Mode | PP128 tok/s | PP512 tok/s | TG64 tok/s |
| --- | ---: | ---: | ---: |
| Baseline | 1285.64 | 2267.67 | 100.03 |
| Hybrid | 1265.89 | 2346.32 | 100.07 |
| All eligible expert tiles on MMA | 1306.53 | 2150.31 | 100.26 |

The two MMA modes matched all baseline logit bytes on one text sample for PP128, PP512 and PP1024 (63, 255 and 511 scored positions). Hybrid also matched all 511 teacher-forced decode positions. The new direct test checks the two expert kernels against DP4A with two independent tiles, nonzero offsets and tail lengths from 0 to 32. The hybrid PP512 improvement is specific to this run. PP128 and TG64 differences are within run-to-run variation.

#### In-place Q4_0 expert layout on SM70

In exact modes 1 and 2, the CUDA backend reorders eligible expert weights when the upload finishes. Set `GGML_CUDA_VOLTA_Q4_EXPERT_LAYOUT=0` before model loading to compare with the original storage layout. Set `GGML_CUDA_VOLTA_Q4_TRACE=1` to log pack and restore operations.

This applies to contiguous unmanaged CUDA weights with 128 experts, K=2816 and N=1408 (combined gate/up) or K=704 and N=2816 (down). Dense weights keep their exact-mode dispatch. The GGUF file is unchanged. Each warp reads 32 Q4_0 blocks, synchronizes, then writes 512 bytes of quants and 64 bytes of scales in the original 576 bytes. Group boundaries can cross matrix rows. The gate/up split and each expert start at group boundaries.

The MMA, grouped MMQ, single-token and multi-token MMVQ, and fused expert reduction kernels can all read the same allocation. Raw transfers restore the GGUF byte order and reapply the layout for a previously packed expert tensor. Unsupported graph consumers, including incompatible views, restore the original layout before execution. Layout changes invalidate captured CUDA graphs.

To compare layouts, select the V100 and run in the build directory with MODEL set to Rocovite-Alpha-it-Q4_0.gguf.

```sh
for mode in 1 2; do
    for layout in 0 1; do
        GGML_CUDA_VOLTA_Q4_EXACT=$mode GGML_CUDA_VOLTA_Q4_EXPERT_LAYOUT=$layout GGML_CUDA_VOLTA_Q4_TRACE=1 bin/llama-bench -m "$MODEL" -ngl 99 -p 128,512 -n 64 -b 512 -ub 512 -r 7
    done
done
```

V100-SXM2 16 GB, 150 W. Each row is one seven-repeat run with the same build. Packing is part of upload and excluded from throughput.

| Mode | Layout | PP128 tok/s | PP512 tok/s | TG64 tok/s |
| --- | --- | ---: | ---: | ---: |
| Hybrid | Original | 1244.86 | 2312.65 | 99.87 |
| Hybrid | Reordered | 1268.72 | 2322.51 | 100.20 |
| All eligible MMA | Original | 1226.62 | 2148.26 | 99.62 |
| All eligible MMA | Reordered | 1166.90 | 2150.65 | 99.92 |

With reordering enabled each benchmark logged 60 unique conversions and zero restores across prefill and decode. Model buffers were 13646.11 MiB with either layout. On one text sample, raw logits matched the saved baseline byte for byte at PP512 (hybrid, 255 positions), PP1024 (all eligible MMA, 511 positions) and teacher-forced decode (hybrid, 511 positions).

A separate 21-repeat PP128 run with mode 2 and generation disabled measured 1272.13 +/- 72.24 tok/s with original storage and 1198.63 +/- 39.60 tok/s with reordered storage. The seven-repeat results do not establish a consistent throughput gain.

### FP4 and FP8

The [direct-weight eligibility rules](CUDA-VOLTA-NVFP4.md) still apply. Request Q4 on source 1 or use `GGML_CUDA_NVFP4_VOLTA=1` for unspecified precision. For model inference with Volta Q4 enabled, leave `GGML_CUDA_VOLTA_FP4` unset. The default converts eligible weights to Native Prefold in their GGML allocations on upload. The selector changes the implementation within Q4 and preserves the existing activation precision policy. In a separate Lumen check, switching from unspecified precision without Q4 opt-in to Q4 changed 51 of 511 prefill top-1 tokens. These precision choices are not interchangeable.

| Value | Dense behavior |
|---|---|
| unset | Native GEMV and small GEMM, CUTLASS at M >= 512 when `GGML_CUDA_NVFP4_VOLTA=1`. With explicit per-op Q4 alone the backend packs on demand because the precision is unknown at upload. |
| 0 | Original direct-weight kernels |
| auto | Warp8 for M and N multiples of 128, padded K-major otherwise |
| cache | Force native storage including explicit per-op Q4, CUTLASS at M >= 128 |
| r2p | Compact K-major with independent template masks for A and B. Only A needs masking for aligned N |

The CUTLASS route requires M and N at least 128, K divisible by 64, N divisible by 4, a 16-byte aligned output and valid launch bounds. Smaller matrices, odd N and expert routing retain the existing small, Split-K and grouped kernels. Expert data stays in GGML format. R2P can be selected explicitly to avoid padding. No new grouped CUTLASS kernel is enabled.

## Representation and lifetime

GGML stores four unsigned E4M3 bytes and 32 packed E2M1 bytes per 64 values. Each internal operand has K/8 planes of 32-bit words and K/16 planes of prefolded bytes. The bit embedding combines BREV and PRMT with packed half multiplication before the FP32-accumulating Volta MMA. The scale byte encodes the half bits of E4M3 times 128 shifted right seven bits. Raw 0x7f maps to zero before masking the high bit. The eight subnormal/zero entries have explicit encodings. The output operator applies the factor 128, per-row activation gain and optional scalar weight factor in the direct kernel's order.

K-major planes span physical rows. Warp8 groups eight rows before advancing through planes. At upload, aligned N selects Warp8 and other eligible N selects padded K-major. M tails use zero-padded activations in the same layout as the weights. Lookup verifies the dimensions and layout before reuse. Activation packing combines quantization, bit embedding, scale folding, layout writes and zero extension after the row maximum reduction. The padded weight packer writes zero words and scales outside N. The output iterator predicates logical M and N directly. No global FP16 expansion or crop pass is used.

For physical sizes MP and NP the two packed operands consume `9*(MP+NP)*K/16` bytes. Padding costs `9*(MP-M+NP-N)*K/16` bytes, including 292608 bytes at 2049 x 4096 x 4096. Each representation costs 4.5 bits/value before padding. The CUDA allocation includes any extra rows. A full upload uses a temporary conversion allocation for one matrix and an invalid-scale flag. The backend frees it before returning. Only dimensions and addresses remain in the buffer metadata. Noncanonical scale bytes (127 through 255) would lose information during folding, so the backend leaves the whole tensor in GGML format. The same fallback applies if conversion scratch is unavailable at upload.

Single-token MMVQ uses the original Q8_1 activation quantizer. Eight adjacent Warp8 rows share a 32-byte sector. BREV exposes the second four codes and PRMT selects signed E2M1 bytes in half units from register constants. DP4A accumulates integer products per 16 values. The scale is the embedded half times 2^-8 to compensate for the fold and doubled E2M1 values. The kernel preserves the four SM70 partial sums, warp reduction order, scalar gains, bias and GLU. Explicit Q4 uses the original split count and MMA order with native word loads, packed HMUL2 and FP32 accumulation.

Raw readback, partial modification and unsupported graph consumers restore GGML bytes in the same allocation using temporary device scratch. The tensor stays in GGML layout until a subsequent complete upload. Backend copies involving native storage use the generic tensor transfer path. Layout changes invalidate captured graph properties before reuse. Use backend APIs for access, or select mode 0 for direct access to raw device storage. Grouped MoE weights retain their original format.

## Reproduction

The scripts select only GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92. They do not set clocks or power limits. Run from the repository root. The validation script creates a separate results directory and uses about 1 GiB for the optional raw reference logits. The fixture script creates a separate file using local weights and the GGML reference quantizer.

```sh
CUTLASS="$HOME/volta-fp8/cutlass-3.5.1" tests/validate-volta-lowp.sh
PYTHONPATH=gguf-py python3 tests/volta-lumen-fixture.py /mnt/data/AIKAR/Lumen-2.6-Flare/Lumen-2.6-Flare-it-fixed-mxfp4.gguf build-volta-fp8/lumen.gguf build-volta-fp8/bin/libggml-base.so
SKIP_BUILD=1 MODEL=build-volta-fp8/lumen.gguf tests/validate-volta-lowp.sh
tests/trace-volta-lowp.sh
tests/replay-volta-fp4.sh
```

The trace script uses nvprof on CUDA 12.4. Replay uses the newest local experiment binaries under `~/volta-fp4/fp8-backport`. For NCU with authorized counter access set `NCU=1` for validation and run `tests/profile-volta-fp8.sh`. Keep results from profiled runs separate from wall times.

## V100-SXM2-16GB results

Measured on SM70 with CUDA 12.4.131 and driver 580.196.07 at the existing 150 W limit. Clocks were unlocked. These are single-device measurements.

### Native Prefold GEMV and small GEMM

The comparison used the library at 8a200d2be with its persistent mirror and the native implementation. Both used `GGML_CUDA_NVFP4_VOLTA=1` with the implementation selector unset. Run `llama-bench -m "$MODEL" -ngl 99 -p 64,512,1024 -n 64 -r 5 -o jsonl` on the mixed Lumen fixture below. Throughput includes inference dispatch and quantization. It excludes loading.

| Workload | Mirror tokens/s | Native tokens/s |
|---|---:|---:|
| pp64 | 3974 +/- 658 | 4212 +/- 813 |
| pp512 | 11607 +/- 552 | 12020 +/- 577 |
| pp1024 | 12155 +/- 524 | 12205 +/- 510 |
| tg64 | 119.69 +/- 0.56 | 123.90 +/- 0.37 |

The tg64 gain was 3.5%. Prefill differences were within run variation. Device-wide memory during decode settled at 2860 and 1682 MiB respectively. Sampled maxima over the benchmark were 3388 and 2210 MiB. The 150 ms sampling interval can miss short allocations.

The median of three GGML graph benchmarks follows in microseconds per call, with six warmups and 30 timed iterations per run. Use `test-volta-nvfp4 --bench-gemv 1 N K` for Q8_1 activations or `--bench-backend M N K` for Q4. The isolated long, narrow GEMV regressed even after specializing K and increasing the CTA to 512 threads. The model aggregate includes gated and ungated calls.

| Activation | M | N | K | Mirror us | Native us |
|---|---:|---:|---:|---:|---:|
| Q8_1 | 1 | 12288 | 1536 | 43.7 | 36.2 |
| Q8_1 | 1 | 1536 | 6144 | 20.5 | 23.6 |
| Q8_1 | 1 | 4096 | 4096 | 32.0 | 31.8 |
| Q4 | 1 | 4096 | 4096 | 61.1 | 46.5 |
| Q4 | 7 | 4096 | 4096 | 64.1 | 50.1 |
| Q4 | 32 | 4096 | 4096 | 85.2 | 63.4 |
| Q4 | 64 | 4096 | 4096 | 101.6 | 89.9 |
| Q4 | 128 | 4096 | 4096 | 194.1 | 168.7 |

Nsight Systems CUDA tracing of tg16 with one repetition recorded 240 NVFP4 GEMV launches in each trace, totaling 4.272 ms and 3.309 ms. Maximum registers per thread across these kernels fell from 105 to 56. Both traces had 315 upload repacks. Repack kernel time rose from 14.603 to 15.729 ms, excluding allocation, copies and synchronization. The native trace had no reverse conversions. The ungated Warp8 short-row SASS has 16 BREV, 160 PRMT, 32 IDP.4A and no LDL or STL instructions. NCU returned ERR_NVGPUCTRPERM. No hardware counter estimates are inferred from these timings.

The 511 scored Lumen positions in each of prefill and decode matched the saved baseline with zero maximum logit difference, KLD 0, cosine 1, zero top-1 flips and zero changed vectors. The five FP4 modes passed the backend suite. Native memcheck reported zero errors. The GEMV readback test covers K of 64, 192, 1536, 4096 and 6144 at N of 128 and 132. It compares the graph output to the same graph after restoration and checks the original weight bytes. The trace script verifies one upload and 36 native GEMV calls for each storage layout.

### Upload-time mirror verification at 8a200d2be

With `GGML_CUDA_NVFP4_VOLTA=1` and the kernel selector unset, nvprof recorded one repack and 36 CUTLASS launches per graph benchmark at M=2049, K=4096 and N=4096 or 4100. Simulating 512 MiB free through a process-local cudaMemGetInfo test double at N=4096 yielded zero repacks and 36 direct launches. The backend suite and Compute Sanitizer memcheck passed on the default. Comparing the saved Lumen raw logits against the direct Q4 reference with `cmp` gave identical bytes for both prefill and decode.

Five llama-bench repetitions on the same Lumen fixture gave 12029 vs 10546 tokens/s for pp512, 12325 vs 10887 for pp1024 and 119.94 vs 119.80 for tg32 (default vs direct Q4). These timings exclude model loading.

### Dense GGML and kernel timings

The following tables capture the original integration at 014a7753a. That version repacked M-tail weights into temporary K-major storage even in cache mode. The current default reuses the uploaded layout across prompt lengths.

F32 inputs and a scalar weight scale. Graph time includes dispatch, activation quantization, any per-call weight repack and synchronization, averaged over 30 calls after six warmups. The upload column is one host-to-device weight write including any mirror creation. Extra VRAM is the device free-memory change from before upload to after warmup, including pool granularity.

| M x N x K | Mode | Upload ms | Graph ms | Effective TFLOPS | Extra MiB |
|---|---|---:|---:|---:|---:|
| 2048 x 4096 x 4096 | 0 | 1.121 | 1.8832 | 36.492 | 8 |
| same | auto | 1.130 | 1.5080 | 45.571 | 16 |
| same | cache | 4.810 | 1.3588 | 50.575 | 18 |
| 2049 x 4096 x 4096 | 0 | 1.117 | 1.8823 | 36.527 | 8 |
| same | auto | 1.457 | 1.6404 | 41.911 | 16 |
| same | cache | 3.006 | 1.6413 | 41.889 | 26 |
| 2049 x 4100 x 4096 | 0 | 1.079 | 1.9715 | 34.907 | 8 |
| same | auto | 1.158 | 1.6507 | 41.691 | 18 |

GPU trace medians exclude preprocessing and dispatch. Each entry is the median of five runs dropping six warmups per run, with 30 timed kernels for FP4 or 50 for FP8.

| GGML kernel | M | N and K | TFLOPS |
|---|---:|---:|---:|
| Warp8 | 2048 | 4096 | 59.565 |
| Padded | 2049 | 4096 | 53.197 |
| R2P M-tail | 2049 | 4096 | 47.096 |
| W8A8 | 2048 | 4096 | 62.837 |
| W8A16 | 2048 | 4096 | 61.459 |

The archived FP8 kernel medians were 62.811 and 61.496. The observed changes are under 0.1% each. FP8 whole-graph results for F32 activations were 49.660 and 47.919 effective TFLOPS. The separate 4-expert 129 x 260 x 192 checks had matched-operand relative L2 errors of 1.34e-7 and 3.66e-7 respectively.

Standalone scaled runs at 2048 x 4096 x 4096 with 30 repetitions gave Warp8 60.177, split-prefetch aligned 57.525, split-prefetch R2P 48.104 and the 128 x 64 CTA 53.531 TFLOPS. The runs used warp8_prefold.d0SANt, split_prefetch.VAcoNJ/0-2 and tile_occupancy.CkP29p/A. No diagnostic or noscale numbers are included.

### Seven independent tail comparisons

K was 4096. These are whole-graph times from replay with temporary repacking. The tested shapes were selected for this integration. The earlier 1.2541x kernel-only maximum is a separate measurement.

| M | N | Padded ms | R2P ms |
|---:|---:|---:|---:|
| 513 | 4096 | 0.5376 | 0.5786 |
| 1025 | 4096 | 0.9080 | 0.9873 |
| 1537 | 4096 | 1.2735 | 1.3931 |
| 2049 | 4096 | 1.6411 | 1.8076 |
| 2049 | 4100 | 1.6518 | 1.8442 |
| 3073 | 4096 | 2.0681 | 2.2848 |
| 4095 | 4092 | 2.8223 | 3.1566 |

### Lumen inference and accuracy

The local Lumen 2.6 Flare IT fixed MXFP4 GGUF was converted into a mixed evaluation copy. The fixture dequantizes eligible 2D MXFP4 block matrices and requantizes them using GGML NVFP4 with external scale 1. Embeddings and other tensors keep their original representations. A second conversion produced a byte-identical file. All comparisons use this same converted checkpoint. These results do not measure quality loss from the conversion itself.

Mean tokens/s and sample standard deviation over three llama-bench repetitions with 99 GPU layers follow. Model loading is excluded.

| Workload | Direct | Temporary repack | Warp8 cache |
|---|---:|---:|---:|
| pp512 | 10561 +/- 636 | 10570 +/- 885 | 11880 +/- 1139 |
| pp1024 | 10907 +/- 408 | 10877 +/- 608 | 12286 +/- 733 |
| tg32 | 119.99 +/- 0.92 | 119.24 +/- 0.88 | 119.77 +/- 0.76 |

Cache prefill means were 12.5% and 12.6% higher than direct. Decode uses the existing path and the differences fall within run variation. With repeated repacking, the model prefill means stayed close to direct. In a separate pp1024/tg64 run, device-wide memory samples during decode settled at 1682 MiB direct and 2860 MiB cached. The difference was 1178 MiB. A CUDA-only Nsight Systems pp512 trace showed 315 weight repacks (14.607 ms GPU time) before the first GEMM. The trace contained 135 CUTLASS calls (16.925 ms), 135 activation packs (3.231 ms) and 135 row reductions (1.151 ms). These totals include warmup.

The raw-logit test used the first 1024 tokens of README.md, token hash 3020910536955784138, scoring positions 512 through 1022 against the direct path. Decode was teacher forced. Each comparison had 511 positions with zero top-1 token flips and zero changed logit vectors across the full vocabulary. The latter also rules out any ranking flips on these inputs.

| Cached vs direct | Mean KLD | Mean cosine | Maximum absolute difference | PPL |
|---|---:|---:|---:|---:|
| Prefill | 0 | 1 | 0 | 18.231101 |
| Decode | 0 | 1 | 0 | 16.230724 |

The four GGML FP4 modes passed the backend suite, including F16 and F32, dynamic and calibrated gains, scale-code coverage, zero, subnormal and extreme values, graph replay, readback after partial writes and memset, and expert routing with skew and skipped slots. FP8 exact tests covered all 256 byte values with zero matched-reference error in both modes. The standalone r2p_specialized.JZG1mA binaries passed 40/40 archived shapes. The padded_aligned.itBfWZ binary passed 24/24 replay cases. Compute Sanitizer memcheck reported zero errors for cache and R2P. Initcheck reported zero errors for the 2049 x 4100 x 4096 padded graph.

### SASS and profiling limits

The integrated SM70 object had zero ptxas spill loads/stores for all four variants. Static counts from cuobjdump per function were 16 BREV, 33 PRMT, 64 HMUL2, 512 HMMA and zero LDL/STL. The register counts were 228 Warp8, 225 padded, 218 M-tail and 221 general. R2P instruction counts were respectively 0, 0, 2 and 4. The physical stride removes row masking from the padded mainloop. The final store still uses logical bounds.

NCU 2024.1.1 refused fresh counter collection with ERR_NVGPUCTRPERM. No system settings were changed. The following numbers come only from archived reports in ~/volta-fp4/fp8-backport/prefold_results.H0r2BT at M=2048. K-major recorded 1.17 ms, 77.63% SM throughput, 5.30% DRAM throughput and 225 registers. R2P recorded 1.40 ms, 64.42% SM throughput, 4.40% DRAM throughput and 221 registers. Both had low DRAM throughput and the masked run showed lower SM utilization. This is consistent with the measured benefit of removing masks but does not isolate their cost. The separate ~/volta-fp8/llama_compare/memory_profile/ours_m2048.ncu-rep recorded 220 registers and 12.04% achieved occupancy for an earlier FP8 kernel. A new counter comparison requires counter access.

The test scope was one SM70 device and one mixed Lumen checkpoint. The reference performance maxima are not guarantees for other clocks, model layouts or GPUs.
