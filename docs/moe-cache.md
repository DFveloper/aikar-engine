# MoE cache

When the experts of MoE layers stay in host memory (`-cmoe`, `-ncmoe`, `-ot`), the MoE cache keeps the most used ones in device memory for small batches (decode, speculative decoding). Large batches still upload the experts they use.

The experts can also be in a CPU buffer that is not host memory, for example a buffer type of the application that reads them from a file on demand. The cache reads them with `ggml_backend_tensor_get`. The scheduler cannot read them, so every ubatch must go through the cache: `-ub` and `-np` of at most 32, a cache with `min(n_ubatch*n_expert_used, n_expert)` slots in each group of layers (see the log of the cache), and a cache size above 0. Otherwise, the context creation fails. The CPU does not compute a share of the misses. The CPU extra buffer types (repacked weights) cannot be read back, so their layers are not cached.

| Argument | |
|---|---|
| `--moe-cache-mib N` | cache size in MiB, split among the GPUs like the layers (default: 0, disabled) |
| `--moe-cache-host-mib N` | host RAM tier in MiB between the cache and the model files, split among the GPUs like the cache (default: 0, disabled) |
| `--moe-cache-cpu-share F` | share of the cache misses computed on the CPU from the host experts instead of uploaded, once the cache is full (default: 0) |
| `--moe-cache-fit` | pick the arguments that are not given, see [Picking the arguments](#picking-the-arguments) |

`--moe-cache-host-mib` adds an LRU tier in pinned host memory between the cache and the model files, for models that do not fit in RAM. Use it with `--moe-cache-mib` or `--moe-cache-fit`. It is allocated in chunks of up to 512 MiB, in pageable memory when pinning fails, and cut to the chunks that could be allocated. A miss of the cache that the tier holds is uploaded from it without a read of the model files. A miss of both is read from the mmap'd experts into a slot of the tier, and uploaded from there. The tier takes its RAM from the page cache: direct I/O (see below) is used when the experts do not fit in the RAM that the tier leaves. Layers whose experts are already in pinned memory (`-lm none`, `-lm mlock`, `-lm dio`) or all fit in the cache do not use the tier. Large batches (prompt processing) use the tier too: an expert that the tier has is uploaded from it, an expert that is read from the model files gets an unused slot of the tier, or else the slot of an expert that the cache also has. Large batches replace no other expert. The CPU share reads the mmap'd experts.

With the CUDA or the Vulkan backend and host experts that are loaded into pinned memory (`-lm none`, `-lm mlock`, `-lm dio`), batches of up to 8 tokens look up the cache and copy the missing experts on the device, within the graph, without a round trip to the host per layer. With a CPU share and the CUDA backend, the device picks the misses left to the CPU and passes them to the host from within the graph; the CPU computes them while the device computes the other experts. This needs all the cached layers on one device and threads (`-t`, `-tb`) that leave at least 2 CPUs free. When other programs use all the CPUs it is much slower than the lookup on the host. With a CPU share and the Vulkan backend the lookup stays on the host. This is not used with mmap'd experts, also when they are pinned in place; `LLAMA_MOE_CACHE_IN_GRAPH=0` turns it off.

The cache hits run on the device. With `--moe-cache-cpu-share F` the CPU computes a share `F` of the misses while the device computes the hits and uploads the other misses into the cache. This is faster when the CPU reads the host experts faster than the device can upload them, for example with fast RAM, a PCIe 4 link or experts that are not in pinned memory. The host experts are pinned with `-lm none`, `-lm mlock` and `-lm dio`, unless `--no-host`. With the default `-lm auto` they are mmap'd, and with CUDA on Windows the cache pins the experts it caches in place, without a second copy, up to half of the RAM minus 4 GiB (divided among the GPUs in use). `-lm mmap`, `--no-host` or `GGML_CUDA_REGISTER_HOST=0` keeps them pageable. The device uploads pinned experts at the full speed of the link, so the CPU share often does not help then. Until the cache is full every miss is uploaded, so the cache fills as fast as without the CPU share. The best share depends on the machine, the model and the cache size.

## Repeated Loop inference

Two experimental options reuse the existing cache allocation for recurrent models with more than one pass. Both are off by default.

- `LLAMA_MOE_CACHE_PREFILL=1` also looks up the recurrent core in the cache for batches larger than 32 tokens, without a CPU share. Other layers retain the existing large-batch streaming path.
- `LLAMA_MOE_CACHE_RESIDENT_CORE=1` fills complete core layers at context creation and protects their slots from eviction. Graphs read contiguous views in original expert order, without a host lookup for those layers. It reserves at least one full layer of slots per group for adaptive fills. Layers that do not fit retain the existing path. This option skips groups with device-side cache management, a nonzero CPU share, trainable expert tensors, and allocation probes.

The resident views share the existing quantized weight banks. They add no device weight allocation or dequantized copy. Original expert input and output scales remain indexed by original expert IDs. Views and protected slots live as long as the context, and initial uploads complete before graph execution. Cache hit statistics count lookups, not direct resident reads; resident startup uploads appear in the large-batch counters.

On Linux, `GGML_CUDA_REGISTER_HOST=1` can accelerate remaining mmap expert uploads using the existing host pinning support. It remains an explicit setting because some systems cannot register read-only mappings. Check the pinning log and available host RAM.

### Four-pass V100 measurement, 2026-12-13

The benchmark uses `gemma-4-26b-a4b-heretic-mixed-qat-ud-q4-k-xl.gguf` with external `Gemma-4-Loop-step012800-Adapter.gguf`, four passes, `-cmoe --moe-cache-mib 10240 -b 2048 -fa on -c 262144 -np 4`, and unified KV. The requested ubatch of 2048 was capped by the existing V100 fitter to 1024. A single sequence uses WikiText input; the other three server-equivalent sequence slots remain inactive. Generation is teacher-forced, without prompt-cache reuse. Each case has one warmup and five timed repetitions. The expert cache stays warm across requests; KV metadata is cleared between requests.

The dedicated V100-SXM2-16GB ran at the observed 997 MHz SM clock and existing 150 W power limit. Neither clock nor power limit was changed. A separate service on the other V100 was left running. These are full-model wall-clock token rates, not projection replay rates.

| Path | PP512 median / mean / sd | PP1024 median / mean / sd | PP2048 median / mean / sd | TG128 median / mean / sd |
|---|---:|---:|---:|---:|
| Original, pageable host experts | 126.62 / 126.03 / 1.60 | 223.48 / 222.32 / 2.62 | 214.04 / 209.14 / 11.81 | 26.12 / 25.99 / 0.22 |
| Original, registered host experts | 166.07 / 165.41 / 1.54 | 283.90 / 282.83 / 2.27 | 273.37 / 272.12 / 2.79 | 26.16 / 26.12 / 0.05 |
| Core prefill lookup | 440.47 / 434.54 / 13.10 | 649.31 / 642.93 / 12.04 | 609.11 / 606.52 / 7.14 | 26.22 / 26.22 / 0.01 |
| Core resident, pageable host experts | 457.32 / 455.35 / 3.10 | 669.04 / 666.88 / 4.94 | 613.55 / 612.71 / 5.35 | 26.49 / 26.45 / 0.09 |
| Core resident, registered host experts | 523.57 / 524.04 / 4.28 | 718.97 / 718.24 / 1.90 | 679.94 / 678.57 / 2.88 | 26.92 / 26.90 / 0.06 |

PP64 and PP6000 were measured in a separate five-repetition run, with the same registered-host setting for both paths:

| Path | PP64 median / mean / sd | PP6000 median / mean / sd | Sampled process peak, MiB |
|---|---:|---:|---:|
| Original | 28.06 / 27.91 / 0.33 | 248.84 / 248.84 / 0.07 | 13544 |
| Core resident | 133.17 / 132.51 / 1.50 | 552.96 / 553.05 / 0.23 | 13420 |

Both additional last-logit rows were also bit-exact against the original path. None of these results reaches 900 tokens/s.

The 18 core layers occupy 7350.76 MiB inside the unchanged 10238.10 MiB cache allocation. GPU compute reservation drops from 1246.74 MiB for the original path to 1110.61 MiB; host compute reservation stays 570.13 MiB. The resident registered-host run's observed process peak was 13542 MiB, sampled at approximately 200 ms intervals late in the run. This is a sampled peak, not an allocator high-water mark. The long-context managed KV reserves 5120 + 1000 MiB of address space and commits pages on demand; this measurement does not establish memory safety at a fully populated 262144-token context.

With resident core views, the reserved PP graph drops from 85 to 13 scheduler splits. Decode cache misses in the remaining layers increase because fully resident layers include cold experts. Accordingly, the large prefill gain does not translate into a comparable generation gain. The prefill-only option is retained as a separate experiment rather than silently changing all cache users.

Correctness compared the original path and resident-core path on all 262144 logits at three prefill endpoints and 32 teacher-forced generation steps: 9175040 finite values, bit-exact equality, maximum absolute error 0, and KLD 0. Endpoint NLL averages were 2.330348818 for the three prefill predictions and 6.169217153 for the 32 generation predictions in both paths. This short equality check is not a model-quality or perplexity evaluation. No activation format or arithmetic kernel changed. An ASan/UBSan test of the actual host LRU source preserved protected slots over 10000 alternating full-layer replacements. Existing device cache tests passed 14 cases on CUDA, including compute-sanitizer memcheck with zero errors; CPU and Vulkan skipped unsupported operations. A separate final-library run with CUDA graph debugging reported 60 completed warmups and 830 graph reuse messages, completed teacher-forced decode, and again matched all 9175040 reference logits exactly.

Build `test-loop-moe-cache` to repeat the experiment with the normal model arguments and `-f corpus.txt`. `LOOP_CACHE_CHECK=1` reduces the run to one repetition and 32 generation steps. `LOOP_CACHE_LOGITS=path` saves raw FP32 output rows and prints their target token IDs. `LOOP_CACHE_PROMPTS=64,6000` selects a subset of prompt lengths, and `LOOP_CACHE_SKIP_TG=1` omits generation. The benchmark deliberately uses unified KV and limits outputs to one per sequence, matching the server's memory setup. It is not registered as a model-free CTest.

Example, using an available GPU UUID:

```sh
CUDA_VISIBLE_DEVICES=GPU_UUID \
AIKAR_GEMMA4_LOOP_ADAPTER=/path/to/Gemma-4-Loop-step012800-Adapter.gguf \
LLAMA_MOE_CACHE_RESIDENT_CORE=1 GGML_CUDA_REGISTER_HOST=1 \
build/bin/test-loop-moe-cache -m /path/to/gemma-4-26b-a4b-heretic-mixed-qat-ud-q4-k-xl.gguf \
    -ngl 99 -cmoe --moe-cache-mib 10240 --loop-passes 4 \
    -b 2048 -ub 1024 -fa on -c 262144 -np 4 -f corpus.txt
```

## Loop Adapter training

`llama-finetune-qlion -cmoe --moe-cache-mib N` keeps the frozen experts in host memory and caches whole Loop core layers during full-sequence training. Cached layers stay resident while capacity remains; other layers stream from the host. Before graph construction, complete frozen layers are pinned in cache slots. The forward and backward graphs read contiguous resident layers directly in original expert order; other layers stream through scheduler buffers. Cache lookups cannot evict these layers during training. It does not train the cache or store optimizer residuals for frozen weights.

The cache competes with activations, gradients and streaming buffers for device memory. Measure throughput after the first updates, when the cache is warm. A larger cache can force a smaller batch and reduce throughput.

## Models larger than the RAM

When the model does not fit in RAM, the experts that are not in the page cache are read from the disk when they are uploaded. Through mmap, these reads are page faults: the upload takes them one at a time, far below the speed of the disk, and faults from more threads wait on the page cache lock of the model file.

So when the unpinned mmap'd host experts are more than 1.2 times the available memory (the smaller of the available RAM and the cgroup limit), the MoE cache reads them with direct I/O instead:

| Platform | Direct I/O | Staging buffer |
|---|---|---|
| Linux | `O_DIRECT` | pinned, 64 MiB per GPU |
| Windows | unbuffered overlapped reads | pinned, 64 MiB per GPU |
| macOS and iOS | `F_NOCACHE` | CPU buffer (unified memory), 64 MiB per GPU |

8 threads read the experts into a ring of slots, and each slot is uploaded as soon as its read is done, so the reads overlap the uploads. This applies to the cache misses and to the experts uploaded for large batches (prompt processing), and only to unpinned experts that are mmap'd (experts pinned in place upload directly from RAM).

Closer to the limit, the page cache still holds most of the experts used in decode, so mmap stays faster there. To override the choice:

- `LLAMA_MOE_CACHE_DIRECT_IO=0` keeps the reads through mmap
- `LLAMA_MOE_CACHE_DIRECT_IO=1` uses direct I/O for the unpinned experts whatever the model size

## Picking the arguments

`--moe-cache-fit` picks the arguments from the free memory and the CPUs when the model is loaded. An argument that you give is kept. The choices are logged in one block, with a command line that gives the same result.

```bash
build/bin/llama-server -m model.gguf --moe-cache-fit
```

| Argument | Choice |
|---|---|
| experts in host memory | none and no cache, when the model fits in the free device memory with the margin of `--fit-target`; all of them (as `-cmoe`) otherwise |
| `--ubatch-size`, `--batch-size` | A prompt uploads the experts that it uses once per ubatch, so a larger ubatch is faster, and its compute buffers take memory from the cache. Where the cache keeps experts in the compute buffers while only small ubatches run (CUDA and HIP, up to 31 sequences), that memory is not lost during generation: the largest of 8192, 4096, 2048 and 1024 whose larger compute buffers take at most half of the memory left for the cache, and `--batch-size` is raised to it. A given `--batch-size` is kept and limits the ubatch. On other devices: `--batch-size` (at most 2048), when they take at most a quarter; else 1024 by the same test. With a given `--moe-cache-mib`: the largest of these that leaves the margin of `--fit-target` on every device with that cache in place. The ubatch of a draft or MTP context does not grow with it, unless `--spec-draft-n-ubatch` is given: that context has no MoE cache, so it uploads no experts per ubatch, and its larger compute buffers would take memory from the cache of the main context |
| `--load-mode` | `none`, with the CUDA backend and when the host weights and 4 GiB more fit in the available RAM: the host experts are in pinned memory, which the lookup within the graph needs. `dio` when the RAM cannot hold the file in the page cache next to the pinned copy. Tensors that are read on demand (`--lazy-mode`) are not loaded and do not count. On an integrated GPU, where the experts and the cache share the RAM: `mmap`, when the host weights and 4 GiB more do not fit in the available RAM, or when loading them leaves less than 512 MiB, or less than a given `--moe-cache-mib`, for the cache |
| `--moe-cache-cpu-share` | not picked, it stays 0 unless you give it: whether the CPU helps with the misses depends on the machine. While the cache holds less than half of the host experts during generation, with the compute buffers that it uses, the log names the script below, which measures it. Not on an integrated GPU, and not when the host experts do not fit in the available RAM |
| `--threads`, `--threads-batch` | lowered to the number of CPUs minus 2, if they are higher, a `--moe-cache-cpu-share` is given and it can run within the graph |
| `--moe-cache-host-mib` | Fit picks a host tier only for unlocked mmap (including `-lm auto` when it uses mmap) on GPUs with their own memory (not on integrated GPUs or Apple Silicon) when the host weights and buffers leave less than 4 GiB free. The tier gets the RAM left after the other host weights, host buffers, a 4 GiB reserve and, in `llama-server` and `llama-cli`, the prompt cache limit (`--cache-ram`, 8 GiB by default). A given size is kept and counts against the device cache budget on an integrated GPU or Apple Silicon. The log says when the experts are pinned or the RAM is short for the tier |
| `--moe-cache-mib` | the free device memory minus the model, the context, the compute buffers and the margin of `--fit-target`. On an integrated GPU also minus the host weights and buffers, but not the experts that stay in an unlocked mapping (`mmap`), as the page cache can drop them; with the CUDA backend 4 GiB of them count, so that some RAM stays free. With several devices the cache splits its size among them like the layers, by `--tensor-split` if it is given and by their free memory otherwise: the size is the largest that leaves the margin on each of them |

The CPU share is not measured when the model is loaded: the best value is higher when the RAM is fast against the link to the device, lower when it is slow, and 0 on some machines. The script below measures it, with the lookup on the host.

Put the script in front of your server command:

```bash
python3 scripts/moe-cache-tune.py -- build/bin/llama-server -m model.gguf -cmoe -t 8 -c 32768
```

It starts the server 6 times, at two cache sizes × shares 0, 0.5 and 0.95, and times the generation of a few thousand tokens. That takes a few minutes, mostly model loading.

From these runs it fits the upload and CPU speeds of the machine, then replays the routing of all the runs through a copy of the cache logic for other sizes and shares. It prints the measured speeds, the predicted t/s and the recommended arguments: the lowest share within 5% of the fastest.

- **Server command:** keep your own arguments (`-t`, `-c`, expert placement, load mode); the speeds and the free device memory depend on them.
- **`--max-mib N`:** tunes a smaller cache than what fits on the device. The runs in `--out` are reused while the command stays the same, so trying another value is instant.
- **`--markdown`:** prints Markdown tables to paste in a PR.

## Environment variables

| Variable | Default | Effect |
|---|---|---|
| `LLAMA_MOE_CACHE_WARMUP` | on | `0`: do not fill the cache with whole layers, front to back, when the context is created |
| `LLAMA_MOE_CACHE_IN_GRAPH` | on, where it applies (see above) | `0`: look up the cache on the host for all ubatches |
| `LLAMA_MOE_CACHE_DIRECT_IO` | by the model size and the RAM that the host tier leaves, see [Models larger than the RAM](#models-larger-than-the-ram) | `0`: always read through mmap; `1`: always use direct I/O for the unpinned experts |
| `LLAMA_MOE_CACHE_TRACE` | unset | `<file>`: write the routing trace that `scripts/moe-cache-tune.py` replays; turns off the lookup within the graph |
