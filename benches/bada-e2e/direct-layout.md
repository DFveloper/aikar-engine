# Register-direct NVFP4 backward experiments

This study follows [structural.md](structural.md). Its success criteria are actual training time and reduced kernel time at the same executed HMMA work. SM SOL, Tensor activity, MIO and barrier counters are diagnostics. The production source remains at the accepted padding-only version; the new path is a separately built, opt-in research library.

## Layout and arithmetic

The SM70 A-fragment mapping was verified with a CUDA probe. An A fragment contains four contiguous M values from each of four K rows. Lane bit 3 duplicates another lane's operands. The first packed representation rearranges a 16x16 weight tile into two 16-word code planes and four words of raw scale bytes: 144 bytes for 256 values, the same size as canonical NVFP4 including scales.

The representation reuses the code-bit convention of `pack_code` and `decode_fold` in `ggml/src/ggml-cuda/volta-nvfp4.cu`, applied to the transposed A-tile consumption order. The backward normalization remains E2M1 times E4M3 divided by 256. The decoder populates WMMA operand registers directly. No A tile passes through shared memory inside the K loop.

A second representation folds each scale into a positive FP16 value during packing. A tile uses 40 words, or 160 bytes: 5 bits/value including folded scales, versus canonical 4.5 bits/value. The unused sign and low bits preserve the original scale sign bit and the special 0x7f code, allowing byte-exact reversal. Consumers mask these flags before arithmetic. This is a physical research layout, not a new GGUF quantization type or a new numerical approximation.

The gradient producer writes normalized FP16 values directly into the consumer's B-fragment plane order. It does not first create the old intermediate and then transpose it. This output pads expert tiles to 32 columns, so its temporary buffer is larger. Allocation is bounded at 128 MiB; shapes outside that bound retain the existing path.

## Real training kernel measurements

System Nsight Compute 2024.1.1 profiled the same 256-token training call on Tesla V100-SXM2-16GB: columns 704, reduction length 2816, grid 11x192 and 128 threads/CTA. Every row below executes exactly 28,250,112 HMMAs. Clocks and caches are not controlled, so these individual replay samples are not confidence intervals.

| Consumer kernel | Time | SM SOL | Tensor activity | Registers |
| --- | ---: | ---: | ---: | ---: |
| Accepted padding-only baseline | 408.70 us | 43.83% | 28.79% | 79 |
| Direct fragments from canonical GGUF layout | 869.22 us | 31.59% | 13.27% | 64 |
| Packed A, existing gradient layout | 445.25 us | 48.22% | 24.88% | 72 |
| Packed A and propagated B layout | 338.40 us | 60.35% | 35.14% | 74 |
| Decode on unique lanes, then SHFL to duplicates | 529.50 us | 51.80% | 22.73% | 70 |
| Folded-scale A and propagated B layout | 312.16 us | 55.30% | 38.50% | 77 |
| Folded-scale A/B with operand prefetch | 287.10 us | 53.04% | 41.77% | 79 |

The best sample reduces consumer time by 29.75% versus the fresh baseline. It executes 71,733,717 warp instructions versus 86,008,274. MIO falls from 21.32% to 0.006%, barrier stalls from 19.59% to 2.01%, and long-scoreboard stalls rise from 8.35% to 42.69%. The K loop has no CTA barriers or shared A/B staging; metadata setup and output still use shared memory. The rising percentage of long-scoreboard stalls does not imply more total kernel time waiting on memory.

The best kernel is retained despite lower SM SOL than the slower 338.40-us version. Its prefetch places the next packed-weight request before current arithmetic and reloads each B fragment after its last current use. This limits overlapping operand lifetimes; it uses 79 registers with zero spills. All tested consumer candidates have zero LDL/STL spill instructions.

Register-direct decoding alone is insufficient: canonical weight addressing loses badly, and packed A without a matching gradient layout is still slower than baseline. The SHFL experiment is also rejected. It computes on the unique half of lanes, then transfers eight operand words to duplicate lanes. Warp-issued decode work is not halved, and SHFL count grows from 8,448 to 7,507,368. This result does not establish that every possible shuffle-based mapping is inferior.

## Producer costs and rejected choices

The original new-layout producer uses one CTA per K16/N32 tile. A column-owned variant hoists route and scale work but scatters its output stores. A K4 producer instead retains the first producer's contiguous store pattern while processing four K tiles per CTA.

| New-layout gradient producer, same training call | Time | CTAs | Executed instructions |
| --- | ---: | ---: | ---: |
| K16/N32 tiled | 85.98 us | 33,792 | 11,045,936 |
| Column-owned K loop | 154.91 us | 1,536 | 3,392,384 |
| Four K tiles per CTA, retained store ownership | 69.12 us | 8,448 | 4,373,644 |

The column-owned version is rejected despite its lower instruction count. The address pattern gives up contiguous stores; a direct HBM sector count was not collected, so the timing is not presented as a measured traffic ratio. K4 is the producer used in the final research library.

## Conversion, storage and reuse

For a real 704x2816x128 tensor, canonical storage is 142,737,408 bytes. The equal-size packed representation has the same footprint; the folded-scale representation uses 158,597,120 bytes. Standalone ten-launch conversion means were approximately 646 us and 575 us, respectively. These are conversion samples, not exact per-layer costs throughout training. Even though the folded representation is larger, its alignment and simpler consumer arithmetic make it a useful candidate.

Packing on every call loses E2E: an eight-step baseline took 6.223938 s, while the fresh-pack/prefetch path took 6.455324 s. Both reported loss 1.31065072. A first bounded-reuse experiment took 6.276794 s for eight steps, also not an E2E gain. Short runs alone do not justify retaining a cache.

The research cache is restricted to this one-model process with known frozen NVFP4 experts. It excludes parameter tensors and views, caps storage per device, and leaves 768 MiB free before an allocation. Uncached or ineligible weights use the original consumer and gradient producer, so a memory limit does not force repeated conversion. At a 2,048-MiB cap per GPU, exploratory runs retained 25 tensors: 1,903,165,440 bytes on CUDA0 and 2,061,762,560 on CUDA1, or about 3.97 GB extra in total. Canonical weights remain allocated and unchanged; the compact layout is not an in-place replacement in this prototype.

The initial cache used cross-stream event waits and failed when existing CUDA Graph capture encountered an uncaptured dependency. The corrected path publishes only completed conversions and refuses new cache allocations during capture. The failed run is excluded from performance measurements. Once published, a frozen entry requires no external-event wait inside capture.

## Final isolated training comparison

The final K4-producer library was rebuilt using the delivered helper and patch. The same library ran both conditions: cache cap zero selects the original path; a 2,048-MiB cap enables bounded frozen-expert reuse. Four child processes ran in control/cache/cache/control order, with no overlapping GPU job, compilation or large checkpoint inspection during timed training. Checkpoint verification ran between the third and fourth processes. Each process used seed 42, eight epochs of the same eight windows, 64 updates, 16,384 input tokens and 7,000 supervised tokens.

| Run order | Training interval sum | Whole process including load/export/cleanup |
| --- | ---: | ---: |
| Control A | 45.082450 s | 67.55 s |
| Cache A | 45.206405 s | 66.84 s |
| Cache B | 44.349126 s | 65.45 s |
| Control B | 45.280814 s | 71.37 s |

Training time sums the eight end-of-epoch elapsed intervals; it includes first-use allocation, conversion and synchronization. Mean training time is 45.181632 s versus 44.777766 s, a 0.89% reduction. The ranges overlap, with only two observations per condition. This does not establish an E2E throughput improvement. Whole-process times favor the cache in these samples, but load, export and cleanup vary substantially; their difference is not attributed solely to the backward optimization. The 29.75% selected-consumer gain must not be presented as a model-wide backward or training gain.

All four runs report exactly the same eight epoch losses, ending at 1.14454886. The cached checkpoint was reopened at optimizer/scheduler step 64 and dataset epoch 8. All 55 source metadata keys are preserved. The sampled 142,737,408-byte frozen expert tensor is byte-identical to the source, while the sampled trained attention tensor differs. Tensor dimensions agree after normalizing trailing unit dimensions introduced by the existing exporter.

## Scope of compatibility

The 2027-01-01 follow-up below exposes stale cache entries when separate test cases reuse tensor/data addresses. The one-model lifetime restriction is required for correctness, not merely a missing production feature. The previous 61-case result must not be read as general cache lifetime coverage.

Codec tests restore every original byte, including all scale-byte codes and signed-zero operand bits. Every A-fragment element is also compared bitwise to the canonical-layout WMMA load. Tests include full 704x2816x128 tensors, smaller dimensions and the wider projection. The folded and nonfolded codecs both pass.

All six initial consumer variants and the K4 variant pass 61/61 supported CUDA reference cases. Five pre-existing unsupported Q4_0 view cases are skipped. Separate racecheck/synccheck runs cover six selected routed cases, including partial expert tiles and masking, and report zero errors/hazards/warnings.

The codec test also compares all three gradient producers byte for byte with padded/masked routes and strided source gradients at row counts 16, 32, 64, 704 and 2816. This covers partial K4 groups as well as the model shapes.

The actual training workload updates the same 205 shared Q4_0 tensors with BADA. NVFP4 expert weights are frozen. The prototype therefore does not measure trainable NVFP4 optimizer maintenance, and it does not introduce an NVFP4 update rule. Checkpoint export uses canonical weights rather than the cache. Reversibility is not a claim that arbitrary optimizer writes can reuse an entry without invalidation.

The cache is not integrated with general backend buffer lifetime, host writes or cross-model reload invalidation. It must not be enabled for arbitrary mutable tensors or multiple model lifetimes in one process. A production implementation needs that ownership/invalidation integration. These restrictions are why the ordinary training library is not replaced by the research library.

## Follow-up: both shapes and deeper raw prefetch, 2027-01-01

After a reset of `/tmp`, the delivered patch was rebuilt against the existing `build` directory using CUDA 12.9.2 and g++-14. The driver is now 580.196.11; runtime remains 12.4. This existing build compiles NCCL and flash attention, although the training command disables flash attention. Both sides use the same separately linked library. These samples are a new comparison, rather than repeats under the exact earlier build configuration. [direct-followup.json](direct-followup.json) preserves measured counters, executed SASS instruction counts and source hashes.

Nsight Compute collected the first two 256-token producer/consumer pairs after the initial three small-token backward calls. The first pair is `blk.28.ffn_down_exps.weight`; the second is `blk.28.ffn_up_exps.weight`. Every consumer executes exactly 28,250,112 HMMAs, verified by summing the per-PC executed SASS counts. Each shadow weight occupies 158,597,120 bytes for either shape.

| Columns x reduction | Original producer | Original consumer | K4 producer | Direct consumer | Pair time reduction |
| --- | ---: | ---: | ---: | ---: | ---: |
| 704 x 2816 | 51.616 us | 442.592 us | 66.560 us | 308.160 us | 24.18% |
| 2816 x 704 | 15.296 us | 447.680 us | 20.544 us | 335.648 us | 23.06% |

Both shapes benefit after gradient production. Net savings are 119.488 and 106.784 us per sampled call. The first is slightly better per cache byte, but these single samples do not justify excluding the second. As an illustration, replacing 25 wide entries with 25 narrow entries at these exact costs would save only 0.318 ms per step, before accounting for layer-specific routing. That is not a measured model-wide bound or an E2E improvement. The existing eligibility and memory cap are retained.

The narrow/wide direct consumers report SM SOL 54.00%/57.12%, Tensor activity 42.53%/40.84%, eligible warps per active cycle 1.335/1.331, and issue utilization per active cycle approximately 57%/58%. The corresponding controls report 44.50%/49.59% SM SOL. Derived MIO stall shares fall to 0.006%/0.039%, barrier to 2.14%/5.26%, while long-scoreboard shares are 38.04%/36.82%. Derived stall shares divide each per-issue stall ratio by the average warp latency per issue. These percentages are diagnostics; neither SM nor HBM reaches 80% for these consumers.

Two rejected candidates request the raw packed A tile two K iterations ahead, retaining both `current` and `next` raw stages. A conditional future fetch protects the tail; B-fragment requests and accumulation order remain unchanged. The second candidate relaxes the hot specialization's `__launch_bounds__` minimum from six to five blocks per SM. These are performance probes, not promoted implementations.

| Consumer variant | Narrow time | Wide time | Registers | Narrow executed instructions |
| --- | ---: | ---: | ---: | ---: |
| Retained one-tile raw prefetch | 308.160 us | 335.648 us | 79 | 71,733,717 |
| Two-tile raw prefetch, six-block constraint | 392.160 us | 407.872 us | 80 | 102,627,261 |
| Two-tile raw prefetch, five-block constraint | 423.200 us | 422.368 us | 91 | 100,420,353 |

All consumers retain the same HMMA count and have no LDL/STL spill instructions. In the narrow shape, the tight two-tile candidate increases executed IMAD from 7,080,293 to 17,533,637, LEA from 985,710 to 6,182,286 and S2R from 68,398 to 1,823,998. Its LDG count is unchanged. The relaxed version reduces S2R to 941,182 but reduces the register occupancy limit from six to five CTAs and is slower. Tail/control-flow lowering also changes, so the extra integer work is not attributed solely to register pressure. Spill absence does not establish an inexpensive register allocation. The tight candidate's SM SOL rises to 62.74%/64.39% while execution gets slower; it is rejected.

The current control passes 82/82 backend cases in one process. Enabling the research cache in that same multi-case process passes 80/82: two scaled/masked cases reuse an earlier tensor/data address and receive stale packed weights. With one fresh process per NVFP4 case, all 40/40 pass; six of these cases allocate a native shadow cache. This separates arithmetic coverage from the known ownership defect. The cache remains suitable only for the explicitly constrained frozen, single-model research run. It requires backend ownership and mutation invalidation before general use.

## Follow-up training and HBM verification, 2027-01-02

An initial follow-up sequence completed control/cache runs but was interrupted at step 54 of the second cache run. It is excluded from the final comparison. A fresh control/cache/cache/control sequence ran across midnight, using the same existing build, library and workload. The only pause between its child processes was checkpoint verification between the third and fourth runs. No GPU work, compilation or large checkpoint inspection overlapped timed children. Each child completed all 64 updates.

| Run order | Training interval sum | Whole process |
| --- | ---: | ---: |
| Control A | 49.385015 s | 85.08 s |
| Cache A | 49.601889 s | 73.56 s |
| Cache B | 48.941792 s | 72.29 s |
| Control B | 48.958771 s | 72.61 s |

Mean training time is 49.171893 s for control and 49.271841 s for cache: cache is 0.20% slower in this comparison. Ranges overlap and there are only two observations per condition. No E2E improvement is established. The long whole-process Control A includes a longer load phase; its difference is not a GPU acceleration result. The earlier 0.89% favorable mean is not reproduced as a consistent benefit, and absolute times from the two builds are not compared.

All four runs report the same eight epoch losses, ending at 1.12584574. These losses differ from the earlier temporary build, so only within-build conditions are compared. The current exporter stores model tensors in `trained.gguf` and training state in `trained.gguf.qat-state.gguf`. The cached checkpoint verifies optimizer/scheduler step 64 and dataset epoch 8 in the sidecar, all 55 source metadata keys in the model, byte-identical sampled frozen expert weights, and changed sampled trained attention weights. These checks run after the cached child exits, before the final control starts.

Both cache runs retain 24 tensors: 13 on CUDA1 and 11 on CUDA0, totaling 3,806,330,880 additional bytes. Nine are down projections and fifteen are up/gate projections. The earlier 25-entry count is from the earlier build/run, not this comparison. The cache remains opt-in and the production path is unchanged by this follow-up.

Separate one-pass NCU runs collect `dram__bytes_read.sum`, `dram__bytes_write.sum` and duration for the same two producer/consumer pairs. Units below are decimal MB. Conversion is excluded here and included in the E2E comparison.

| Columns x reduction | Control producer write | K4 producer write | Control consumer read | Direct consumer read | Control pair read+write | Direct pair read+write |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 704 x 2816 | 9.283 MB | 19.285 MB | 145.503 MB | 119.125 MB | 182.933 MB | 165.741 MB |
| 2816 x 704 | 0.471 MB | 2.936 MB | 88.866 MB | 100.943 MB | 116.679 MB | 131.300 MB |

The pair counter sums decrease by 9.40% for the narrow shape and increase by 12.53% for the wide shape. These are sums of physical counters during the selected replay launches, not total training traffic: deferred L2 writeback and traffic between replays can fall outside these intervals. They do not establish a single cause for the E2E outcome. They do show that faster register-direct consumption is not a uniform HBM saving. The padded gradient representation increases measured producer writes in both samples, and the folded-scale weight representation is 11.1% larger than canonical NVFP4. Reducing shared-memory instructions and barriers has improved the selected kernels without establishing faster training.

## Reproduction

The deliverable [patch](direct-cache.patch) contains the register-direct consumer, bounded frozen cache, original fallback and K4 gradient producer. [build-direct.py](build-direct.py) applies it to a temporary source file and reuses compile/link commands from an existing SM70 Ninja build. It does not edit the normal source or overwrite the normal CUDA library. [direct-layout.cuh](direct-layout.cuh) contains the codecs and producer variants; [direct-layout-test.cu](direct-layout-test.cu) validates byte and fragment equality.

```sh
python3 benches/bada-e2e/build-direct.py /tmp/aikar-bada-hbm-build /tmp/bada-direct

CUDA_VISIBLE_DEVICES=V100_UUID0,V100_UUID1 \
LD_PRELOAD=/tmp/bada-direct/libggml-cuda-direct.so.1.3.0 \
BADA_DIRECT_CACHE_MIB=2048 BUILD_DIR=/tmp/aikar-bada-hbm-build \
RUN_DIR=/tmp/aikar-bada-e2e benches/bada-e2e/run.sh --epochs 8
```

Use `BADA_DIRECT_CACHE_MIB=0` with the same library for its original-path control. The benchmark remains full-model forward/backward with partial Q4_0 parameter training. Conversion, cache allocation and first-use synchronization are included in the first training epoch. The original model file is not modified. Checkpoint output replaces the benchmark's prior output and needs the same approximately 22 GB of space.

If the configured compiler resolves helper programs from an incompatible toolkit, pass `--cuda-compiler /path/to/cuda-12/bin/nvcc`; the helper puts that compiler's directory first in `PATH`. `--host-compiler` selects the CUDA host compiler, and `--patch` allows a separate candidate patch. The follow-up build used:

```sh
NVCC_PREPEND_FLAGS='-allow-unsupported-compiler -isystem /home/user/volta-forever/scripts/nvcc-host' \
python3 benches/bada-e2e/build-direct.py build /tmp/aikar-direct/repro \
  --cuda-compiler vendor/volta-forever/toolkits/cuda-12.9.2/bin/nvcc \
  --host-compiler g++-14
```

The original `ncu-native-*`, `ncu-producer-fixed-*` and `ncu-producer-k4` raw reports were stored under `/tmp/aikar-direct` and are no longer available after the temporary-directory reset. Their recorded measurements remain above. Reports that profiled no kernels and the failed graph-capture run are not performance samples. Earlier long exploratory runs overlapped compilation or checkpoint inspection; only the final isolated comparison is used for the earlier final E2E result. Fresh follow-up reports are `/tmp/aikar-direct/{control,cache,raw2,raw2-r5}-shapes.ncu-rep` and `{control,cache}-hbm.ncu-rep`, with corresponding CSV/SASS exports. Final training and checkpoint verification logs are under `/tmp/aikar-direct/final`. The delivered JSON retains the new counter and training summaries independently of temporary files.
