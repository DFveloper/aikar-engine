# NVFP4 backward structural controls on V100

This study follows [input-layout.md](input-layout.md). It tests arithmetic throughput, decoder issue cost and shared-memory staging separately before attempting another production K-loop rewrite. The production kernel is unchanged in this pass. The reproducible diagnostic is [structural.cu](structural.cu), compiled for SM70 with CUDA 12.9.2. Measurements use the same Tesla V100-SXM2-16GB as the selected real training launch and system Nsight Compute 2024.1.1.

## Fresh measurement after padding removal

The rebuilt default was profiled during actual Gemma training using the existing 256-token benchmark, seed 42. The selected launch has grid 11x192, 128 threads per CTA, columns 704 and reduction length 2816. This is the aligned N=32 path, not the 107-token first call.

| Metric | Previous padding sample | Fresh default |
| --- | ---: | ---: |
| Duration | 401.66 us | 408.70 us |
| SM SOL | 44.72% | 43.83% |
| Tensor activity, elapsed cycles | 29.37% | 28.79% |
| DRAM SOL | 42.16% | 37.20% |
| Eligible warps/scheduler/active cycle | 1.118 | 1.116 |
| Issue utilization | 47.03% | 46.96% |
| Short Scoreboard | 8.11% | 7.99% |
| Long Scoreboard | 8.55% | 8.35% |
| Barrier | 19.55% | 19.59% |
| MIO Throttle | 21.62% | 21.32% |

The new run again executes 86,008,274 warp instructions with 79 registers/thread and 80,256 excessive shared wavefronts. Bank-conflict removal persists, but the leading MIO and K-loop barrier pressure remains. These are individual kernel-replay samples with unfixed clocks and uncontrolled caches; the timing difference is not a demonstrated regression. Stall percentages describe warp-state cycles, not shares of wall time.

## Matched work and deliberate exclusions

Each microbenchmark uses 1,254 CTAs of 128 threads, M=64, N=32, K=16 and 176 K steps. Every MMA variant executes exactly 28,250,112 HMMA instructions, matching the measured training launch. The count corresponds to 1,254 active compute CTAs in the larger training grid. It matches executed, padded arithmetic, not the useful FLOPs for partially filled expert tiles. Decoder variants execute exactly 4,414,080 HMUL2 instructions, also matching training.

The register compute control loads one prepared FP16 A/B tile per CTA into WMMA fragments before its loop and repeatedly uses these operands. Input reads and final output/checksum writes are included in kernel time. No operand loads or barriers occur in its loop. It is a throughput control, not a computation of the full real model matrix: it reuses one K tile instead of streaming distinct model weights.

The decoder controls start with packed words in registers. A deterministic integer recurrence changes the words and scale every iteration, preventing invariant decode hoisting. Decoded pairs feed checksums or volatile shared stores so the compiler cannot discard the work. The producer/sink control measures that recurrence and checksum bookkeeping separately. Consequently the decoder timing includes these synthetic costs; subtracting control time is only a diagnostic and is not an exact additive decoder latency.

The shared pipeline controls use the production A/B pitches, four independent 16x32 warp outputs, the same decoder and normalized FP16 values. B stays resident in shared memory. They omit per-K global weight/gradient reads, routing, expert metadata and output rescaling. A is decoded each iteration and passed through shared memory before MMA. All shared controls reserve 7,168 dynamic shared bytes per CTA. They establish conditional resident-input behavior, not a prediction of achievable training time.

## Warmup, timing and counters

Initial short runs stayed near 1.31 GHz. A separate tensor warmup kernel was therefore added before input initialization and validation. It runs for at least 500 ms and is excluded from timings and selected ncu launches. Warmed ncu microbenchmark clocks are approximately 1.51-1.53 GHz, close to the real training sample. Clocks remain unfixed.

Unprofiled timings below are medians of three run medians, using seeds 42, 43 and 44. Each run has three per-mode warmups and seven batches of ten CUDA-event-timed launches. These batches are not independent statistical trials. SM/Tensor columns come from a separate warmed ncu capture of invocation 5 per specialization, after validation and the three warmups. Event times printed inside ncu are contaminated by replay and are not used.

| Mode ID and measured work | CUDA-event time | SM SOL | Tensor activity | Registers |
| --- | ---: | ---: | ---: | ---: |
| 0: Register-resident HMMA | 139.67 us | 83.19% | 83.19% | 56 |
| 1: Shared operand loads, HMMA, one CTA barrier/step | 216.68 us | 55.77% | 55.77% | 39 |
| 2: Raw producer and checksum control | 35.33 us | 83.56% | 0% | 16 |
| 3: Register decoder plus producer/checksum | 87.45 us | 91.38% | 0% | 20 |
| 4: Independent register HMMA and decoder in one loop | 214.02 us | 62.47% | 54.03% | 64 |
| 5: Decoder, shared store and one CTA barrier/step | 83.56 us | 76.84% | 0% | 19 |
| 6: Dependent single-buffer pipeline, two barriers/step | 262.66 us | 53.46% | 43.95% | 54 |
| 7: Dependent double buffer with dynamic phase addresses | 300.65 us | 64.19% | 40.38% | 48 |
| 8: Dependent double buffer with fixed-address two-step loop | 238.69 us | 57.48% | 49.71% | 62 |

The fixed-address pipeline's three run medians are 235.21, 238.69 and 239.92 us. The ncu sample took 235.23 us. Higher aggregate SM SOL is not necessarily faster: dynamic-phase double buffering reports 64.19% SM SOL while performing less tensor work per unit time than the fixed-address version. Decoder-only and producer-only high SOL values are not successes for the 80% NVFP4 backward target.

An iteration sweep at K-step counts 88, 176, 352 and 704 checks whether initialization dominates. Register HMMA fits about 0.7745 us/step with a 3.35-us intercept; register decode fits 0.4817 us/step with a 2.96-us intercept; the fixed-address dependent pipeline fits 1.3174 us/step with a 1.64-us intercept. These are empirical fits, not hardware latency constants. The independent combined mode is less linear over this sweep, so it is not used to derive a fixed overhead or a universal overlap bound.

## What overlaps, and what does not

The independent register control gives the cleanest optimistic comparison. Its two separately measured components take about 139.67 and 87.45 us. Their sum is 227.12 us; the combined loop takes 214.02 us. This is about 5.8% less than the sum and remains far above the idealized 139.67-us maximum of the two component times.

That difference cannot all be attributed to execution-pipeline overlap. The separate kernels execute 65,027,556 instructions in total; the combined loop executes 61,400,988, or 5.58% fewer, because loop and setup work is shared. The measured saving is largely consistent with removing common instruction issue work. The experiment does not demonstrate that decoder work is mostly hidden behind HMMA. It also does not establish that overlap is impossible with a different schedule.

The real data-dependent path needs decode-to-shared-to-MMA handoffs. Its fixed-address resident control remains around 235-240 us, with 19.73% MIO, 22.05% barrier and 7.57% short-scoreboard stalls in the ncu sample. Global-load dependencies are almost absent. Register-resident HMMA therefore has substantial throughput that this shared pipeline does not reach, even after model streaming and routing costs are removed.

The register decoder control executes 32,849,784 instructions versus 10,769,352 in the producer/sink control. The difference, 22,080,432 instructions, measures additional decoder issue work in this synthetic compiler context. It is not a replacement for the real kernel's semantic instruction classification. Decoder-only math-pipeline pressure and combined issue work matter even though decoded inputs use much less global memory than expanded FP16 weights.

## K-loop redesign decision

The hardware does not have a universal 55-60% ceiling for this arithmetic: register-resident HMMA exceeds 80% Tensor/SM activity. The present shared staging path does produce a roughly 57.5% SM sample under optimistic resident-input conditions. This supports treating shared handoffs and combined issue cost as structural constraints, but one implementation and a finite set of controls cannot prove a hard upper bound.

The tested K-loop alternative does not justify replacing production. Dynamic phase addressing reduces barrier count but raises instructions from 64,862,036 to 89,806,632 versus the fixed-address two-step loop, and is slower. The single-buffer path is also slower. Production already uses the fixed-address two-step approach that wins these resident controls. No faster replacement data flow has been demonstrated with actual model inputs.

Accordingly, no production K-loop rewrite is enabled. A future design should first demonstrate cheaper operand production and consumption while preserving packed-input coalescing and avoiding expanded-weight traffic. Direct fragment consumption or another producer/consumer assignment needs its own matched prototype; the previous independent-warp experiment already showed that removing barriers while duplicating traffic can lose badly. The resident pipeline's gap from 408.70 us is not all removable overhead: these controls deliberately remove necessary model traffic, gradient loads and route/address work.

## Verification and reproducibility

The final benchmark checks all 4,096 scale/code pairs against an independent CPU calculation, including signed-zero bits. Decoder checksum modes compare the first CTA bit for bit. MMA modes compare all 2,048 outputs of the first CTA against a CPU reference; the tolerance is `0.002 + 0.002*abs(reference)` because accumulation order differs. Maximum observed error across the three seeds at 176 steps is about 0.002747 for repeated-tile HMMA and 0.00003052 for the changing-input dependent pipelines. Seeds 42-44 pass. The 88/176/352/704 sweeps pass, as do fixed-address tail cases at 1, 2, 3, 175 and 177 steps.

Racecheck and synccheck run all nine modes with five CTAs and five K steps, reporting zero hazards/errors/warnings. These are finite checks, not proofs for every argument. Resource inspection reports zero stack/local spill storage, and no LDL/STL spill instructions appear. Dynamic instruction counts verify that the intended work survives compilation: register compute has no LDS or loop barriers, shared compute executes 7,062,528 LDS instructions, and all MMA controls retain the exact 28,250,112 HMMA count.

```sh
nvcc -arch=sm_70 -O3 -use_fast_math -lineinfo \
    benches/bada-e2e/structural.cu -o /tmp/structural

# Arguments: mode (-1 for all), CTAs, K steps, seed, batches, launches/batch, warmup ms.
CUDA_VISIBLE_DEVICES=V100_UUID /tmp/structural -1 1254 176 42 7 10 500

CUDA_VISIBLE_DEVICES=V100_UUID /usr/bin/ncu \
    --clock-control none --cache-control none \
    --section SpeedOfLight --section LaunchStats --section Occupancy \
    --section SchedulerStats --section WarpStateStats \
    --section InstructionStats --section SourceCounters \
    --kernel-name-base demangled --kernel-id '::regex:structural_kernel.*:5' \
    --launch-count 9 --export RESULT --force-overwrite \
    /tmp/structural -1 1254 176 42 2 3 500
```

Use an SM70-capable nvcc and a compatible host compiler. This host also needs its existing GCC 14 compatibility flags. Run GPU measurements serially. The standalone executable rejects devices other than SM70 and bounds its dimensions and repetition counts. It is an experimental benchmark, not a new training command.

Artifacts are under `/tmp/aikar-structural`: `ncu-current.ncu-rep`, `ncu-warm.ncu-rep`, raw/source CSV exports, `counters.json`, `results.json`, `timings.csv`, warmed seed logs, iteration/tail logs, sanitizer logs, `resource-final.txt`, `structural.sass` and the compile logs. Earlier cold runs are retained but are not mixed with the warmed timing table. Production source still matches the padding-only candidate, and this pass does not claim 80% NVFP4 backward SOL or a new E2E speedup.
