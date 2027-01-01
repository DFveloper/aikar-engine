# CTA synchronization and register lifetimes on V100

Measurements on 2027-01-01 use the model and 256-token training workload in [README.md](README.md). The build, driver, runtime, selected training parameters and synthetic dataset are unchanged. Clocks are not fixed. All kernel timings below are actual training launches collected with system Nsight Compute 2024.1.1, cache control disabled and kernel replay. Separate launches and tensor shapes must not be conflated.

The fresh baseline measured the first 107-token backward call at 240.00 us and the first 256-token N=32 call at 416.03 us. Earlier 293/331-us first-call experiments belong to older implementations. They were not 256-token measurements. The current experiment captures both first variants using demangled kernel identifiers, invocation 1 per specialization, rather than treating the first launch as representative of all backward work.

## Register lifetime evidence

`nvdisasm --print-life-ranges --life-range-mode count` was run on extracted SM70 cubins. These are compiled live-range counts, not source-variable estimates. Register allocation is from `cuobjdump --dump-resource-usage`; local-stack size and SASS LDL/STL instructions were checked separately.

| Aligned N=32 candidate | Registers/thread | Maximum live GPR | Live GPR during MMA | Stack spills |
| --- | ---: | ---: | ---: | ---: |
| Baseline, two pending tiles | 79 | 75 | 19-73 | 0 |
| One pending tile | 75 | 70 | 22-69 | 0 |
| Two serial 16-token accumulators, one pending tile | 64 | 58 | 25-57 | 0 |
| Warp output scratch, two pending tiles, capped | 72 | 68 | 25-68 | 0 |

The baseline maximum is at PC 0x0fc0, an LDG.E.U8 instruction in the prefetch region. The one-stage maximum moves to an LDS.U.64 instruction at 0x0ea0. The accumulator-split maximum is a PRMT instruction at 0x0d40. The capped output-scratch maximum is an address-carry IMAD.X at 0x1100. The source-level two-stage raw queues contain ten 32-bit words per thread (two packed-weight words, one scale word and two half2 gradient words per pending tile), in addition to sixteen accumulator words. One-stage staging removes one five-word queue. Splitting N=32 into two serial N=16 passes reduces the live accumulator footprint from sixteen to eight words, but can reread expert weights.

An independent warp-private 32x16 experiment was also compiled with prefetch depths 0, 1 and 2. All three used 64 allocated registers and had no spills. Their maximum live GPR counts were 60, 60 and 61, respectively; the MMA ranges were 39-59, 25-59 and 26-61. Thus less source-level staging did not necessarily reduce the allocation: address calculation and operand staging produced other live peaks. Only the one-stage warp-private variant was timed. The zero- and two-stage variants were offline lifetime analyses, not benchmark results.

## Ownership and synchronization

Full warp-private input tiles eliminate cross-warp shared-memory dependencies. A 16x16 tile per warp reduced the hot variant to 56 registers without spills and removed CTA barrier stalls, but damaged weight-load locality and duplicated input reads. Increasing the tile to 32x16 improved locality but still lost to cooperative loading. Both variants passed the 52-case reference comparison; the 32x16 variant also passed a one-case racecheck run with zero hazards.

Cooperative input staging has real cross-warp dependencies, so its K-loop CTA barriers cannot simply become warp barriers. The tested output-only alternative uses a narrower ownership boundary. After the final CTA synchronization, input buffer zero is released and the final MMA reads only buffer one. Four private 16x16 F32 output tiles occupy exactly the 4 KiB of buffer zero. Each warp stores and reads only its own output tile, uses warp synchronization before reuse, and writes the routed global output. This removes the two output-alias CTA barriers, while retaining K-loop synchronization. It also reduces shared allocation from 9,344 to 8,320 bytes/CTA.

The output-scratch alternative passed 52/52 reference cases. A separate six-case Compute Sanitizer racecheck reported zero hazards, errors and warnings; synccheck reported zero errors. These checks cover the selected cases, not every possible shape.

## Measured tradeoffs

| Candidate | 107-token first call | 256-token first N=32 call |
| --- | ---: | ---: |
| Fresh baseline | 240.00 us | 416.03 us |
| Independent warp tiles, 16x16 | 487.78 us | about 1.72 ms |
| Independent warp tiles, 32x16 | 338.02 us | 985.57 us |
| One-stage cooperative prefetch, warp-owned epilogue | 242.85 us | 443.68 us |
| Serial accumulator halves, 64 registers | 239.17 us | 542.37 us |
| Packed pending FP4 codes/scales | 239.94 us | 440.29 us |
| Released-buffer output tiles, 72 registers | 240.03 us | 443.58 us |
| Released-buffer output tiles, 80 registers and bounded output-loop unrolling | unchanged code path | 428.54 us |

The accumulator split increased achieved occupancy but introduced weight rereads. The register cap increased occupancy from roughly 34% to 39% in the selected call, without improving time. Neither zero CTA barrier stalls nor lower register allocation proved sufficient for a faster kernel. Static barrier instruction sites are not dynamic barrier counts; changes in loop unrolling must not be described as proportional reductions in executed synchronization.

## Additional shape and E2E controls

The wider 256-token projection (`cols=2816`, `rows=704`, 44 column blocks) was sampled separately. Its fresh baseline took 408.48 us at 79 registers and 36.55% achieved occupancy. The 72-register output-scratch candidate took 420.80 us at 42.45% occupancy. This avoids assuming that the 704-by-2816 sample represents the wider projection.

Fresh eight-step runs kept the same 2,048 input and 875 supervised tokens. The baseline took 6.092248 s (336.165 input tokens/s). Applying the 72-register output-scratch path throughout took 6.301675 s (324.993 tokens/s). A separately compiled accumulator-split candidate at 55 registers with no spills took 6.158638 s (332.541 tokens/s). The latter is a different register cap from the 64-register microbenchmark above; its microkernel time was not measured. All three reported loss 1.31065072 and completed eight updates. The restored baseline repeated at 6.224688 s (329.012 tokens/s), so its two observations span 6.092-6.225 s. The 55-register and uncapped output variants fall inside that observed spread; their small E2E differences are not established gains or regressions. The restored source matches the original snapshot exactly, passed 52/52 tests again, and exported optimizer/scheduler step 8. These are short samples with unfixed clocks, not a statistical performance estimate.

## Outcome

No candidate demonstrated a training-throughput improvement in this pass. A separate 80-register variant with compiler-unrolled output loops, different from the bounded-loop microbenchmark above, also completed eight steps and took 6.213579 s at the same loss. Lower allocation, higher occupancy and fewer CTA barriers were therefore not used as substitutes for actual runtime evidence. The original measured fast path was restored exactly; the new lifetime and synchronization evidence is retained rather than introducing a slower default path. The small sample counts do not establish a statistical regression for close E2E results, but they do not justify adopting additional code either.

The exact experimental implementations are retained as `/tmp/aikar-warp-sync/warp-output-72.patch`, `warp-independent-32x16.patch` and `accumulator-split.patch`, relative to the restored source. The output patch passes `git apply --check`. These are reviewable experiments, not enabled production paths. The complete warp-private input path removed CTA barriers but increased input traffic; the safe output-only path removed the two alias barriers but still did not improve the measured workload. Input K-loop barriers remain necessary for the retained cross-warp cooperative loads.

The backward SOL 80% target remains unmet. This pass establishes where live registers overlap, which barriers can safely be removed, and why the tested register and accumulator reductions did not deliver the requested speedup. It does not claim a new training speedup or silently change the optimizer or backward numerical rule.

## Reproduction and evidence

Temporary evidence is under `/tmp/aikar-warp-sync`: source snapshots for every experiment, Nsight Compute reports and imported text, `baseline-life`, `final-life`, `hybrid-life`, `split-life`, `all-stage-life`, `lifetime-summary.json`, `lifetime-stages.json`, reference-test logs and sanitizer logs. `ncu-baseline.ncu-rep` is the fresh baseline. `ncu-1` and `ncu-2` contain the independent-warp experiments; `ncu-hybrid-1`, `ncu-acc-split`, `ncu-packed-prefetch` and `ncu-free-plane` contain the other measured candidates.

```sh
/usr/bin/ncu --target-processes all --clock-control none --cache-control none \
    --section SpeedOfLight --section LaunchStats --section Occupancy \
    --kernel-name-base demangled \
    --kernel-id '::regex:mul_mat_id_back_fused.*:1' \
    --launch-count 2 --kill yes --export RESULT --force-overwrite TRAIN_SCRIPT

nvdisasm --print-code --print-life-ranges --life-range-mode count SM70_CUBIN

/usr/bin/compute-sanitizer --tool racecheck --error-exitcode 9 \
    BUILD/bin/test-backend-ops test -b CUDA0 -o MUL_MAT_ID_BACK \
    -p 'type_a=nvfp4.*(n_mats=128.*m=64.*n=256|n_mats=37.*m=64.*n=512)'
```

Use an SM70 build and select a V100 with CUDA_VISIBLE_DEVICES. The profiling command terminates after the selected calls and does not produce a completed training checkpoint. Use the benchmark script outside ncu for E2E timing and checkpoint export. No new accuracy, long-training convergence or 80% backward SOL claim follows from these experiments.
