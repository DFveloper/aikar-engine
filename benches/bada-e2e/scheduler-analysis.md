# NVFP4 backward scheduler and instruction analysis

Measured on 2027-01-01 with system Nsight Compute 2024.1.1 on V100, using the restored kernel and the workload in [README.md](README.md). No kernel changes were made in this pass. Both launches come from actual model training, not a standalone approximation. Kernel replay used 23 passes per launch, clocks were not fixed, and cache control was disabled. These are diagnostic samples, not statistical timing estimates.

## Scheduler and stall separation

The 107-token N=16 launch and the 256-token aligned N=32 launch must be evaluated separately. The latter has grid 11x192, four warps per CTA, and 79 registers per thread. The earlier 293/331-us first-launch experiments used older kernels and are not measurements of this 256-token launch.

| Metric | 107 tokens, N=16 | 256 tokens, N=32 |
| --- | ---: | ---: |
| Duration | 239.71 us | 416.99 us |
| Active warps/scheduler | 10.014 | 5.466 |
| Eligible warps/scheduler/active cycle | 0.699 | 1.085 |
| Issued warps/scheduler/active cycle, rounded by ncu | 0.44 | 0.46 |
| Issue slot utilization, active cycles | 43.70% | 46.04% |
| Cycles with no eligible warp | 56.30% | 53.96% |
| Short Scoreboard | 15.03% | 8.48% |
| Long Scoreboard | 57.93% | 8.37% |
| Barrier | 6.80% | 19.85% |
| MIO Throttle | 2.04% | 22.70% |
| Wait | 7.89% | 8.86% |
| Not Selected | 2.62% | 11.37% |
| Dispatch Stall | 1.47% | 6.18% |
| Math Pipe Throttle | 1.12% | 3.97% |
| SM throughput | 41.59% | 43.37% |
| Tensor pipe activity, elapsed cycles | 15.88% | 28.49% |
| DRAM throughput, ncu SOL metric | 29.11% | 40.17% |
| L1/TEX throughput, ncu SOL display | 74.31% | 91.80% |

Stall percentages are average warp-state cycles divided by total average warp cycles per issued instruction: 22.916968 for N=16 and 11.872452 for N=32. They are not percentages of kernel wall time or additive speedup estimates. Scheduler quantities use active cycles. Eligible warps is an average count; a value above one does not mean every cycle has an eligible warp. Warps can become ready in bursts and leave other cycles empty.

The dominant N=32 launch has MIO and synchronization pressure, with relatively little long-scoreboard waiting. N=16 retains a global-load latency problem. Neither should be described simply as HBM bandwidth saturation. The N=32 report's aggregate memory throughput is 86.67%, but its DRAM metric is 40.17%; the aggregate value does not establish the requested 80% HBM or SM target.

## Executed instruction mix

Counts below sum per-PC `Instructions Executed` from the ncu SASS view, counting warp instructions. They reproduce the hardware executed-instruction totals exactly: 48,036,791 for N=16 and 86,013,290 for N=32. They are not counts of source statements or static SASS sites.

| Opcode family | N=16 share | N=32 share |
| --- | ---: | ---: |
| HMMA | 19.09% | 32.84% |
| IMAD | 22.03% | 18.98% |
| IADD3 + LEA | 9.77% | 4.48% |
| LOP3 + SHF + PRMT | 15.85% | 15.16% |
| HMUL2 | 5.96% | 5.13% |
| LDS + STS | 9.72% | 11.54% |
| LDG | 4.80% | 5.15% |

Opcode families alone do not separate address calculation from unpacking: IMAD also implements shifts and scale bit construction. For the dominant N=32 two-tile loop, PCs 0x0b90 through 0x1760, the decode chains were classified separately using their operands and the source decoder. The exact PC lists are in `/tmp/aikar-scheduler/main-loop-mix.json`.

| Main-loop purpose | Static sites per iteration | Executed warp instructions | Share of whole kernel |
| --- | ---: | ---: | ---: |
| HMMA | 64 | 27,929,088 | 32.47% |
| FP4 unpack and scale/dequantization | 46 | 20,074,032 | 23.34% |
| Address, index and loop bookkeeping, including register moves | 43 | 18,764,856 | 21.82% |
| Global/shared memory instructions | 32 | 13,964,544 | 16.24% |
| Barriers, branch and NOP | 5 | 2,181,960 | 2.54% |

Each of these sites executes 436,392 times. This loop accounts for 96.40% of all executed warp instructions. Thus there are 0.719 decode instructions and 0.672 address/bookkeeping instructions per HMMA instruction in the main loop. The remaining kernel instructions belong to setup, tails and output. Instruction shares do not measure time spent in a pipeline.

## PC sampling and memory layout

For N=32, barrier samples concentrate immediately after the two loop barriers: PC 0x1170 has 1,983 samples and 0x1760 has 2,020. These represent 93.29% of barrier samples. This points to the cooperative K-loop handoffs; the output barriers removed in the earlier experiment were not the dominant sampled sites. Cross-warp input dependencies still require those handoffs.

MIO samples are distributed across shared loads, shared stores and readonly global loads. Examples include 0x1390 (`LDS.U.128`, 250 samples), 0x0f90 (`LDG`, 245), 0x1710 (`STS`, 233) and 0x0c50 (`LDG`, 212). A stall recorded on a global-load instruction does not make MIO Throttle an HBM bandwidth measurement. Source samples identify where issue waits; producer attribution still requires following dependencies.

Short-scoreboard samples concentrate at HMMA PCs 0x1350 and 0x14a0, with 765 and 441 samples, respectively. These together account for 61.37% of short-scoreboard samples and consume operands loaded from shared memory. Long-scoreboard samples include 0x0f80, an IMAD, as well as the first decode uses at 0x14c0/0x14d0. Do not assume a sampled integer instruction itself accesses HBM: register reuse and outstanding operand dependencies must also be considered.

The gradient commits at 0x1100, 0x1130, 0x1710 and 0x1720 each execute 436,392 scalar 32-bit shared stores. Each requires 872,784 shared wavefronts instead of the ideal 436,392. These four sites contribute 1,745,568 of the kernel's 1,845,888 excessive shared wavefronts, or 94.57%. The complete kernel has 28,542,503 shared wavefronts versus an ideal 26,696,615. Removing these four conflicts alone would remove 6.12% of all measured shared wavefronts, not halve kernel time.

The source explains the store conflict. With `tile_k=16`, `stride_b=24` FP16 elements and a scalar half2 store, lane `l` addresses bank `(12*floor(l/8) + l%8) % 32`, apart from a common bank offset. Lane groups cover banks 0-7, 12-19, 24-31 and 4-11. Some banks are accessed twice. A changed layout must also preserve the currently efficient WMMA operand loads; removing store conflicts can introduce load conflicts.

The two scale-byte LDGs each have 1,745,568 theoretical sectors versus an ideal 436,392. The four packed-weight word LDGs each have 3,054,744 versus an ideal 1,745,568. These are address-derived theoretical sector counts from source counters, not observed DRAM traffic or cache misses. They support investigating coalescing and load instruction count before adding more prefetch stages.

For N=16, 7,508 of 7,729 long-scoreboard samples occur at the weight decode's first SHF use (0x1080) and the gradient FMUL use (0x12a0). Its load-to-use spacing needs separate treatment from the N=32 MIO problem.

## SASS dependency and scheduling opportunities

The compiler already interleaves useful work: between HMMAs at 0x0fe0-0x1140 it schedules address carry updates, LDGs and gradient stores. Adding integer operations to this region is not a new technique by itself.

There is a larger candidate at 0x14c0-0x1650: 26 non-HMMA instructions separate HMMA STEP1 at 0x14b0 from STEP2 at 0x1660. Of these, 23 implement the next weight tile's decode and scale. That decoded tile is stored at 0x16c0, then published by the barrier at 0x1750. Its value is independent of the current accumulator results, but the allocated scratch registers overlap old matrix operands and address registers.

| Register reuse | Previous last use in this region | Constraint on moving decode earlier |
| --- | --- | --- |
| R48, overwritten by decode shift at 0x14e0 | HMMA at 0x12f0 | Keep the write after this operand read |
| R5, overwritten by scale mask at 0x14f0 | Shared address use at 0x1260 | Keep the write after this address use |
| R2, overwritten by PRMT at 0x15a0 | Shared address use at 0x1390 | Keep the write after this address use |
| R28/R29, overwritten by decode/scale | HMMA operand at 0x13d0 | Keep writes after this pair's final read |
| R30/R31, overwritten by scale | HMMA operand at 0x1410, after the later reload at 0x1280 | Keep writes after this pair's final read |

The existing accumulator pairs for the two N fragments are disjoint: R32/R34/R44/R46 and R24/R26/R20/R22, with implicit register pairs. They provide independent accumulator chains. The A/B operand dependencies and each accumulator's successive K updates still constrain reordering. A source-level experiment can move parts of decode into the later HMMAs after the last reads above, or alternate the two N-fragment MMA groups. It must check the resulting SASS, register allocation, spills and numerical output; source ordering alone does not enforce an instruction schedule.

The other apparent 72-instruction HMMA gap, 0x16e0-0x1b70, crosses a loop branch, a CTA barrier and a tail path. It is not one unconditional basic block and must not be presented as a 72-instruction bubble in every iteration.

Integer and tensor pipelines can overlap in flight, but inserted instructions still consume scheduler issue slots. Moving the same instructions does not remove their issue cost. A scheduling change can hide dependency latency; it cannot by itself remove MIO demand, duplicated loads or necessary shared-memory handoffs. Register write/read hazards, predicate lifetimes and asynchronous operand completion also require checking before adopting any lower-level schedule.

## cuBLAS control and implementation priorities

A separate cuBLAS 12.4.5 FP16 strided-batched GEMM control used M=704, K=2816, N=32, batch=128 and selected `volta_s884gemm_fp16_64x64_ldg8_nn`. The fourth call, after three warmups, took 698.72 us. It measured 0.413 eligible warps/cycle, 0.30 issued warps/cycle, 30.37% issue utilization, 39.55% tensor/SM activity and 86.50% DRAM SOL. Its stalls were Long Scoreboard 51.93%, Short Scoreboard 20.56%, MIO 4.37% and Barrier 3.41%.

cuBLAS executed 89,233,408 warp instructions, of which 71.09% were HMMA. It used 64x64 tiles, contiguous expanded FP16 weights and uniformly filled experts, executing 63,438,848 HMMAs versus our 28,250,112. The routing distribution and padded computation differ. Its higher HMMA fraction and DRAM utilization therefore do not establish a faster equivalent backward implementation. The useful contrast is its low MIO/barrier fractions and absence of on-the-fly decode, not a claim that matching its issue utilization would improve this kernel. The CUDA event mean printed by the instrumented executable includes replay overhead and is not used as a performance result.

The next N=32 implementation experiment should target input movement: reduce gradient-store wavefronts and packed-weight/scale load requests while checking that WMMA loads remain efficient. Then distribute the independent decode chain across the later MMA groups within the register last-use constraints above. Success requires lower runtime with fewer MIO waits and improved eligible-warp supply, without extra spills or expanded persistent weights. The N=16 path instead needs longer useful load-to-use spacing for both decoded weights and gathered gradients. Blindly reducing registers or removing output barriers does not address the measured leading stalls.

## Reproduction and artifacts

Artifacts are under `/tmp/aikar-scheduler`: `baseline.ncu-rep`, `baseline.txt`, `baseline-raw.csv`, `baseline-source.csv`, `analysis.json`, `analysis.txt`, `main-loop-mix.json`, `hmma-gaps.json`, and equivalent `cublas` reports. The baseline SASS and live ranges are under `/tmp/aikar-warp-sync/baseline-life`. `analyze.py` sums per-PC dynamic instruction and sample counts; the semantic loop classification additionally uses the explicit PC lists in `main-loop-mix.json`.

```sh
/usr/bin/ncu --target-processes all --clock-control none --cache-control none \
    --section SpeedOfLight --section LaunchStats --section Occupancy \
    --section SchedulerStats --section WarpStateStats \
    --section InstructionStats --section SourceCounters \
    --kernel-name-base demangled --kernel-id '::regex:mul_mat_id_back_fused.*:1' \
    --launch-count 2 --kill yes --export RESULT --force-overwrite TRAIN_SCRIPT

/usr/bin/ncu --import RESULT.ncu-rep --page raw --csv
/usr/bin/ncu --import RESULT.ncu-rep --page source --print-source sass --csv
```

The profiling run stops after the selected launches and does not export a new training checkpoint. No new speedup, accuracy or 80% backward SOL claim is made in this analysis pass.
