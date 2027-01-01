# NVFP4 backward input-layout experiments

This study follows [scheduler-analysis.md](scheduler-analysis.md). Measurements on 2027-01-01 use V100, system Nsight Compute 2024.1.1 and the same real Gemma training workload, seed and SM70 build described in [README.md](README.md). Timing samples use unfixed clocks, cache control disabled and kernel replay. The microbenchmark table is the actual first 256-token aligned N=32 training launch, grid 11x192, with columns 704 and reduction length 2816. It is not the 107-token launch.

## Default change

Only the FP16-gradient specialization changes: its B tile has leading dimension 16 FP16 elements instead of 24. The M/N/K tile sizes, cooperative load ownership, two input buffers, gradient gathering and synchronization remain the same. The source change is one `constexpr stride_b` expression. Other specializations retain their existing padding.

Each warp commits half2 values for four adjacent columns. With a 24-half pitch, bank indices are `(12*column + word) % 32`, with `column` spanning four values and `word` spanning eight values. This creates overlapping bank sets. With a 16-half pitch, the indices become `(8*column + word) % 32`, covering all 32 banks once. Measured operand loads do not acquire additional shared wavefronts. The change adds no global reads or expanded-weight buffer. The output workspace remains the allocation limit, so this is not an occupancy gain from smaller shared allocation.

## Independent layout and load controls

| Variant | Time | GPR/thread | Executed warp instructions | Excess shared wavefronts | MIO stall |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline from scheduler study | 416.99 us | 79 | 86,013,290 | 1,845,888 | 22.70% |
| Padding removal only, adopted | 401.66 us | 79 | 86,008,274 | 80,256 | 21.62% |
| Manual B-fragment load, original padding | 406.21 us | 80 | 84,842,582 | 1,845,888 | 24.14% |
| XOR swizzle, original padding | 413.50 us | 80 | 83,231,940 | 80,256 | 25.45% |
| One packed word per lane, two separated stores | 408.67 us | 80 | 84,321,050 | 5,377,152 | 24.24% |
| Aligned 64-bit weight load plus 32-bit scale load | 450.62 us | 80 | 97,582,716 | 1,845,888 | 20.22% |
| Source-level decode/MMA restructuring | 411.17 us | 79 | 86,013,290 | 1,845,888 | 23.49% |
| K=4 inline-PTX MMA restructuring | 402.78 us | 80 | 86,013,290 | 1,845,888 | 26.51% |
| Prepared FP16 weights, diagnostic only | 536.19 us | 80 | 60,108,818 | 1,845,888 | 32.16% |

All variants have zero SASS LDL/STL spill instructions. Allocated and maximum live GPR counts for baseline/padding removal are 79/75; XOR is 80/76, packed-word is 80/74, and prepared FP16 is 80/75. Static instruction counts increase from 690 to 722 for XOR, but its dynamic count decreases because the manual operand mapping also changes address code. Static sites and dynamically executed instructions must therefore be reported separately.

Padding removal reduces excessive shared wavefronts by 95.65%; total shared wavefronts decrease from 28,542,503 to 26,776,871, or 6.19%. The ideal total stays 26,696,615. Targeted gradient-store conflicts are gone; the remaining excessive wavefronts belong to other shared operations. The selected-launch time decreases by 3.68%. This does not imply a similar percentage gain for complete training.

The swizzle is a separate test that retains pitch 24. For logical half2 column C and K-word W, it uses `C1 = C ^ (W & 4)` and `W1 = W ^ (C1 & 4)`. It is bijective: `W = W1 ^ (C1 & 4)` and `C = C1 ^ (W & 4)`. Both coordinates remain in bounds. Each four-word chunk remains contiguous, allowing two 128-bit shared loads per B fragment. A small SM70 probe established the WMMA fragment mapping, and the unmodified physical layout with manual fragment loading serves as the loader control. The XOR test removes the same store conflicts as padding removal without duplicating global inputs, but its MIO fraction rises and its measured time is worse than the simpler padding control. It is not enabled.

The packed-word experiment changes each lane to decode low/high nibbles from one packed word, storing two separated four-column spans. It reduces executed LDG instructions from 4,431,537 to 3,548,721, but increases STS instructions from 2,729,991 to 3,612,807 and creates more shared conflicts. The aligned-load experiment preserves scalar loads for unaligned rows and uses `uint2` only when 8-byte alignment is satisfied. NVFP4's 36-byte block stride makes these cases coexist within a warp. Both paths execute, increasing instruction issue work despite lower MIO stall percentage. Neither is adopted.

## Prepared inputs and scheduling

The prepared-FP16 diagnostic expands the actual NVFP4 weights with the same decoder and normalization before the measured backward launch. It retains the same routing, M/N/K geometry, active-expert distribution, gradient buffer, accumulator shape and output correction. Preparation time is excluded from the reported kernel time. This is a compute-and-data-movement control, not a register-only or shared-resident HMMA throughput benchmark. The expanded buffer is temporary experimental code and is not part of the default implementation.

It executes exactly the same 28,250,112 HMMAs as baseline. Removing decode lowers total instructions by 30.12%, but time increases to 536.19 us. SM SOL is 22.36%, DRAM SOL 83.54%, and Long Scoreboard 25.45%. For this quantization format, FP16 storage is about 3.56 times the packed weight storage including scales. The measured prepared-input path therefore becomes more sensitive to memory movement. Its time is not an unconditional upper-performance bound for an NVFP4 kernel, and its DRAM utilization is not counted as the NVFP4 backward reaching 80%.

The first scheduling variant exposes two N-fragment MMAs around separate low/high-word decodes. The second replaces each K=16 WMMA with four SM70 `mma.sync.aligned.m8n8k4.col.col.f32.f16.f16.f32` operations, alternating N fragments and exposing decode between them. Both preserve the checked numerical results. SASS scheduling changes, but both still contain a 26-instruction non-HMMA region. Consequently these experiments do not establish successful dispersion of the entire decode chain. The K=4 variant's lower sampled time alone does not justify additional SM70 fragment assumptions and register pressure over the simpler padding change. No scheduling experiment is enabled by default.

Following the later B-operand reload also corrected the earlier dependency table: R30/R31's last read before overwrite is at 0x1410, not the earlier read at 0x1250. The prior scheduler report now includes this constraint. No binary instruction reordering was performed based on the old table.

## Actual training validation

All eight experimental variants and the rebuilt default passed 61/61 supported CUDA reference cases selected by the broad `type_a=(nvfp4|q4_0)` filter: 40 NVFP4 and 21 Q4_0 cases. Five pre-existing unsupported Q4_0 view cases are skipped, rather than counted as passes. No new tests were added. Padding removal also passed racecheck and synccheck on six selected cases, with zero hazards, errors or warnings. These checks cover the selected cases, not all shapes or devices.

The delayed nsys comparison uses the last three complete loss-to-loss intervals on CUDA1 in two eight-step runs. Each side has identical backward shapes, 117 N=32 backward calls, nine N=16 calls and 283 BADA calls. N=32 time decreases from 44.089296 to 42.938649 ms, or 2.61%. The unchanged N=16 group measures 2.305849 versus 2.273719 ms, illustrating the background variability. Interval wall time is 2346.859 versus 2332.912 ms; neither this small wall-time difference nor summed GPU durations establishes an E2E speedup. CUDA0 coverage is partial in these delayed captures, so the quantitative kernel comparison deliberately uses CUDA1 only.

The first legacy nsys conversion failed with an event-order error. Delaying collection to nine seconds produced readable reports. An immediate follow-on launch failed allocation while the previous run was being torn down; a separate retry completed. These failed captures are not performance samples. Successful reports, exports and logs are retained with the measurements.

An unprofiled eight-step baseline took 6.180602 s, or 331.359 input tokens/s. The candidate took 6.115338 s, or 334.896 tokens/s. The subsequent rebuilt-default run took 6.230896 s, or 328.685 tokens/s. The two padding observations straddle the baseline, so an E2E training-throughput gain is not established. All completed runs use 2,048 input tokens and 875 supervised tokens, and report loss 1.31065072. The rebuilt default passed 61/61 supported cases, completed checkpoint export and was reopened at optimizer/scheduler step 8 and epoch 1. The adopted result is a simpler input layout with lower shared-memory work and a repeated local backward improvement, not a demonstrated E2E improvement.

The padding sample has 44.72% SM SOL and 42.16% DRAM SOL, below the requested backward target. Its issue utilization is 47.03%, eligible warps/cycle 1.118, and barrier stall 19.55%. K-loop handoff pressure remains. Further load-layout or scheduling work should be judged against these counters and actual runtime, rather than the apparent success of removing nearly all excessive wavefronts alone.

## Reproduction and artifacts

`/tmp/aikar-swizzle` contains each complete experimental source, offline object and loadable CUDA library, a patch relative to this pass's baseline, ncu reports, raw/source CSV exports, per-variant summary JSON, SASS/live-range output, the fragment probe, reference and sanitizer logs, E2E logs and nsys SQLite exports. Only padding removal is in the default source. Earlier accepted changes remain intact.

```sh
CUDA_VISIBLE_DEVICES=GPU_UUID BUILD/bin/test-backend-ops test \
    -b CUDA0 -o MUL_MAT_ID_BACK -p 'type_a=(nvfp4|q4_0)'

/usr/bin/ncu --target-processes all --clock-control none --cache-control none \
    --section SpeedOfLight --section LaunchStats --section Occupancy \
    --section SchedulerStats --section WarpStateStats \
    --section InstructionStats --section SourceCounters \
    --kernel-name regex:mul_mat_id_back_fused --launch-skip 3 \
    --launch-count 1 --kill yes --export RESULT --force-overwrite TRAIN_SCRIPT
```

The temporary variant harness uses `LD_PRELOAD` to select one compiled CUDA library per process, with profiles and tests run serially on the GPUs. The prepared control requires its additional preprocessing and allocation; do not apply its patch as a production optimization. Use [run.sh](run.sh) outside profilers to complete training and checkpoint export.
