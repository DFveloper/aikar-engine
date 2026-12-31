# BADA Gen57 productization status

## Final status

All available productization checks and bounded follow-ups are complete: exact CPU/SM70 implementation, replay parity, checkpoint tests, primary equal-step and equal-time comparisons, 600-second maximum-batch runs, the complete LR grid, isolated equal-work repeats and uniform frozen-checkpoint evaluation. No benchmark is running. The optional real-model run beyond step120 was intentionally not added; restart semantics are covered by the direct optimizer test crossing119->128 and the100000-step replays. Final results and thermal limitations are in REPORT.md and MEASURED.md. The comparison criterion remains equal optimizer steps, not wall-clock time.

## Scope and workspace

Worktree: `/home/user/feat/BADA`, branch `feat/bada-baram-draft-20261230`, base HEAD `005e372b0`. It is an aikar-engine fork. Initial user changes were already present; preserve them and the current uncommitted/untracked implementation. No git commit or push was made.

Productize the already-selected genome `4dfccdc7776d9c644eac`, generation57. No new genome search or evolutionary run is allowed. BARAM active optimizer/CLI/test paths were removed from this engine; original research logs/genomes/lineage/snapshots remain untouched.

Read `experiments/bada/README.md`, `ALGORITHM.md`, `REPORT.md`, `EQUAL_STEPS.md`, and `MEASURED.md`. The latest AGENTS instructions require SQLiteCG for call-path discovery and Aeonthic draft-only journaling. The available cached aikar index is old; confirm current edited code locally after using it.

## Implementation

- `ggml/src/ggml-opt-lowbit.h`: exact Gen57 CPU reference and packed layout; bounded block update scratch.
- `ggml/src/ggml-cuda/bada.cu`, `bada.cuh`: fused SM70 unpack/update/reconstruct/repack; no persistent full-size FP32 m/v or host state mirror.
- `ggml/src/ggml-opt.cpp`, `ggml-opt-bada.h`, `ggml/include/ggml-opt.h`: ordinary optimizer interface, device registration, state accounting and checkpoint save/load.
- Existing QAT trainer `examples/qlora_training/finetune_qat.cpp` accepts `--optimizer bada`. It uses the existing FP32 master model weights, counted separately. `bada9` is the old9bpw CPU baseline. `adamw_q8_0` is dense Q8_0 moments with an8e-6 v floor and17bpw including scales.
- `ggml/src/ggml-opt-bada9.h` preserves the old BADA formula for the required baseline; it is not BARAM.
- Existing AdamW op carries the packed formats; no new optimizer CLI binary was introduced.
- A shared matmul backward fix in `ggml/src/ggml.c` handles repeated groups along both batch dimensions. Tests in `tests/test-backend-ops/gemm.cpp` pass finite differences for third/fourth/both dimension broadcasts on CPU and CUDA. Review this shared-engine change carefully before any upstream contribution.

The exact algorithm includes Q4_0 momentum/G8 scaled FP16 statistic, prequant updates,120-step momentum-only restarts, global bias correction, stat dither stream and nonlinear reconstruction. Inactive/active coefficients are all in `results/genome.json` and the mathematical specification. Do not replace the formula with an approximation.

## Verified evidence

- Original selected singleton2160-step proxy reproduced: Step AUC0.047228887346, Match Val0.8715162785, Final Val0.8802556396. Match/Final Val are losses, not accuracies.
- Fused CUDA equals the original evaluator in weights/update and both packed state arrays through1/180/720/2160 steps for three replay seeds, and through100000 steps for two more replays. CPU reference error is around1e-7 with matching packed bytes in the recorded long replays.
- Decoder distortion versus an unquantized EMA is a different metric: about9.34%-20.17% in the recorded seed/horizon cases, despite zero evaluator parity error.
- Tail, NaN/Inf-input guard, overflow guard, restart and malformed-checkpoint tests pass. CPU and V100 lowbit/CLI tests pass. Generic checkpoint continuation crosses119->128 including restart120.
- Real-model interrupted/resumed training equals uninterrupted training byte for byte:75 model tensors and222 optimizer/master tensors.
- Two new hetero seed/data pairs and a distinct40-24-5 tanh/Student-t profile do not establish a quality advantage. Three100000-step tanh training runs remain finite but BADA final validation is worse than AdamW.
- All four final600-second-budget model/optimizer checkpoints passed CPU finiteness inspection across297 tensors each. Raw gradient NaN/Inf occurrence counters are not instrumented; finite saved state does not prove every raw gradient was finite.

Original research: `/home/user/research/bada-mixed-precision/artifacts/bada_baram_modular_20261230/`. Top-level frontiers/registry/aggregate lineage are stale and omit this candidate ID. Use `candidate_4dfccdc7776d/inspection.json`, `recorded_runs.json`, and the unchanged evaluator. Source hashes match archived snapshots. Original validation/post-selection files are empty. Preserve all historical evidence.

## Real-model findings at equal steps

Model:6,822,950 stored GGUF elements,6,822,918 trained parameters. Same initial model/data bytes, seed42, LR0.001, wd0.01, beta1=0.9, beta2=0.999, eps1e-8, clipping disabled. Context512, parallel92, accumulation5. The corrected fixed108-window validation subset is shared across work/time budgets.

At20 updates, all modes processed4,710,400 input and4,709,374 supervised tokens. NLL: AdamW3.27229087; INT8 7.02337611; BADA9 3.28224259; BADA6.5 3.37036815.

At70 updates, all modes processed16,486,400 input and16,482,936 supervised tokens. NLL: AdamW2.30725223; INT8 3.60957502; BADA9 2.43632040; BADA6.5 2.52728918. This is the primary long comparison requested by the user. Exact accuracies, training losses and all shared-step curves are in `EQUAL_STEPS.md` and `results/equal_steps.json`.

BADA packed state:5,543,736B =6.500134986bpw per trained parameter, including tensor tails. FP32 master weights:27,291,672B separately. Combined state/master backend buffer:32,852,224B including16,816B alignment. Checkpoint metadata and file padding are measured separately. The original4832-slot proxy uses3926 packed bytes,6.5bpw; per4810 true proxy parameters it is6.52973bpw, plus332B original experiment metadata.

Nominal600-second runs finished at AdamW90 steps/603.086s, INT8 90/606.250s, BADA9 75/605.278s, BADA73/603.368s. Counts strictly before600s are89/89/74/72. These are unequal-work observations and must not replace the equal70-step comparison.

**Thermal confound:** both V100s reached82-83C with active SW Thermal Slowdown. Clocks changed between sequential runs. Do not claim an optimizer-caused throughput improvement/regression from those wall times. First-pass20-step AdamW timing also briefly overlapped a small integration test; its timing/peak is excluded from performance conclusions. See thermal/concurrency audits. Overall goal of better validation + lower peak VRAM/state + higher throughput simultaneously is **not met**.

## Assets and reproducibility

Large raw logs/checkpoints: `/mnt/openwebui/AIKAR/From-scratch/artifacts/bada-gen57-production/`. Main runs include `main-equal-work-gpu1/2`, `main-equal-time-gpu1/2`, `max-batch-time-*`, `lr-grid-gpu*`, `repeat-equal-work-gpu*` and `uniform-validation/`. Per-run identity files record binary/library/source/model/data hashes and hardware; telemetry records temperature,clock,power and memory.

Binaries/builds: `/mnt/openwebui/AIKAR/From-scratch/build-bada-cuda`, `build-bada-cpu`. NVIDIA build uses CUDA12.9.2 and SM70 with contraction disabled for BADA. Engine runtime resolves CUDA12.4. CUDA13 default toolkit does not compile this SM70 target. Exact build commands are in README/build.sh; use GPU UUIDs from benchmark.py because CUDA ordinals differ from nvidia-smi order.

At finalization all benchmark/waiting processes have exited and V100 state memory is released. Root free space is about5.0GiB; training volume about98GiB. Do not delete user data or original experiments. Outputs/builds belong on the training volume. New runner guards stop below3GiB free and disable core dumps. Existing generated dumps were not arbitrarily deleted.

## Completed follow-up work

1. Maximum-batch600-second runs completed for AdamW p94, INT8 p94, BADA p95 and BADA9 p95. Sustained INT8 p95 reached16,002MiB and exceeded the shared16,000MiB cap; that failed attempt is preserved separately. All four final maximum-batch checkpoints were evaluated with the same parallel4/108-window frozen evaluation.
2. The LR grid [0.0003,0.001,0.003] completed at parallel92/accum5 with20 updates and equal tokens for all four modes. Best validation-selected LRs: AdamW0.001, BADA0.001, BADA9 0.001, INT8 0.003. Selection is on the shared validation subset, not an independent holdout.
3. The isolated20-update equal-work repeat reproduced all four first-pass NLLs exactly. Timing remained confounded by active SW Thermal Slowdown and does not support an optimizer speed claim.
4. Uniform evaluation exposed an epochs0 validation-only bug (`total_steps=0`). The trainer now permits zero epochs with zero warmup and was rebuilt; all four uniform evaluations returned0.
5. The optional real-model run beyond step120 was intentionally not added; the direct optimizer test crossing119->128 and the100000-step replay remain the restart evidence.
6. Raw gradient NaN/Inf counters remain uninstrumented; finite checkpoints and losses do not prove every raw gradient was finite.
7. Summaries and the final report were refreshed with `summarize.py` and the recorded raw results. No fresh genome search was run.

## Research journal

Aeonthic canonical document ID `6e5ec468701d49f3930958d55fa3bb5b`, stable key `aeonthic/bada-mixed-precision/gen57-production`, latest synced revision `67070d5d80474637c1e8ba8abcb78074ff2c74b4e4e83607e708cfa1c049d2c2`, DEV.to article5419258, verified unpublished. The connector lacks `research:write`; the explicitly authorized local-owner client succeeded. Use current revision for edits and verify status. Do not create a duplicate draft or publish. Private sanitized Markdown/argument files are under `~/.local/share/aeonthic-research/` with700/600 modes. No credentials or raw private source were uploaded. Human review pending.
