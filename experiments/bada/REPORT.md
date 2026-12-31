# BADA Gen57 validation report

Status: final productized validation report. CPU/SM70 implementations, exact replay, real-model checkpoint tests, the primary shared-LR equal-work/equal-time comparisons, the bounded LR grid, maximum-feasible-batch 600-second comparisons, isolated equal-work repeats and uniform frozen-checkpoint evaluations are complete. The user's comparison criterion is equal optimizer steps. Queued follow-ups from the earlier handoff were completed using the existing benchmark scripts; wall-clock timings were affected by active SW Thermal Slowdown and are descriptive. The simultaneous AdamW-improvement target is not met.

## Reproduction

The frozen hetero/data901/init71 singleton was rerun for 2160 steps on V100. Step AUC 0.04722888734605577, matched validation loss 0.8715162784755882 and final validation loss 0.8802556395530701 reproduce the selected record. Fresh FP32 AdamW endpoint validation is 1.0124939680. The original event latency was 47.232 us; the new replay of the original evaluator measured about 47.432 us. Timing varies with clock and launch overhead.

The top-level frontiers, registry and aggregate lineage predate the selected candidate and do not contain its ID; candidate-specific inspection and recorded run files supply its configuration and results. Current evaluator sources match archived snapshots byte for byte (`results/evaluator_provenance.json`).

The original `validation.json` and `post_selection_verification.json` were empty. The recorded four-replica promotion is not an independent holdout. Exact inputs and all observed curves are in `results/proxy_*.npz` and `results/proxy_reproduction.json`.

## Numerical equivalence

The fused SM70 implementation matches the original genome evaluator byte for byte in momentum and group statistic, with zero optimizer-update relative error through 1/180/720/2160 steps for three replay seeds. Two additional 100000-step replays also match exactly. The CPU reference preserves packed bytes in those two long replays and has approximately1e-7 update relative error from host/device transcendental arithmetic. Exact evaluator parity is different from representation accuracy: against an unquantized EMA with the same gradients and120-step restarts, decoded momentum relative error across the12 recorded seed/horizon cases ranges from9.3399% to20.1665%. See `results/momentum_distortion.json`. See `results/packed_parity.json` and `results/reference_parity.json` for each case.

Tail lengths from 1 through 4810, continuation split across step120, zero/nonfinite gradients and long heavy-tail streams are covered separately. The two open-loop 100000-step stability runs remained finite. These are numerical/state tests, not100000-step real language-model training. Separately, the independent tanh profile completed100000 actual training updates at three seeds using the CPU reference.

A direct optimizer graph test caught an FMA contraction difference in the native CPU backend. The reference function now disables contraction locally, and the direct graph and ordinary optimizer/checkpoint tests pass on CPU. The V100 optimizer integration, graph, malformed-checkpoint and continuation tests pass. The direct graph includes a120-step restart; the optimizer checkpoint is saved at119 and resumed through128. No compute-sanitizer pass is claimed on this V100 installation.

## Independent quality checks

At new hetero data/init pairs (1901,107) and (2901,211), BADA final validation losses were 1.0138581 and 0.8890111, compared with AdamW 0.9831960 and 0.8682851. Both final losses are worse. These are new seeds on the existing generator, not new architectures.

A separate 40-24-5 tanh classifier with correlated Student-t inputs and probabilistic teacher labels was evaluated at seeds19007/27011/39019. Its complete curves and validation accuracies are in `results/independent_profile*.npz` and `results/independent_profile.json`. BADA had slightly lower training-loss AUC, but final validation loss did not improve consistently. Thus the selected proxy result does not establish superior generalization. At100000 updates, the three BADA final losses were9.146677/9.038967/8.966618 versus AdamW8.551358/8.192907/7.528928. All weights and losses remained finite. Both methods overfit the small training set; BADA's lower training AUC again did not establish a validation advantage. See `results/long_neural.json` and the corresponding compressed curves. No additional genome search or gene mutation was run.

## State and kernel measurements

4832 storage slots use 2718 momentum bytes and 1208 statistic bytes, exactly 3926 packed bytes (6.5 bpw). Per 4810 actual proxy parameters this is 6.52972973 bpw. Original experiment metadata 332 B is separate. Tensor tails, production metadata and backend alignment are also separate. See `ALGORITHM.md` for exact layout and accounting.

A flat 6,822,950-element tensor requested 5,543,662 packed bytes (6.500017734 bpw). CUDA allocation free-memory delta was 6,291,456 B, showing allocation granularity; the small allocation delta was zero because the context already reserved backing pages. This zero does not mean zero state memory. On the same isolated-device runner, 256 consecutive device-only launches averaged about 10.784 us for 4832 slots and 955.972 us for the 6.8M flat tensor. Host launch gaps are included; forward/backward and host gradient transfers are excluded. This is not end-to-end training speed or a model tensor-layout benchmark. Raw values are in `results/kernel_benchmark.json`.

## Real training comparison

The existing 6M artifact actually contains 6,822,950 stored tensor elements. Dataset SHA256 is cb887a7ab3820f91eca2d55eb43a1d68efb0e953f0916416cfa4677b2044904c. The old experiment uses a Q4_0 QAT trainer with FP32 master weights, context512, seed42, parallel108, accumulation5, 108 validation windows and periodic evaluation every10 updates. Model/data/binary identity and checkpoint budget are recorded before running a comparison.

All four requested execution modes are wired to the existing trainer: FP32 AdamW STE, dense Q8_0 AdamW, the original 9 bpw CPU BADA baseline, and the new 6.5 bpw fused BADA. The CPU baseline keeps its master/state on CPU to preserve in-place state updates and avoid an implicit unsupported-device fallback. Its CPU transport and residence are disclosed; it is not a newly optimized GPU 9 bpw control. The primary shared configuration is constant LR0.001 and wd0.01. Optimizer-specific LR tuning and larger feasible batch configurations are distinct experiments and must not be merged into that comparison.

The first20-update equal-work comparison consumed exactly4,710,400 input tokens and4,709,374 supervised tokens per optimizer. Validation NLL was3.27229087 for FP32 AdamW,7.02337611 for INT8 AdamW,3.28224259 for BADA9 and3.37036815 for BADA. INT8 here specifically means the existing Q8_0 moment kernel with an8e-6 second-moment floor, not a generic claim about everyINT8 AdamW implementation. The corresponding validation accuracies were23.4928%,12.3288%,21.6514% and18.2780%. The first AdamW timing/peak overlapped a short integration test; use a later isolated repeat for performance comparisons. This pass already shows that nominal state savings do not prove a quality improvement.

The engine's actual trainable count is6,822,918:32 stored GGUF elements are not optimized. Packed states are54,583,344B (64bpw),14,499,096B (17.000463438bpw),7,675,992B (9.000245350bpw), and5,543,736B (6.500134986bpw), respectively. All master weights occupy27,291,672B and are accounted separately. New BADA's state/master buffer is32,852,224B, including16,816B of alignment. This is not the same as peak training memory, which is dominated by activation/gradient workspaces.

The primary batch is parallel92 x accumulation5. Rebuilding the training engine exposed a matmul backward assertion with four-dimensional batch broadcasting, fixed by reducing consecutive repeat groups along both batch dimensions. CPU and CUDA finite-difference tests cover three cases (third dimension, fourth dimension, both); all pass. The old binary's one-update control succeeded, so old-binary timing is preserved as historical evidence and is not mixed with new-binary paired measurements. The rebuilt engine requests over17GiB workspace at parallel108 and exceeds the common16,000MiB cap at96. Boundary probes passed AdamW94, BADA/INT8/BADA9 at95 and failed at96; in sustained 600-second training INT8 at95 reached16,002MiB and exceeded the common16,000MiB cap, so maximum-batch comparisons use94 for AdamW and INT8, and95 for BADA and BADA9. The failed INT8 p95 attempt is preserved separately and excluded from successful tables.

The fixed validation subset is drawn from the whole original validation split, independently of the training-window budget; this corrects a small-budget helper behavior that otherwise varied validation examples across smoke/equal-work/equal-time runs. All primary comparisons use the corrected subset and matching initial evaluation.

The primary real-model600-second equal-time runs, the bounded LR grid [0.0003,0.001,0.003] at20 updates, the20-update isolated repeats and the maximum-batch600-second comparisons are collected in [MEASURED.md](MEASURED.md). All four LR grids are complete; validation-selected best LRs are0.001 for AdamW/BADA/BADA9 and0.003 for INT8. Validation-selected LR scores are explicitly distinguished from the shared-LR comparison; they are not independent holdout results. No synthetic metric is substituted. The shared-LR comparisons still do not show a BADA quality or throughput advantage; the ultimate simultaneous target remains unmet.

## Storage and preservation

At the start, root had about5.5GiB free and the training volume about100GiB; after this campaign root has about5.0GiB free and the training volume about98GiB. Original research output is6.5GiB. Builds, final checkpoints and large raw logs are written on the training volume. Scripts refuse to overwrite runs and stop below3GiB free. Original BARAM genomes, lineage, logs, snapshots and evaluation results were retained; only active optimizer paths and tests were removed. Failed or interrupted attempts from this campaign (INT8 p95 exceeding the cap at16,002MiB, an interrupted BADA9 max-batch start, the pre-fix epochs0 evaluation failure and the cancelled alternating-GPU exploratory runs) are preserved separately and excluded from successful group tables. No git commit or push was performed. The Aeonthic research document was updated at the same ID; DEV.to article5419258 remained unpublished, with no duplicate draft and no public publication. This external summary omits local infrastructure paths, dataset identities, credentials and source code. Human review remains pending.

## Thermal conditions and completion status

The resumed campaign used both V100s concurrently through the normal driver cooling and protection path; no fan, power, clock or driver settings were changed. A 5-second `nvidia-smi` log (`resume-thermal-telemetry.csv`) recorded active SW Thermal Slowdown on 80 of 577 samples for GPU0 (maximum82C) and 83 of 577 samples for GPU1 (maximum83C). The 0.25-second per-run telemetry also shows clock reductions during the LR grid and isolated repeats (median active clock down to about800MHz in the GPU0 repeat), whereas the AdamW p94 maximum-batch run stayed at74C with median active clock997MHz. These timings are not an optimizer-controlled thermal comparison and do not support an optimizer-caused speedup or regression claim.

All requested bounded follow-ups were completed with the existing scripts: the 600-second maximum-batch runs, the complete LR grid, isolated20-update repeats and uniform frozen-checkpoint evaluation. A separate real-model run beyond step120 was intentionally not added; the direct optimizer checkpoint test crosses119->128 and the100000-step replays cover restart semantics, while the real-model comparisons end before step120. Raw gradient NaN/Inf counters remain uninstrumented; finite checkpoints and finite losses do not prove every raw gradient was finite. No benchmark process is left running.

## Final equal-step result

The primary long comparison is [EQUAL_STEPS.md](EQUAL_STEPS.md), with raw JSON at `results/equal_steps.json`. One step is one parameter update after five accumulated minibatches. At the latest shared recorded horizon70, every mode processed16,486,400 input tokens and16,482,936 supervised tokens:

| Optimizer | Validation NLL at70 | Validation accuracy at70 | Persistent packed bpw |
| --- | ---: | ---: | ---: |
| FP32 AdamW | 2.30725223 | 38.1206% | 64.000000000 |
| Q8_0 AdamW | 3.60957502 | 12.3307% | 17.000463438 |
| BADA9 CPU baseline | 2.43632040 | 34.6007% | 9.000245350 |
| BADA Gen57 | 2.52728918 | 32.6309% | 6.500134986 |

Accuracy values and all earlier shared-step observations are retained in the raw equal-step JSON. These shared-step NLLs do not show a new BADA quality advantage. End-to-end throughput causality remains unresolved because of thermal throttling.

The nominal600-second runs ended at90/90/75/73 updates for AdamW/INT8/BADA9/BADA, with actual training times603.086/606.250/605.278/603.368 seconds. They are retained as budget observations, not treated as equal-work results. Before600 seconds, completed update counts were89/89/74/72. Sampled peak GPU memory was15,572/15,508/15,474/15,494MiB. Each final saved checkpoint was inspected across297 tensors and was finite. Original real-model data/order have a single initialization seed; no multi-seed language-model confidence interval is claimed.

The engine checkpoint continuation test matched75 model and222 optimizer/master tensors byte for byte. The final lowbit test also crosses a119-to128 resume, including the step120 momentum restart. The real-model600-second runs themselves stop before that restart, so their convergence result should not be extrapolated to many restart periods.

No benchmark or waiting process remains active after the completed runs. No fresh genome search is needed.

## Maximum-feasible-batch comparison

All four modes ran for600 seconds at their maximum feasible parallel under the shared16,000MiB cap (parallel94 for AdamW and INT8,95 for BADA and BADA9; accumulation5, LR0.001, seed42). Counts differ because each run stopped at a completed update boundary after600 seconds:

| Optimizer | Parallel | Completed steps | Elapsed s | Input tok/s | Peak MiB | In-run final NLL |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 AdamW | 94 | 89 | 600.561 | 35661.6 | 15904 | 2.07809286 |
| Q8_0 AdamW | 94 | 80 | 608.889 | 31617.0 | 15840 | 3.55919095 |
| BADA9 CPU | 95 | 84 | 602.027 | 33933.4 | 15966 | 2.31518442 |
| BADA Gen57 | 95 | 85 | 602.118 | 34332.1 | 15988 | 2.25708748 |

Per-run maximum temperature and median active clock: AdamW74C/997MHz; INT8 83C/915MHz; BADA9 77C/997MHz; BADA81C/997MHz with19.2% of active samples below900MHz. The differing steps, batches and thermal states prevent treating these wall-clock rates as a controlled optimizer speed comparison.

Uniform frozen-checkpoint evaluation used the existing epochs0 path with parallel4, accumulation1 and the same108 validation windows. All four runs returned0; NLL/accuracy were AdamW2.07809282/43.9125%, INT8 3.55919079/12.1516%, BADA9 2.31518444/37.0896% and BADA2.25708742/40.0000%. These match each run's in-run endpoint validation. The comparisons remain across unequal training steps and batches, so they are not a substitute for the equal70-step table.

## Isolated equal-work repeat

The repeat used the existing shared-LR20-update command at parallel92/accum5 on both GPUs. Quality was identical to the first pass for every mode: NLL3.27229087 (AdamW),7.02337611 (INT8),3.28224259 (BADA9),3.37036815 (BADA). Peak memory was15572/15508/15474/15494MiB. Timing was not comparable: the GPU0 repeat reached83C and median active clock795-802MHz (AdamW/BADA174.27/175.86s), while the GPU1 repeat stayed at80-81C with median active clock997MHz (INT8/BADA9 137.14/143.32s). Active SW Thermal Slowdown prevented an isolated speed conclusion.

## Bounded learning-rate grid

All four optimizers completed the predeclared equal-budget grid [0.0003,0.001,0.003] at parallel92, accumulation5 and20 updates (4,710,400 input / 4,709,374 supervised tokens per run):

| Optimizer | LR0.0003 NLL | LR0.001 NLL | LR0.003 NLL | Best observed |
| --- | ---: | ---: | ---: | ---: |
| FP32 AdamW | 6.47828454 | 3.27229087 | 3.30891479 | 0.001 |
| Q8_0 AdamW | 8.87125905 | 7.02337611 | 3.98465633 | 0.003 |
| BADA9 CPU | 6.37254099 | 3.28224259 | 3.38993134 | 0.001 |
| BADA Gen57 | 6.29665527 | 3.37036815 | 3.38818766 | 0.001 |

The grid is complete for every optimizer; selection on the shared validation subset is explicitly validation-selected and not an independent holdout. Even at each optimizer's selected LR, BADA remains worse than AdamW and BADA9 in this20-update budget. The LR grid and repeat timings occurred during active thermal slowdown and are not used for speed claims.

## Validation-only epochs=0 fix

Uniform checkpoint evaluation initially failed with `invalid schedule: warmup_steps=0 total_steps=0` because the trainer rejected a zero-epoch schedule. The minimal fix permits `total_steps=0` when `epochs=0` and warmup is zero; the trainer was rebuilt and all four uniform evaluations completed successfully. No training-step behavior changed. The pre-fix failed evaluation is preserved under `uniform-validation/adamw-epochs0-failed`.

## Completion boundary

All queued follow-up work except the optional real-model run past step120 has been executed and recorded. No fresh genome search or evolutionary run was performed. The final result remains an exact6.5bpw implementation with verified checkpoint/state behavior and measured equal-step quality below FP32 AdamW; it is not evidence of a training-performance win.
