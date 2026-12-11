# GALA feasibility for Lumen Loop

Research date: 2026-12-11. Scope: paper verification, local implementation and release metadata inspection, and an experiment design. No activation measurements, training, kernel benchmarks, or runtime changes were performed.

## Sources and corrected interpretation

Primary source: [GALA v1](https://arxiv.org/html/2612.10105v1), especially Sections 3-6 and Appendix A. The web tool returned HTTP 405; the abstract and full HTML were retrieved directly from arxiv.org with Python urllib. The inspected HTML links to the backbone announcement, but no implementation repository was identified there. Independent reproduction was not established.

The backbone is Inkling-2-Mini, not Lumen: 26.40B total / 3.4B active, 24 physical layers, core layers 6-17 repeated three times, 128 experts with top-8 routing, and eight full-attention visits. The 176 frozen objects are quantized expert weight/scale tensors, not 176 individual experts. All experiments use this one backbone and single-seed training.

| Claim | What the paper actually reports |
| --- | --- |
| 99.1% accuracy retention after 390M tokens | The pilot reaches 80.21 versus 81.69 base, about 98.2% retention. The final 80.98 score, 99.1% retention, follows 1.04B cumulative distillation tokens plus KL-anchored post-training. |
| 0.060% trainable overhead | Bottleneck matrices add 15.73M parameters, 0.060%. Attention adapters add 8.26M; the reported total trained fraction is 0.091%. The optional BF16 router adaptation adds another 0.027%. |
| 2.25 KiB/token | Full-attention latent payload only: 512 base + 8 x 192 residual + 256 auxiliary MTP bytes. About 18 additional scale bytes/token are excluded, as are SWA storage and runtime workspaces. |
| First visit predicts later loops | One base from the first full-attention layer predicts different physical layers and recurrent visits, including the post-loop layer. Each target visit has its own decoder. |
| 79.8% explained variance | A 512-dimensional base predicts downstream KV with mean energy-based R2 79.8%, range 74.9%-83.3%. This is a fitted cross-visit linear prediction, not raw cosine similarity or PCA of each visit independently. |
| Compression implies faster inference | Appendix A reports theoretical tradeoffs, not measured wall-clock latency. Absorbed attention increases the paper's per-head attention width from 128 to 704. |

The matched pilot beats loop-local by 0.81 percentage points, but the paper estimates approximately 0.6 points standard error on its six-task average and does not exclude run variance. The six-task score is a macro average of deterministic log-probability evaluations; it does not establish general generation retention. Final GSM8K is 66% versus 78% base on only 50 items. The router-adapted checkpoint reaches 80%, with different tradeoffs elsewhere. Long-context evidence consists of three 32K retrieval probes. Recipe selection used the evaluation suite, and an equal-memory 8x MLA control and isolated quantization-conditioning ablations remain missing.

## Local implementation and release

Inspected source: [Gemma 4 graph](../src/models/gemma4.cpp), [Loop validation harness](../tests/test-gemma4-loop.cpp), [Loop runtime documentation](development/gemma4-loop.md), and [Lumen4Exp documentation](lumen4exp.md).

Release inspected read-only with GGUFReader:

```text
/mnt/openwebui/AIKAR/Lumen-4-Pulsar/Lumen-4-Pulsar-step003000-Loop3-Q4_0-Q8_0-BF16.gguf
general.architecture = looped_gemma4
gemma4.block_count = 30
gemma4.embedding_length = 2816
gemma4.attention.head_count = 16
gemma4.expert_count = 128
gemma4.expert_used_count = 8
gemma4.attention.key_length = 512
gemma4.attention.value_length = 512
gemma4.attention.shared_kv_layers = 0
gemma4.attention.sliding_window = 1024
gemma4.recurrent.core_start = 6
gemma4.recurrent.core_end = 24
gemma4.recurrent.default_passes = 3
gemma4.recurrent.adapter.adaptive_kv = false
tensor_count = 815
```

The metadata declares full-attention layers 5, 11, 17, 23, 29, each with two KV heads. Other layers have eight KV heads and 256-dimensional SWA heads. With three passes, the full-attention execution order is:

```text
5/0, 11/0, 17/0, 23/0, 11/1, 17/1, 23/1, 11/2, 17/2, 23/2, 29/0
```

This gives eleven logical visits but only five physical full-attention caches. In the graph, `!replay` guards K/V projection, normalization, RoPE, and cache writes. Later core passes compute new queries but read the first pass's cache. The loader rejects `independent_kv=true`. Thus, dumping the cache cannot reveal an independently evolving KV trajectory: such a trajectory is not computed by this runtime.

Do not conflate this release with `lumen4exp`. That separate architecture uses a default physical sharing map for layer 23, a 128/512 rotary split, tied K/V reconstruction, and FP4 cache defaults. Those assumptions are not established for the inspected `looped_gemma4` release.

The model shares recurrence and MoE concepts with the paper, but its physical depth, recurrent core, query/KV head layout, positional processing, and cache semantics differ. Parameter count alone does not establish compatibility.

## Factorization to test

Let Z_v contain token-aligned, flattened K/V rows for target visit v, and let Z_0 come from the first full-attention layer, not from a future visit or a concatenation of all visits. All fitting uses calibration documents only.

```text
E = top right singular vectors of calibration Z_0
B = Z_0 E
Bq = dequantize(quantize(B))
D_v = least_squares(Bq, Z_v)
R_v = Z_v - Bq D_v
U_v = top right singular vectors of calibration R_v
S_v = R_v U_v
Sq_v = dequantize(quantize(S_v))
Zhat_v = Bq D_v + Sq_v U_v^T
```

Use the actual Q8_0 or Q4_0 round trip when fitting residuals. A floating-point residual followed by quantization only at evaluation does not test quantization-conditioned residual coding. Compare conditioned and unconditioned variants explicitly. Include the first visit's residual; the paper does not give visit zero a free exact cache.

Report both uncentered explained energy `1 - SSE/sum(Z_v^2)` and centered held-out R2. Normalization statistics and any fitted means come only from calibration. Report K and V separately, combined results, head-level tails, and the worst visit. Held-out R2 can be negative.

PCA of residuals is a structural probe, not evidence that the modified recurrent model will retain its capabilities. Replacing attention changes later hidden states and routing, so teacher-trajectory reconstructions must be followed by closed-loop inference evaluation.

## Two distinct experiments

### A. Compress the current model's five physical caches

This is the smallest experiment compatible with current semantics. Collect independent KV from layers 5, 11, 17, 23, 29, fit one base from layer 5, and compress the five targets. Every repeated query uses the reconstructed KV of its physical source layer, as it does today.

The existing `cb_eval` mechanism and callback pattern in `test-gemma4-loop.cpp` can capture `Qcur_pos`, `Kcur_pos`, and `Vcur_normed` without adding a new public API. Inspection is still needed for callback names after graph optimization and for strided tensor extraction. Record physical layer, logical visit, source layer, sequence, token position, decode call and microbatch; repeated tensor names alone are not unique visit identifiers.

Collect queries at all eleven full-attention visits, even though K/V are written only five times. Freeze batch/ubatch boundaries, cache reset policy, model weights, and backend precision. Existing documentation reports batch-boundary sensitivity, so comparisons across different boundaries would confound compression error.

### B. Study independently evolving pass KV

This asks a different architectural question. Compute diagnostic K/V projections from later-pass `attn_norm` states, using the same physical projections, normalization and token positions, while retaining the current first-pass cache as the model's attention input. These are counterfactual candidate states, not the model's actual KV cache.

Such projections need an offline projector or an opt-in diagnostic graph whose outputs remain reachable; a normal cache observer will not create them. Verify the diagnostic path leaves ordinary logits unchanged. Name every row by physical layer and pass, and include cross-layer prediction from layer 5 in addition to same-layer cross-pass prediction.

Only a separately specified teacher with independent pass KV can establish the quality of that attention policy. Switching replay into independent attention is a model behavior change, not an equivalent cache representation. Good spectra from counterfactual projections alone do not justify deploying it.

## Calibration and metrics

Start with document-disjoint 16K calibration tokens and 4K validation tokens, matching the paper's probe scale. Include code, Korean/general text, math and structured tool traces. Add longer held-out sequences beyond the calibration position range before deciding on deployment, particularly for post-RoPE codecs. Do not mix tokens from the same document into calibration and validation.

Sweep base ranks 256/512 and residual ranks 128/192/256. Include FP16, Q8_0 base + Q8_0 residual, Q8_0 base + Q4_0 residual, independent per-target PCA at equal actual bytes, a per-physical-layer loop-local codec for experiment B, and the current unmodified cache policy. Keep cache sharing and quantization as separately controlled factors.

Measure:

1. Held-out base-only prediction and residual singular spectra, per target and per head.
2. Attention probability KL, `KL(P_teacher || P_codec)`, under identical causal/SWA masks and actual model scaling.
3. Attention output relative L2/cosine error. Raw attention output vectors are not probability distributions, so an unspecified "attention-output KL" is not meaningful.
4. End-to-end vocabulary forward KL, perplexity, and paired task results with frozen execution settings. Use paired resampling over documents/tasks to quantify uncertainty.
5. Packed persistent bytes, SWA storage, scale/alignment overhead, peak reconstruction scratch, prefill latency, and decode latency across multiple context lengths.

## Memory accounting for the inspected release

The full-attention K+V width is `2 x 2 x 512 = 2048` scalar elements per physical target. Five physical caches therefore store 10,240 elements/token before quantization. SWA has its own bounded cost and must be added separately. Runtime cache type is a context setting; the GGUF filename's weight quantization does not establish KV type.

Q8_0 uses 34 bytes per 32 values, and Q4_0 uses 18. With a 512-dimensional shared base and block-aligned residual ranks, the following payloads already include block scales, but exclude allocation alignment and workspace:

| Targets | Residual rank | Q8_0 base + Q8_0 residual (B/token) | Q8_0 base + Q4_0 residual (B/token) |
| --- | --- | --- | --- |
| Five physical targets, experiment A | 128 | 1224 | 904 |
| Five physical targets, experiment A | 192 | 1564 | 1084 |
| Five physical targets, experiment A | 256 | 1904 | 1264 |
| Eleven independent visit targets, experiment B | 128 | 2040 | 1336 |
| Eleven independent visit targets, experiment B | 192 | 2788 | 1732 |
| Eleven independent visit targets, experiment B | 256 | 3536 | 2128 |

For comparison, the current five physical full-attention caches would use 20,480 B/token in F16 or 10,880 in Q8_0. Rank-192 experiment B would nominally reduce the latter by about 3.90x with Q8 residuals or 6.28x with Q4 residuals, while changing what is represented. These are arithmetic storage estimates, not measured allocations or demonstrated quality. Experiment A has lower nominal storage but only five cached targets over which to amortize the base.

## RoPE and V100 execution

The graph normalizes K and applies RoPE before caching. Two prototype choices have different implications:

- Encode pre-RoPE K, reconstruct tile-sized K/V into FP16, then apply the original key positions and existing attention. This preserves positional processing but requires reconstruction work as context grows. Scratch must be tile-bounded rather than a persistent full-context FP16 mirror.
- Fit a codec directly to post-RoPE K. A fixed linear decoder can then be absorbed algebraically into queries for its approximated post-RoPE states, but learned compressibility and extrapolation across positions must be demonstrated. This is not a free commutation of a pre-RoPE decoder through the position-dependent rotation.

The paper explicitly limits its simple pre-RoPE absorption argument to compatible positional schemes and says non-decoupled RoPE requires a decoupled rotary channel. Changing the model to decoupled RoPE would require a separate adaptation design. Start with materialized tiles for correctness; treat absorbed decoding as a subsequent performance experiment.

V100 does not have FP8 Tensor Core arithmetic. Q8_0 is a plausible storage candidate, and existing CUDA quantized dot-product helpers use `ggml_cuda_dp4a` in `ggml/src/ggml-cuda/vecdotq.cuh`. However, selecting Q8_0 cache storage does not automatically make attention use DP4A. A latent attention kernel needs compatible query quantization and an explicit integer dot-product path, and value accumulation has separate precision requirements. FP16 reconstruction remains a useful baseline.

One stored base also does not mean one HBM read across all visits: the base may be reread for every visit, and a long-context base may not remain in cache. Measure bytes read and reconstruction compute separately from persistent capacity. The paper's 5.5x absorbed-attention width increase is specific to its head layout; Lumen needs its own arithmetic accounting.

## Decision and next executable baseline

Proceed first with experiment A: a read-only observer on the existing Loop validation harness and offline SVD reconstruction. Advance to a runtime codec only if the held-out quality-versus-actual-bytes curve improves on equal-memory per-target PCA and the current cache quantization, including worst-visit behavior and longer position ranges. A fixed 80% base-energy threshold alone is insufficient.

The existing baseline harness can be built with `cmake --build build --target test-gemma4-loop -j 6`; its documented CPU comparison invocation is in `docs/development/gemma4-loop.md`. Baseline arguments and observer output format need to be fixed before collecting a corpus; no activation-dump command exists yet. This investigation did not build, run inference, start GPU work, or alter the active model. The worktree contains extensive existing runtime/training edits, which must remain separate from a future research patch.

The next implementation should only add bounded activation capture and offline analysis. Experiment B, a cache format, recurrent policy changes, training and GPU kernels are later decisions after the first measured curves.
