# KVBits 구현 로그

## Checkpoint decision (2026-12-28)

The user authorized preserving the current implementation as a checkpoint commit. This checkpoint includes the existing CPU/CUDA runtime, synthetic numerical reference and small test fixtures, verification harness, and recorded acceptance status. Large runtime artifacts, execution logs, and unrelated user changes remain outside the commit.

Codec training and evaluation are separate follow-up tasks. No training, codec healing, quality evaluation, long-context benchmark, or additional optimization is started by this checkpoint. The follow-up scope must establish the production model/codec identity, horizon and precision-plan contract; obtain the exact teacher and evaluation manifests; train the codec; and run the remaining required numerical, quality, lifecycle and performance gates. Existing PASS/FAIL/UNVERIFIED/BLOCKED entries remain unchanged.

This is an implementation checkpoint, not release certification. The original release status remains BLOCKED. Statements below saying that no commit was created describe the prior takeover session and are superseded only by this explicit checkpoint authorization. No remote push is authorized or performed.

**2026-12-28 takeover status: BLOCKED.** The Stage 1-3 entries below are historical. The final verification section supersedes their completion implications and stale fingerprints. No release completion or production codec quality is claimed.

이 문서는 `HANDOFF.md`와 `IMPLEMENTATION_PLAN.md`에 따라 실제로 수행한 단계별 구현, 빌드, 테스트, 회귀 검증 결과를 기록한다. 측정하지 않은 항목은 완료로 표시하지 않는다.

## Stage 1: 모델 계약, Lumen4MoE 이식, 기준선 검증

### 범위

- 기준: 현재 master `561e81311a` (`Plan: KVBits`)와 `volta-fp4-unification`의 `fa8b7198ce` (`Lumen4MoE: Preparing`).
- 브랜치 전체를 머지하지 않고 Lumen4MoE 로딩에 필요한 부분만 이식했다.
- 변경 파일: `src/llama-arch.cpp`, `src/models/gemma4.cpp`, `src/llama-adapter.cpp`, `src/llama-decision.cpp/.h`, `src/llama-model.cpp/.h`, `src/llama-context.cpp/.h`, `src/llama-cparams.h`, `src/llama-hparams.cpp/.h`, `src/llama-vocab.cpp`, `src/CMakeLists.txt`, `include/llama.h`, `examples/simple/decision.h`, `examples/simple/simple.cpp`, `tests/test-gemma4-loop.cpp`, `tests/test-gemma4-loop-map.cpp`, `tests/test-lumen4-moe-loader.cpp`.
- 기존 Paged KV guard와 OFF Attention graph는 변경하지 않았다.

### 이식 내용

- `lumen4moe`를 Gemma 4 graph로 매핑하되 `lumen4moe.base_architecture=gemma4`, `n_expert > 0`, recurrent metadata를 검증한다.
- embedded `recurrent_adapter.*` 157 tensors를 로드한다. core `[6,24)`, default passes 3, first-pass KV replay다.
- packed model을 `--lora`로 다시 열 때 `adapter.lora.task_name=gev-decision`인 embedded `gev.*` 410 tensors를 rank 32, alpha 64 LoRA로 로드한다.
- `decision.version=2` 24-slot head(`decision.proj.weight` `[2816,24]`, `decision.proj.bias` `[24]`)와 v1 Gemma Decide head를 보존한다.
- `cparams.loop_passes`와 `llama_model_loop_passes`, `llama_set_loop_passes`를 추가했다. runtime override는 model default override와 같은 logits를 만든다.
- physical/logical layer 관계를 `llama_hparams`의 공용 mapping으로 옮겼다. logical layer는 모든 reader 실행이고 physical layer는 고유 weight와 최초 KV writer다. replay logical layer는 KV를 쓰지 않는다.
- M2의 physical writer는 30개, logical reader는 66개다. Full reader는 11개(physical 5, 11x3, 17x3, 23x3, 29), SWA reader는 55개다.

### 빌드와 검증 명령

```sh
cmake --build build --target llama llama-simple test-gemma4-loop test-gemma4-loop-map test-lumen4-moe-loader -j 8
CUDA_VISIBLE_DEVICES='' build/bin/test-gemma4-loop <M1|M2|M3> /tmp/unused.bin 0 8 4 0 layer 0 1
VK_DRIVER_FILES=/dev/null CUDA_VISIBLE_DEVICES=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92 build/bin/test-gemma4-loop <M2> /tmp/m2-loop3.bin 0 8 4 99 layer 0 0 CUDA0
VK_DRIVER_FILES=/dev/null CUDA_VISIBLE_DEVICES=GPU-3eefa6e2-21d9-ff3b-d17f-2ba8626e8c92 AIKAR_DECISION_LORA=<M2> build/bin/llama-simple -m <M2> -ngl 99 --decision choice 'Paris is in France.' 'Where is Paris?' France Italy Japan
```

결과:

- M1/M2/M3 no-alloc load: 모두 exit 0. M2는 이전의 `unknown model architecture: 'lumen4moe'` 실패가 해소됐다.
- M1/M3 단일 V100 inference: exit 0, 3 requests 및 4 decode tokens 완료.
- M2 단일 V100 inference: exit 0, passes 1과 3 모두 완료. pass 1 logits SHA-256 `fdca12b33cb8a1f86c4b4db7bdbf35fbb53b0f6b77e3f4e9908cc29896175172`, pass 3 `14f6f27c674755baa76bfd031ab9a1b8837010dd0f4354b5f4a707d704557701`로 서로 다르다.
- M2 runtime `LLAMA_LOOP_TEST_RUNTIME_PASSES=1`은 model override pass 1과 byte-exact로 일치했다.
- M2 route audit는 raw callback 2회 중복을 제외하면 logical reader 66, Full 11, SWA 55, physical writer 30, K/V cache tensor 60이다.
- M2 GEV ON decision: `France 0.95721106`, `Italy 0.01825006`, `Japan 0.02453888`. GEV OFF: `France 0.83738807`, `Italy 0.16261172`, `Japan 0.00000020`. GEV LoRA가 실제로 적용된다.
- embedded GEV LoRA 로더는 410 tensors를 로드하고 no-alloc loader test에서 `passes=3 decision=1 gev=1 lora=ok`를 반환했다.
- `build/bin/test-paged-attn-zero` PASS.
- `build/bin/test-gemma4-loop-map` PASS.

### 권위 있는 M2 대조

`fa8b7198ce`를 `/tmp/aikar-ref-fa8b` worktree에 별도 빌드하고 같은 GPU와 입력으로 비교했다. Graph OFF 및 `GGML_CUDA_HIGH_PRECISION=2`의 동일 수치 계획에서 master 이식본과 reference는 1-pass와 3-pass 모두 byte-exact였다.

- 1-pass SHA-256: `f5215ad64120970abae4aca1a839cc4dbc1077e0e00078e726aa94111ae749a8` (양쪽 동일)
- 3-pass SHA-256: `f83c79c1cb1695b382e382a55e8d04bd1f532566156137b10f46f29a1a5eff29` (양쪽 동일)
- 기본 branch CUDA 설정은 branch 고유 Volta kernel(`mmvq_dot` 등)과 fusion을 사용하므로 logits byte는 달라지지만 3개 prompt x 4 decode token은 모두 같았다. 이 차이는 Lumen4MoE 의미 차이가 아니라 branch CUDA arithmetic 차이다. 해당 CUDA 변경은 이번 이식에 포함하지 않았다.

### teacher identity와 평가 설정 확인

- M1/M2/M3 GGUF는 모두 `general.base_model.0.repo_url=https://huggingface.co/google/gemma-4-26B-A4B-it`를 선언한다.
- M1 `Lumen-4-Exp-Q4_0.gguf`: `general.name=Hf`, `gemma4`, 608 tensors. 정확한 fine-tune teacher는 GGUF metadata에 없다. 로컬 `run_nf4_loop_replay_20261206/plan.json`은 `Gemma 4 31B + prior agentic replay`를 teacher로 기록하지만 이것이 M1 파일 자체의 provenance라는 증거는 아직 없다.
- M2 `Lumen-4-MoE-Rocovite-Alpha-long01-GEV.gguf`: base `google/gemma-4-26B-A4B-it`, embedded Loop lineage `1c323b5e027bcd3e703c344f65dee980bec7b9433fbcf30dca6dda8b46910b2f`는 `/mnt/openwebui/AIKAR/Rocovite-Alpha/native-loop-01/init/adapter_config.json` 및 `q4/base.gguf`와 일치한다. GEV head는 `autotrust/GEV-26B-Decide` v2이며 Apache-2.0으로 기록되어 있다. Loop corpus는 `native-loop-01/q4/README.md`에 따라 Lumen 대화 8,879개와 Gemma 4 26B A4B Agentic 13,951개다.
- M3 `Rocovite-Alpha-it-Q4_0.gguf`: base `google/gemma-4-26B-A4B-it`, `Rocovite-Alpha/wspo_repack_v2.json`의 template과 `native-loop-01/q4/README.md`에서 M2 Loop의 기준 model로 확인된다.
- 로컬 `Base-BF16.gguf`는 `google/gemma-4-26B-A4B`(non-it)이고, `Teacher-BF16.gguf`/`Teacher/`는 Base와 Agentic/RL/ThinkingCap의 DELLA merge다. 따라서 M1/M2/M3의 정확한 `-it` HF checkpoint는 아직 로컬에 없다. HF cache에는 `models--google--gemma-4-26B-A4B-it`의 ref만 있고 weight snapshot은 없다.
- 로컬 `Lumen-4-Pulsar/dataset/`에 `train.jsonl`과 Korean benchmark JSONL이 있고 `manifest.json`에 KoBALT/Ko-MuSR/SNU-Ko-IFEval/CLIcK/KMMLU-Pro의 revision, license, count, sha256가 있다. `tools/lumen-heretic`는 behavior score와 general KL을 계산한다. LongBench/RULER dataset과 production Lumen evaluation config는 아직 확인되지 않았다.

### Stage 1 미해결 항목

- 서버의 GEV decision route와 request별 LoRA switching은 아직 이식하지 않았다. 현재 검증은 `llama-simple --decision`과 library API 범위다.
- 정확한 `google/gemma-4-26B-A4B-it` teacher weights와 Lumen production eval manifest는 확보되지 않았다.

## Stage 2: 오프라인 codec numerical reference

구현 파일:

- `experiments/kvbits/reference/kvbits_ref.py`
- `experiments/kvbits/reference/sidecar.py`
- `experiments/kvbits/reference/test_kvbits_ref.py`
- `experiments/kvbits/reference/make_tiny_fixture.py`

구현 범위:

- odd INT4 grid `{-15,-13,...,15}`, round-to-nearest-even, unsigned nibble pack/unpack, 32-byte row alignment.
- Q8_KV 64-element block, FP32 `amax/127`, `roundf` round-away-from-zero, signed range `[-127,127]`, FP16 scale, 66-byte block.
- NEOX RoPE reference: `n_rot`, proportional factor, non-rotary tail.
- metric square root 및 source별 folded `A_K`, `A_V`, `bK`, `bV`.
- linear encoder/decoder, odd quantization, fixed source order scatter-add, mixed coded/exact direct latent attention, F64 explicit reconstruction equivalence.
- sidecar v1 tensor orientation round-trip.

검증:

```sh
cd experiments/kvbits/reference && python3 -m unittest -v test_kvbits_ref.py
```

결과: 5 tests PASS (`rounding`, `latent odd pack`, `Q8_KV`, `direct/explicit Attention equivalence`, `sidecar round-trip`). 아직 실제 모델 weight로 학습한 codec 및 품질 측정은 없다.

## Stage 3: sidecar v1 C++ loader

구현 파일:

- `src/llama-kvbits.h`, `src/llama-kvbits.cpp`
- `tests/test-kvbits-sidecar.cpp`
- `experiments/kvbits/reference/fixtures/tiny-codec-v1.gguf`

구현 범위:

- GGUF sidecar v1 metadata와 tensor shape/type/bounds 검증.
- `E`, `D`, `A_K`, `A_V`, `mu`, `LK`, `LV`, `c`, `bK`, `bV`, `indices`, optional `rope_factors` 로드.
- ggml ne 기반 orientation 고정: `E` `[F,r_a]`, `D` `[r_a,F]`, `A_K` `[dK,r_a,H]`, `A_V` `[r_a,dV,H]`.
- non-finite, 중복/범위 밖 index, overflow, 잘못된 dimension/type 거부.
- deterministic SHA-256 codec fingerprint.

검증:

- `build/bin/test-kvbits-sidecar experiments/kvbits/reference/fixtures/tiny-codec-v1.gguf` PASS.
- fixture fingerprint: `sha256:5f6bc36afd7f63b1fdeb18afdba99d4bea3c0c792ecf5301824ad7cbbe64ddc5`.

## 다음 단계

- Stage 4: `llama_kvbits_model_adapter`로 physical writer/logical reader/iteration/visibility를 codec geometry에 연결하고 KVBits latent memory를 graph에 연결한다.
- Stage 5: CPU reference 및 CUDA SM70 two-pass operator를 구현하고 numerical A gate를 실행한다.
- Stage 6 이후: Q8_KV, Paged ON/OFF bit-exact, lifecycle/shift, 최적화와 품질 gate.


## Final takeover verification (2026-12-28)

### Final implementation status

**BLOCKED for the original release contract.** The CPU/CUDA implementation and synthetic-fixture wiring exist, but completion of Stages 1-12 cannot be certified without a trained, identity-bound codec, authoritative teacher/evaluation inputs, quality/performance evidence, and remaining lifecycle/security validation. Vulkan remains deferred by Stage 13's explicit CUDA prerequisite. This is not a request to implement optional optimizations or bypass those gates.

Initial HEAD was `561e81311ae3a6d10e73b8a0f2fda1535b280ec7`. The inherited worktree contained 33 modified tracked files and new implementation/test/reference files. `benches/q4-f-s/` was an unrelated untracked user directory and was left untouched. No reset, checkout, cleanup of inherited artifacts, commit, or push was performed. Completion-conditioned committing is not appropriate while required gates remain blocked.

### Defects found and changes

1. **Observer stopped execution.** The route observer requested callbacks even without a route file, then returned `false` after execution. `ggml_backend_sched_compute_splits` treats that return as stopping the current split, not declining observation. That explains the layer-0-only attention capture and can leave later computation unexecuted. Ask-time filtering now declines unused route callbacks; executed callbacks continue. This was a test harness defect, not missing model attention nodes. Old incomplete attention dumps are not accepted as parity evidence.
2. **Reset corrupted immutable codec.** `llama_kv_cache_latent::clear(true)` cleared the allocation containing both mutable caches and immutable codec matrices/payloads. Normal runner requests call it before prefill. Clear now resets exact K/V, code, and map tensors only. The focused regression failed before repair with `cache clear corrupted immutable codec` (exit 1), then passed that condition after repair. Earlier normal-run Paged parity using clear(true) cannot establish nonzero trained/synthetic codec execution.
3. **Premature SWA retirement.** Batch preparation used the maximum query position to retire old SWA rows. It now uses the minimum query position, preserving every key visible to the first query. The focused regression uses an 8-position window and queries 8..11; after repairing clear alone it failed with `SWA retired a key still visible to the first query` (exit 1). Both repairs pass the combined regression.
4. **Malformed sidecar assertion.** The source-index reader called GGUF array accessors without checking the outer metadata type. It now rejects scalar source lists with a normal loader exception. The sidecar test builds a separate malformed fixture, checks the exact rejection, and removes it. Its initial fixture-writing attempt failed inside the test; rebuilding the fixture with `gguf_init_empty` and actual tensor descriptors resolved that test-only error.
5. **CTest adapter invocation.** The adapter test requires a fixture but was registered without arguments. CTest now supplies the existing synthetic adapter fixture.
6. **Noncanonical unused state rows.** Whole-graph execution with a 32-position SWA window produced identical logits but different Paged state bytes. The first differing byte was at 1-based offset 3292174 in the preserved pre-repair F16 pair. Serialization copied inactive page rows containing allocator-history-dependent payload. State writing now emits zero bytes for inactive exact/code rows and preserves live rows and the existing state format. Layout-only inspection still omits tensor payload. This does not change attention arithmetic or resurrect evicted KV.
7. Removed the unconditional graph-builder debug print and temporary callback debug logging. The attention observer now records call/logical/physical/iteration identity, checks expected reader order/count, rejects non-finite values, and fails closed on missing readers. `verify_runtime.py` performs actual chunked byte comparison, not hash-only comparison.

### Acceptance checklist derived from IMPLEMENTATION_PLAN.md

PASS applies only to the evidence and configuration stated in the last column. UNVERIFIED is not a pass; BLOCKED identifies a missing prerequisite. FAIL identifies a current explicit contract gap.

| Plan requirement | Status | Evidence / limitation |
| --- | --- | --- |
| 1: M1/M2/M3 loader, Loop/GEV/decision implementation | PASS (bounded) | Inherited implementation and Stage 1 evidence; current three-model inference and model-map tests. No claim of new authoritative teacher comparison. |
| 1: authoritative M2 reference outputs and exact model provenance | UNVERIFIED | Historical branch comparison is described above, but raw reference-pair logs and hashes were not independently re-created in this takeover. |
| 2: independent odd INT4/Q8/RoPE/explicit-attention oracle | PASS (bounded) | Python reference suite: 5/5. Synthetic fixtures only. |
| 2: trained profile, calibrated horizon, free-running holdout | BLOCKED | Available runtime sidecars are generated by `make_lumen4_test_codec.py`, explicitly random test-only codecs. No trained production sidecar or holdout results. |
| 3: sidecar orientation/fingerprint and scalar-array rejection | PASS (bounded) | Sidecar test and malformed metadata regression. Current tiny-codec fingerprint is `sha256:bda3a07e5c207463826a6389886f57bc08ff06b9937f48719de10528680a7f41`; historical Stage 3 fingerprint is stale. |
| 3: model identity/horizon/precision plan enforced at runtime | FAIL | Adapter validates geometry and input pipeline but never binds `codec.model_identity` to actual model weights; `horizon` and `precision_plan` are loaded/hashed without runtime enforcement. A declared label/fingerprint does not prove model identity. A production manifest/identity contract is still required. |
| 3: complete malformed/truncated/overflow/no-alloc sanitizer matrix | UNVERIFIED | Static guards reviewed; selected valid and scalar-invalid cases tested. No full negative-input or ASan/UBSan certificate. |
| 4: Full/SWA readers, 30 unique writers, Loop replay ordering | PASS (bounded) | Raw single-token capture matrix; M1/M3 30 and M2 66 readers per decode, 30 physical writes. Test-fixture model geometry only. |
| 5: CPU/CUDA numerical operators and SM70 execution | PASS (bounded) | Current backend KVBITS suite and independent reference tests; not the full numerical A release certificate. |
| 5: GPU memory checker | PASS (standalone ops only) | CUDA 12.4 memcheck: zero errors; CUDA 13.5 rejects SM70 and is not counted. Full model memory-checker coverage is UNVERIFIED. |
| 5: all masked/Inf handling and ten deterministic repeats | UNVERIFIED | Selected operator coverage is not equivalent to the complete planned stress matrix. |
| 6: F16/Q8 canonical input path, no permanent F16 shadow | PASS (bounded) | Source review, standalone operator reference tests, both-type reader pairs. |
| 6: codec_F/codec_Q healing and five-arm quality ablation | BLOCKED | No trained codecs and no identity-matched teacher/evaluation manifest. |
| 7: exact/code bounds, COW, deferred retirement, encode/publication dependencies | PASS (static + bounded traces) | Candidate pool state; prepare before apply; synchronize before reuse; explicit source and destination encode refs; reader dependency fence. Complete exhaustion/abort interleavings remain UNVERIFIED. |
| 7: earliest-query SWA retention and immutable reset | PASS | Focused pre-fix failures and post-fix memory audit. |
| 7: all page sizes, fragmentation, partial prefix, fork, shift, multi-sequence, rollback/leaks | UNVERIFIED (full matrix) | Inherited artifact pairs were byte-compared; bounded takeover regressions do not certify every planned lifecycle path. |
| 7: RoPE shift sign and code preservation | PASS (bounded operators) | Source uses query rotation by `pos_enc - pos_vis`; standalone shift reference cases. Full model/context/horizon gate remains UNVERIFIED. Unsupported seq_div is explicitly rejected. |
| 7/11: canonical serialized representation, cross-Paged restore | PASS (bounded) | Before-repair whole-graph state mismatch is preserved separately. Only post-repair results certify the final serializer. |
| 8: all single-token reader bytes, full-vocabulary logits, generated IDs | PASS (bounded) | 24 runs / 12 Paged pairs, Graph ON/OFF, all three models and both cache types, mismatch=0, finite output, actual encode observed. No stochastic sampler/RNG certificate is inferred from greedy IDs. |
| 8: target-prefill attention bytes, sampler/RNG/UTF-8/stop state, every lifecycle/page pair | UNVERIFIED | Full prompt logits were compared, but the attention dump intentionally captures single-token calls. No stochastic sampler or stop-condition harness was added. |
| 9: whole-graph CUDA capture and mutation | PASS (bounded) | Separate observer-free test; enabling the graph option alone is not capture evidence. |
| 9: spill/occupancy, matched end-to-end speed/memory, plan selection | BLOCKED / UNVERIFIED | No matched benchmark or ptxas/profiler report. Performance was not measured. Optional online/WMMA optimization is deferred, not promoted to mandatory work. |
| 10: quality C, 32K/128K/262K capacity/performance | BLOCKED | No trained sidecar, exact teacher weights, LongBench/RULER inputs, or production evaluation manifest in the handoff scope. HF cache inspection found no `.safetensors`, `.bin`, or `config.json` for the specified -it teacher. No download or training was started. |
| 11: OFF behavior/performance preservation, complete server cancel/prefix suite | UNVERIFIED (full gate) | Existing OFF memory selection and kernels remain separate; inherited FA regression retained. No matched OFF performance measurement or full server acceptance run. |
| 11: host selected CTest regression | PASS | 5/5 selected tests; not all 111 registered tests. |
| 12: long soak, release runbook, all previous gates | BLOCKED | Prerequisite gates above are incomplete. No 24-hour or substitute soak was claimed. |
| 13: Vulkan | BLOCKED by prerequisite / deferred | CUDA release gate is not complete, so Vulkan work was not started. |

### Review scope and remaining implementation risks

Reviewed exact/code allocation bounds; ownership/refcount/COW and candidate rollback; deferred release and source/destination lifetime; physical-writer/replay dependencies; F16/Q8 arithmetic and shift sign; canonical state loading/writing; graph capture compatibility; OFF dispatch; and temporary debug code. The identified defects above were repaired. Review is not a proof of all interleavings: capacity exhaustion, GPU cancellation between publication and retirement, malformed state aliases, all prefix shortening cases, state across model/adapter changes, and the complete server integration remain unverified.

The identity/horizon/precision-plan gap is an existing release-contract violation, not silently accepted production behavior. Inventing an identity string, treating random codec quality as trained quality, or using a model-specific bypass would violate this task. Those require the missing production contract and data. `seq_div`, nonuniform KV formats, multi-GPU, unsupported RoPE configurations, NextN/shared-KV, and Vulkan remain explicitly unsupported; the implementation does not certify the originally proposed generic coverage.

### Environment and reproduction

- Linux, GNU C++ 15.2.0; Release build in existing `build/` (not the proposed nonexistent `experiments/kvbits/build-sm70/`).
- Configured compiler `/usr/bin/nvcc`: CUDA 12.4. PATH's `nvcc` is 13.5 and was not the configured build compiler. CUDA driver reported 13.0; SM70 and `GGML_CUDA_GRAPHS=ON` in CMake cache.
- V100-SXM2-16GB. Reader matrix used UUID ending `8626e8c92`; post-repair whole-graph matrix used the other idle V100 ending `314704d05`, while a separate regression occupied the first. Paged pairs always use the same device. Existing processes were inspected and left untouched.
- Full build: `cmake --build build -j 4` (exit 0); latest output: `artifacts/final/build.log`.
- Host checks: `CUDA_VISIBLE_DEVICES='' VK_DRIVER_FILES=/dev/null ctest --test-dir build --output-on-failure -R 'test-kvbits|test-gemma4-loop-map|test-paged-attn-zero'` (5/5); `python3 -m unittest discover -s experiments/kvbits/reference -p test_kvbits_ref.py -v` (5/5).
- Fixture generation when needed: `python3 experiments/kvbits/reference/make_lumen4_test_codec.py`. This creates **test-only** sidecars and does not train a codec.
- Memory regression: set `LLAMA_LOOP_TEST_KVBITS=experiments/kvbits/artifacts/test-only-lumen4-f16.gguf`, `LLAMA_LOOP_TEST_MEMORY_AUDIT=1`, select an idle CUDA UUID and `VK_DRIVER_FILES=/dev/null`, then run `build/bin/test-gemma4-loop "$M1" OUT.logits 0 8 4 99 layer 8 0 CUDA0`.
- Reader matrix: `python3 experiments/kvbits/reference/verify_runtime.py --gpu ID --model M1 "$M1" --model M2 "$M2" --model M3 "$M3" --out experiments/kvbits/artifacts/final/readers`. Each report records exact command, controlled environment, exit code and hashes. Each type/graph pair differs only in Paged setting.
- Observer-free regression: same script with `--model M2 "$M2" --plain --window 32 --out experiments/kvbits/artifacts/final/whole-graph-fixed`. The 32-position override intentionally crosses SWA retirement boundaries on a short synthetic prompt; it is not a quality measurement for the model's native window.
- Backend commands: `build/bin/test-backend-ops -b CUDA0 -o 'KVBITS_.*'` and `-o 'PAGED_ATTN.*'`, with the same isolated CUDA/Vulkan environment.
- M1/M2/M3 paths are the immutable input paths in HANDOFF.md. No model file was modified.

Attention dump format is repeated little-endian `<int32 call, int32 logical, int32 physical, int32 iteration, int64 nbytes>` plus raw F32 payload. Comparison checks the bytes themselves, including signed zero; finite checks reject NaN/Inf. Reports hash files only as additional integrity evidence.

### Evidence and results

- `artifacts/final/readers/report.json`: PASS, 24 runs / 12 pairs. Four single-token calls per run; M1/M3 120 records each, M2 264 records each. Full/SWA and all Loop passes are present. Each run encodes 60 prior rows; each single-token call has 30 physical KV writes. Attention/logit/token mismatches=0. State results in this pre-serializer-fix matrix are only bounded to its non-evicting window; the final serializer is certified separately.
- `artifacts/final/whole-graph/report.json`: preserved FAIL before serializer repair; F16 Graph OFF logits matched while state bytes differed. This is not deleted or reclassified as a pass.
- `artifacts/final/pre-fix.log`, `pre-swa-fix.log`, `memory-f16.log`: two independently observed failures, then combined memory-audit PASS and normal inference exit 0.
- `artifacts/final/sidecar.log`, `adapter.log`, `loop-map.log`, `reference.log`, `ctest.log`: actual host results. Sidecar test includes recoverable scalar-array rejection through CTest.
- `artifacts/final/backend-kvbits.log`: 24/24 PASS on CUDA0, plus standalone CPU/CUDA numerical coverage as separately recorded.
- `artifacts/final/inherited-pairs.json`: 85 inherited file pairs inspected, 84 byte-equal. The older `m1-state-f16-off.bin` / `m1-state-f16-on.bin` pair differs. These older files lack a complete source/command manifest, so equality alone is not acceptance. The later canonical-state files are separate artifacts.
- `artifacts/final/inherited-flash-attn.log`: inherited 4968/4968 PASS, `FLASH_EXIT=0`. Existing flash-attention arithmetic source was not changed by this takeover, so this expensive suite was not repeated. This is clearly retained prior evidence, not a new run.

### Optional follow-up work (not implemented)

Once identity, training, numerical, quality, lifecycle and release prerequisites pass: choose codec budgets with matched measurements; evaluate Tensor Core/GQA reuse, packed loads, alternate online plans, and reset/state transfer costs. Vulkan follows its explicit CUDA dependency. None is used to extend this session beyond its required verification scope.

### Changed files and Git handling

Takeover edits: `src/llama-kv-cache-latent.cpp`, `src/llama-kvbits.cpp`, `src/llama-graph.cpp`, `tests/test-gemma4-loop.cpp`, `tests/test-kvbits-sidecar.cpp`, `tests/CMakeLists.txt`, `experiments/kvbits/reference/verify_runtime.py`, and this log. All other inherited implementation files were retained. Binary dumps and execution logs are local evidence, not staged deliverables. Current status/diff and source hashes are stored under `artifacts/final/git-status.txt`, `tracked.diff`, and `source-manifest.json`. No unrelated user change was staged.

### Research journal

A sanitized English note, containing no model data, raw traces, credentials, or nonpublic source, is retained at `~/.local/share/aeonthic-research/cache-verification.md`. The connected MCP rejected writes with `research:write`; the authorized local-owner OAuth fallback registered document `a3d1ba80dce749f9b4b272d8b7ec9123`. Synchronization status and the final draft revision are recorded below after verification. No independent CLI draft was created and no public publishing was invoked.


Post-serializer verification evidence:

- `artifacts/final/whole-graph-fixed/report.json`: PASS, 8 runs / 4 Paged pairs on M2, both F16/Q8_KV and Graph ON/OFF, window=32, page=16. Full logits, token IDs, and canonical state byte mismatches=0. Graph ON logs each contain two `CUDA graph warmup complete` events and zero warmup resets, followed by the remaining repeated single-token calls; Graph OFF logs contain none. This separately exercises capture/replay with cache mutation without scheduler observers.
- `artifacts/final/memcheck.log`: CUDA 13.5 sanitizer exit 99 because SM70 is unsupported. This is a tool limitation, not a memory-safety pass. `artifacts/final/memcheck-12.log`: configured-generation `/usr/bin/compute-sanitizer --tool memcheck --error-exitcode 99 build/bin/test-kvbits-ops`, CPU and CUDA operator checks PASS, `ERROR SUMMARY: 0 errors`, exit 0.

- `artifacts/final/backend-paged.log`: freshly reproduced **211/211 PASS**, CUDA0, exit 0. The original report count is now backed by a current retained log.
- Research document revision `edc432cd3decfb5a1129bc0b31967b421bc493e283e389b09195187d7e2193e7` is synchronized to DEV.to article **5393220**. Status verified `state=synced`, matching `synced_revision`, and `verified_published=false`. This is an unpublished downstream draft, not a public post.

- `artifacts/final/restore/report.json`: **PASS**, 8 runs on M1 with window=32, page=128, both cache types. For each type, OFF/ON canonical state files are byte-identical; OFF->ON and ON->OFF restore logits match the corresponding saved-run logits exactly. Four restore-direction checks total, mismatch=0. Exact command arrays, controlled environment, and each exit=0 are recorded in the report. These are bounded restore tests, not the complete malformed-state/adapter-change matrix.
- Final process inspection: no GPU compute process remained from this session. No service, training process, or other worker was stopped. The failed malformed fixture was removed by the passing sidecar regression. Preserved failure artifacts remain local evidence.
- Final source review and `git diff --check`: no whitespace errors. No additional source change followed the successful whole-graph/restore/operator checks; only this report and evidence inventory were updated.

Final decision: **BLOCKED**, with the identity/horizon/precision-plan requirement marked FAIL and external training/quality prerequisites marked BLOCKED. Runtime correctness repairs above are reviewable and validated within their stated scope. No completion commit or push was made because the original mandatory acceptance criteria are not all satisfied. The next action is to supply/agree the production model/codec identity contract and the missing trained/evaluation assets, then close the explicitly listed unverified gates; do not repeat unchanged passing matrices or implement optional optimizations as a substitute.
