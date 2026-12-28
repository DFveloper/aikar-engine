# Lumen 단계별 구현 계획

## 실행 원칙과 공통 명령

이 문서는 작업 지시 명세이며 이번 연구에서 엔진 파일을 수정하지 않았다. 아래 새 file/함수/op/test option은 모두 제안이다. 기존 파일에서 확장할 실제 심볼은 ARCHITECTURE의 경로 지도를 따른다. 각 단계는 검증 보고서 후 다음 단계로 진행한다. 단계 1의 lumen4moe 지원은 기능 누락을 해결하는 선행 작업이며 실제 export semantics 확보 전 단순 alias를 추가하지 않는다.

미래 독립 build는 `experiments/kvbits/build-sm70`을 사용한다. 명령의 `test-kv-cache --kvbits-suite ... --kvbits-case ...`는 기존 test runner에 추가할 옵션이다. M1/M2/M3는 MODEL_ANALYSIS의 절대 경로이고 CODEC/TOKENS/DATA는 새 artifact manifest에 지정할 입력이다. 준비되지 않은 파일을 placeholder로 대체해 통과시키지 않는다.

```sh
cmake -S . -B experiments/kvbits/build-sm70 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_GRAPHS=ON -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build experiments/kvbits/build-sm70 -j 8
```

기존 build와 미커밋 변경은 보존한다. 신규 production executable을 추가하지 말고 기존 arg/context/bench/test 도구를 확장한다. 실제 엔진 구현을 시작하는 후속 작업에서만 소스 변경을 수행한다.

## 1. 모델 계약 및 기존 memory 기준선 확정

- 목적: 실제 모델 의미와 KV 수명/geometry를 확정해 잘못된 codec 설계를 방지한다.
- 대상: `llama-arch.cpp::llm_arch_from_string`, `llama-model.cpp::create_memory`, `llama-model-loader.cpp::get_key/get_arr`, `llama-hparams.cpp::kv_source`, `gemma4.cpp::load_arch_hparams/load_arch_tensors`, `llama-adapter.cpp`의 recurrent loader. M2 지원을 위한 model adapter/GEV schema 검증은 별도 작은 변경 단위다.
- 방법/shape: 30 physical writer/Full5/SWA25를 descriptor로 내보낸다. M2의 core[6,24),passes3/66 reader 예상이 원 구현과 일치하는지 확인하고 GEV 410+decision2 및 recurrent157 tensor 의미를 매핑한다. M1/M3 Full `[T,2,512]`, SWA `[T,8,256]`, Q16, alpha1, RoPE factor를 기준 fixture로 보존한다. writer alias 및 iteration을 별도 ID로 기록한다.
- 선행: 이 연구 evidence, M2 export/학습 구현 또는 포맷 계약. 없으면 M2 지원은 blocker로 유지하고 generic/M1/M3 연구는 진행할 수 있다.
- 테스트: 기존 `test-gemma4-loop MODEL OUT 0 8 4 0 layer 0 1` no-alloc(OUT은 새 artifacts 경로). 이어 실제 source/reader callback audit, 단일/3-pass output을 권위 있는 M2 reference와 비교한다. metadata만으로 forward를 검증하지 않는다.
- 통과: 모델 모두 올바른 loader/adapter/GEV를 거치고 source map/geometry/RoPE/reader visits가 reference와 일치한다. M2의 새 loader 실패를 숨기는 fallback이 없어야 한다.
- 예상 문제/조사/대안: lumen4moe 등록 자체가 없음. alias로 해결하지 말고 exported tensor contract를 확보한다. 별도 `lumen4moe` adapter가 필요하면 base graph를 재사용하고 GEV 의미를 보존한다. authority reference가 없으면 release Lumen 지원 차단 사유로 기록한다.

## 2. 오프라인 codec 및 numerical reference 준비

- 목적: engine kernel과 독립된 encoder/decoder/Attention oracle를 만든다.
- 대상: 공식 `calib.py`, `heal.py::Pair.start_band/round/step_grads`, `cache.py::Codec.from_heal` 및 offline Gemma/Lumen adapter(후속 학습 작업). 엔진 capture는 기존 `llama-eval-callback`/graph callback을 확장한다.
- 방법/shape: Full F=2048/source5, candidate r2048/4096/8192, g128/256, active512/1024/1536/2048; FP16/Q8 round-trip input을 각각 수집한다. source별 E `[2048,r_a]`, WK `[2,512,r_a]`, WV `[2,r_a,512]`, mu `[2,512]`. F64 explicit reconstruction와 direct latent Attention fixture를 만든다. M2는 모든 repeat query metric을 포함한다.
- 선행: 단계1의 정확한 모델 계약, CODEC_TRAINING의 공식 코드 재사용 조건 확인, frozen training loader 및 학습 자원/데이터. 큰 HF base가 없으면 capture 기반 PCA/reference까지 먼저 완료하고 KL healing 미완료를 표시한다.
- 테스트: 공식 CLI 예는 CODEC_TRAINING에 있다. future `test-backend-ops -b CPU -o 'KVBITS_REF.*'`와 offline reference/export round-trip suite를 연결한다. reference에는 engine output을 그대로 expected로 복사하지 않는다.
- 통과: 수치 oracle A gate, odd quantization spec, model/KV profile identity 및 calibrated horizon이 fixture manifest와 함께 저장된다. free-running mini holdout으로 MSE-only 한계를 확인한다.
- 문제/조사/대안: 단일 H/d 가정, alpha=sqrt scale, BF16 default, Loop hook 누락. reader별 capture를 비교하고 adapter를 수정한다. V100 자원이 부족하면 offline 큰 GPU/CPU offload를 쓰며 runtime 의존성을 추가하지 않는다.

## 3. 범용 codec/group/store 구조와 로더

- 목적: model-specific 규칙과 storage/codec/연산을 분리한다.
- 대상: 제안 `src/llama-kv-cache-latent.h/.cpp`, `llama-memory.h`, `llama-model.h/.cpp`, `llama-context.cpp`, `common/arg.cpp`, 기존 GGUF loader; 필요한 CMake 등록.
- 방법/shape: immutable codec, source/reader/group desc, exact tier, store view 및 memory_i를 추가한다. payload I8 `ne=[row_bytes,P,npages]`, metadata I32/I64, h F32 `ne=[r,B]`; 디스크 matrix orientation은 CODEC_TRAINING에 고정한다. allocation product overflow와 index/source-map를 검증한다. early Paged branch 앞에서 KVBits 선택을 처리하고 OFF path는 기존 그대로 둔다.
- 선행: 1/2, manifest 및 sidecar version1 schema.
- 테스트: `test-kv-cache --kvbits-suite loader --kvbits-case all`(향후), truncated/malformed/mismatch codec 및 no_alloc memory estimator, ASan/UBSan host reference.
- 통과: valid codec load/save descriptor round-trip, invalid 입력은 allocation 전 정상 오류, OFF memory selection 동일, prefix/state key에 codec 포함.
- 문제/조사/대안: opaque descriptor가 graph dependency를 숨김, ggml max source 제한. validation된 descriptor tensor+phase op로 분리하고 cache pointer lifetime을 backend-visible tensor로 표현한다.

## 4. Gemma 4 및 Lumen 4 graph 연동

- 목적: 첫 writer와 반복 reader, Full/SWA, 실제 scale/RoPE를 보존한다.
- 대상: `src/models/gemma4.cpp`의 logical loop/Attention 분기, `gemma4-common.h`, `llama-hparams.*`, `llama-graph.h/.cpp::build_attn*`, 단계1에서 확정한 lumen4moe model adapter.
- 방법/shape: canonical source당 한 write, reader instance마다 Q 및 output route를 유지한다. all-writers-ready fence 이후만 code publish한다. Full5 group, SWA exact-only. repeated core의 additional K/V write 금지. 기존 nonpaged-only pruning 및 Paged-only graph 차이를 KVBits ON 두 경로에서 통일한다.
- 선행: 1-3. 초기에는 passthrough/identity codec reference로 graph wiring만 검증한다.
- 테스트: `test-gemma4-loop`의 future `--kvbits-dump` audit, `test-kv-cache --kvbits-suite model-map --kvbits-case all`; M1/3 physical30, M2 logical66 예상 및 authority reference output.
- 통과: writer 수/ready epoch, query source와 mask 일치, replay source alias 보존, 모든 reader output trace 누락 없음.
- 문제/조사/대안: 마지막 layer 전에 latent가 필요한 causal cycle, exact V를 K와 잘못 합침. 현재 chunk는 exact로 읽고 완료된 과거만 encode한다. special V reconstruction은 adapter에서 다룬다.

## 5. CUDA correctness-first nonpaged 구현

- 목적: SM70에서 math와 dtype pipeline을 검증한다.
- 대상: `ggml/include/ggml.h`, `ggml/src/ggml.c`, CPU backend reference, 제안 `ggml/src/ggml-cuda/kvbits.cu/.cuh`, `ggml-cuda.cu::compute_forward/supports_op`, CUDA CMake, `tests/test-backend-ops/attention.cpp`.
- 방법/shape: FP16 exact write + fixed B16 gather, E projection FP32 reference -> FP32 source sum -> odd pack. two-pass q_lat `[B,Hq,r_a]`, S `[B,Hq,N]`, u `[B,Hq,r_a]`, mass and exactV FP32. mean term actual RoPE, alpha1, no block skipping. exact-only SWA는 같은 kernel family로 처리한다.
- 선행: 2-4 및 source dtype reference. allocator는 contiguous로 시작하되 table resolver ABI를 이미 둔다.
- 테스트: `test-backend-ops -b CUDA0 -o 'KVBITS_.*'`, numerical A fixture, CUDA memory checker의 지원 도구로 invalid read/write 검사.
- 통과: A gate, finite outputs, all-masked/flat-softmax/Inf-zero-weight 처리, GPU 실행 trace, 10회 deterministic output.
- 문제/조사/대안: matrix transpose, exp vs exp2 scale, mean/cV mass, cast. phase별 dump와 explicit decoded reference로 찾는다. FP16 overflow면 peak scale 또는 FP32 fallback profile을 검토한다.

## 6. FP16/Q8_KV 및 block state 연동

- 목적: cache type 의미와 mixed exact/code Attention을 완성한다.
- 대상: latent memory writer, `ggml-quants.c::quantize_row_q8_kv_ref` reference, CUDA latent write/dequant/pack, graph metadata input, existing `examples/kv-quality/kv-quality.cpp` 확장.
- 방법/shape: Q8 row=66*(d/64)B/head, 64-block scale+qs canonical ordering; exact F16/Q8를 각 encoder input에 사용한다. r의 packed INT4 형식은 유지한다. sink S, recent W+B-1와 writer-ready/frontier를 sequence별 관리한다.
- 선행: 5 및 두 codec profile 또는 검증된 shared profile.
- 테스트: `test-kv-cache --kvbits-suite formats --kvbits-case all`, `test-backend-ops -b CUDA0 -o 'KVBITS_WRITE.*'`, quality 5-arm ablation.
- 통과: Q8 bytes CPU ref와 동일, FP16/Q8 각각 deterministic, input/scale/rounding metadata 정확, permanent F16 shadow 없음.
- 문제/조사/대안: 이중 양자화 품질 하락/변환 overhead. h/E/canonical bytes부터 비교하고 Q8-specific healing을 한다. raw-input 정책은 별도 profile와 메모리 계산 후만 도입한다.

## 7. Paged allocator와 전체 lifecycle

- 목적: fragmentation, prefix/fork/shift를 지원하되 math plan을 바꾸지 않는다.
- 대상: latent store, `llama-block-manager.*`, `llama-kv-cache-paged.*::prepare/apply/copy_page/prefix_*` 알고리즘 재사용, `llama-memory.*`, `server-context.cpp`, `server-task.cpp::server_resident_prefix_cache` 연결.
- 방법/shape: group code pages와 source exact pages에 refcount/COW 적용. logical table/position record/representation/epoch를 별도 저장한다. OFF는 identity address view, ON은 table view, 같은 kernel을 실행한다. B16 logical gather는 P1..128과 독립. staged allocation/copy/encode/publish/retire transaction을 적용한다. shift는 p_e/p_v와 q_eff 보정을 구현한다.
- 선행: 3/4/6. Loop+Paged의 기존 guard는 새 latent path에서 graph/lifecycle가 검증된 뒤 완화한다. 기존 OFF guard는 유지한다.
- 테스트: `test-kv-cache --kvbits-suite lifecycle --kvbits-case all`, fork/COW/partial prefix/removal/shift/state restore/allocator exhaustion 및 mixed sequence trace. 처음에는 synthetic/CPU로 transaction, 이어 CUDA로 동일 trace 실행.
- 통과: 데이터 격리, refcount leak=0, 실패 rollback, source alias 중복 없음, shift code bytes 불변, 모든 lifecycle에서 deterministic output. unsupported pos transform은 명시 오류이며 지원 완료로 세지 않는다.
- 문제/조사/대안: 오래된 prefix의 recent 원본 상실, latent reencode 손실, async free UAF. frontier pin/shorter prefix, event-based retire, epoch query projection을 사용한다. shift 계산 비용이 과하면 grouped epoch 또는 명시적 full re-prefill mode를 검토하고 의미 변경을 기록한다.

## 8. Paged Bit-Exact 인증

- 목적: 요구된 4개 결과를 실제 byte로 인증한다.
- 대상: `test-kv-cache.cpp`, `test-backend-ops/attention.cpp`, `test-gemma4-loop.cpp` dump/filter 확장, existing evaluation callback.
- 방법/shape: code `[seq,group,token,r/2]`, reader output, full vocabulary logits를 logical order의 canonical dump로 저장한다. Paged/table permutation만 바꾸고 kernel/projection/softmax/entire graph dispatch를 일치시킨다.
- 선행: 5-7, 양 dtype 및 M2 reference 지원.
- 테스트: VALIDATION의 Paged matrix, `test-kv-cache --kvbits-suite paged-bitexact --kvbits-type f16 --kvbits-case all`와 q8_kv, model runner pair dumps의 `cmp A.codes B.codes`, `cmp A.attn B.attn`, `cmp A.logits B.logits`, `cmp A.tokens B.tokens`.
- 통과: 전부 mismatch=0, NaN=0, repeated runs 동일. tolerance/같은 생성 토큰으로 대체 불가. graph ON/OFF 각각의 pair와 page size/layout 변경을 포함한다.
- 문제/조사/대안: split/page-dependent tree, GEMM heuristic, nonpaged SWA FA 경로, quant cast. 첫 phase divergence부터 수정한다. debug gather-to-canonical scratch로 address bug를 분리할 수 있으나 production에 전체 K/V 복원을 남기지 않는다.

## 9. SM70 CUDA 최적화 및 Graph

- 목적: Q8 FlashAttention을 기준으로 latency/memory 이득을 실제 측정한다.
- 대상: `kvbits.cu`, existing `mma.cuh`/cuBLAS wrappers, graph.cuh 및 `ggml-cuda.cu::ggml_cuda_graph_*`, bench phase instrumentation 및 `tools/llama-bench/llama-bench.cpp`의 자체 parser/to_llama_cparams에 Paged/codec 옵션 연결.
- 방법/shape: nibble bit trick, coalesced cyclic loads, GQA head tile2/4/8/16, r_a512..2048, batched projection, fixed Split-K를 sweep한다. two-pass와 online을 별도 plan으로 구현한다. persistent U 및 q_lat register/shared 크기를 ptxas로 기록한다. Graph는 고정 pool/table/scratch와 masked flush variant를 사용한다.
- 선행: 8. 최적화마다 A/B gate 재실행, 기존 OFF FA를 바꾸는 튜닝은 별도 변경 단위로 분리한다.
- 테스트: `test-backend-ops`의 performance mode는 실제 help를 확인해 사용하고, `llama-bench`에 codec 옵션 추가 후 matched baseline sweep. `GGML_CUDA_DISABLE_GRAPHS=1`/unset pair, ptxas -v, 지원 profiler counters.
- 통과: byte gate 유지, spill/occupancy 보고, end-to-end encode 포함 수치, regression 원인과 chosen plan 근거. online이 빠른 경우만 enable한다.
- 문제/조사/대안: latent accumulator spill, Tensor Core padding, BF16/TF32/cp.async 의존. SM70 synchronous shared staging, smaller head tile 또는 two-pass를 유지한다. 최적화 때문에 Vulkan 제약을 CUDA에 도입하지 않는다.

## 10. 장문 품질 및 capacity/성능

- 목적: 실제 서비스에 쓸 codec budget/horizon과 kernel plan을 선택한다.
- 대상: offline training profile, `llama-bench`, `llama-perplexity`, `llama-kv-quality`, `tools/lumen-heretic/evaluator.*` 및 외부 LongBench/RULER wrapper(실제 입력/버전 기록).
- 방법/shape: N32K/128K/262K 이상, B1..capacity, FP16/Q8 각8-cell 조합. copy/retrieval depth, generated tail, position horizon 및 Loop reader를 포함한다. memory는 code+exact+codec+scratch+page slack 분리한다.
- 선행: 2/8/9, 해당 horizon을 실제 학습한 codec, heldout datasets. 부족한 평가 자원/데이터는 blocker로 보고한다.
- 테스트: VALIDATION의 matched baseline command에 미래 `--kvbits-codec CODEC` 및 pair에서 `--kv-paged`만 변경. 데이터 위치와 dataset version/seed/tokenization을 별도 manifest에 실제 경로로 채운 후 실행한다.
- 통과: 품질 C gate 및 Bit-Exact B gate, 통계와 원시 output 보고, OOM은 OOM으로 보고. 262K의 base/codec 두 오차를 분리한다.
- 문제/조사/대안: 5-writer redundancy 부족, long-context copy 절벽, 16GiB capacity. r/g/b/W/B 재학습, horizon/source distribution 확대, matched CPU weight offload를 사용한다. 속도보다 품질을 먼저 보존한다.

## 11. 기존 기능 회귀와 배포 schema

- 목적: OFF의 하위 호환성, state/prefix 및 지속 서비스 안정성을 보장한다.
- 대상: tests/test-kv-cache.cpp, test-save-load-state.cpp, test-gemma4-loop.cpp, backend ops, server tests, codec/state loader 및 common argument validation.
- 방법/shape: OFF FP16/Q8/Paged4-cell 회귀, ON4-cell reuse/fork/restore/cancel/rollback; old snapshot에는 old parser, latent에는 new version. codec/profile mismatch는 transaction 전에 거부한다. unsupported multimodal/multi-GPU는 명시 지원 목록을 유지한다.
- 선행: 7-10. loader schema freeze.
- 테스트: `ctest --test-dir experiments/kvbits/build-sm70 --output-on-failure`, `test-backend-ops -b CUDA0 -o 'PAGED_ATTN.*'`, FA F16/Q8, existing host-state runner와 server cancel/prefix tests. 적절한 실제 모델 또는 immutable 원본에서 파생한 새 테스트 fixture 사용.
- 통과: 기존 지원 범위 회귀 없음, state mismatch에 기존 상태 보존, code/prefix isolation, memory errors=0. test skip은 pass가 아니다.
- 문제/조사/대안: graph reuse stale table, prefix key 누락, source alias weight 변경. epoch/key/graph fingerprint와 ownership trace를 대조한다. disable unsupported feature는 명시 임시 차단이며 필수 지원 완료로 간주하지 않는다.

## 12. CUDA 안정화 및 Lumen 인수 gate

- 목적: CUDA 구현의 release candidate와 Vulkan 시작 기준을 확정한다.
- 대상: CUDA/codec source 전체 diff, tests, documentation/report, serving runbook.
- 방법/shape: 장시간 fragmented multi-sequence soak, 메모리 누수, repeated prefix fork/divergence, cancel/retry, flush+Graph capture 전환을 반복한다. versioned codec와 kernel plan을 freeze한다.
- 선행: 1-11 모두. M2 loader/GEV 또는 필수 shift가 미완료면 완료 표시 금지.
- 테스트: 미래 `test-kv-cache --kvbits-suite soak --kvbits-case all`, 실서버와 matched replay, 모든 B/C gate 재확인. 24시간 soak는 권장 시작 기준이며 자원/샘플 수를 기록한다.
- 통과: 미해결 correctness blocker=0, 8-cell 검증표/Bit-Exact raw dumps/quality/perf report/지원 범위/실패 복구 가이드 존재. 사용자가 review 가능한 작은 논리 변경 단위로 정리하며 자동 commit/push는 하지 않는다.
- 문제/조사/대안: nondeterminism 간헐 재현. event/plan/identity/first mismatch를 보존하고 range bisect한다. 실패한 variant를 기본에서 제외하되 그 기능을 지원 완료라고 보고하지 않는다.

## 13. Vulkan 구현 및 검증

- 목적: 안정된 semantic/storage 계약 위에 Vulkan backend를 추가한다.
- 대상: `ggml/src/ggml-vulkan/ggml-vulkan.cpp`, `vulkan-shaders/paged_attn.comp` 및 제안 latent shader, shader CMake/dispatch, common backend ops tests.
- 방법/shape: generic INT4/codec schema와 logical resolver 공유, shader subgroup/shared layout은 별도 최적화. explicit FP32 accumulate와 fixed tree로 Vulkan 내부 Paged parity를 구현한다. CUDA와 backend간 bitwise 일치는 요구하지 않는다.
- 선행: 12 통과 증거. 그 전 Vulkan 기능 구현을 진행하지 않는다.
- 테스트: VULKAN_ROADMAP의 F16/Q8 and page parity, shared model quality/regression/perf. V100 subgroup feature와 FP16 storage/arithmetic을 runtime query한다.
- 통과: Vulkan 내 code/Attention/logits/token Paged mismatch=0, numeric A 및 quality C gate, capability별 명시 지원. CUDA의 성능/구조를 희생하는 통합 refactor가 없어야 한다.
- 문제/조사/대안: subgroup size, FMA/rounding, register pressure, shader precision. 독립 tile/descriptor layout 또는 two-pass를 사용하고 CUDA schema에 Vulkan-specific alignment를 강제하지 않는다.

## 단계 완료 보고 형식

각 단계에서 목적/변경 파일/codec 및 plan identity/실제 명령/exit status/실측 결과/raw artifact/미해결 항목을 기록한다. 앞 단계 gate 실패 상태에서 뒤 단계 timing이 빠르다는 이유로 완료 표시하지 않는다. 권장 순서와 달리 allocator ABI 및 deterministic plan은 3단계부터 미리 정해 7-8단계에서 전체 kernel을 다시 쓰지 않게 한다. CUDA 우선, 안정화 후 Vulkan이라는 순서는 고정이다.
