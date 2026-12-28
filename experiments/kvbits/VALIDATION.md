# 검증 및 벤치마크 명세

## 현재 수행한 검사와 수행하지 않은 검사

수행: GGUF metadata/tensor inventory(읽기 전용), 작은 RoPE F32 tensor 읽기, 기존 `test-gemma4-loop` no-alloc load 3건(M1/M3 성공, M2 unknown architecture), 기존 `test-paged-attn-zero` CPU PASS, 소스/공식 구현 조사. KVBits codec, kernel, inference, quality, V100 throughput는 수행하지 않았다. 기존 binary의 no-alloc 성공은 모든 weight load/inference 성공을 뜻하지 않는다. 기록은 [evidence](evidence/)에 있다.

아래 명령은 Lumen 구현 단계의 검사 명세다. `KVBITS_*`, `--kvbits-*`, `--kvbits-suite`, `--kvbits-case`, `--kvbits-dump`는 제안된 미래 op/filter/옵션이며 아직 존재하지 않는다. test-backend-ops/test-kv-cache/test-gemma4-loop/kv-quality/llama-bench를 확장하고 production용 신규 CLI는 만들지 않는다. 실제 구현 인터페이스가 바뀌면 이 문서와 명령도 같이 갱신한다.

## 독립적인 세 oracle

| oracle | 비교 | 통과 방식 |
| --- | --- | --- |
| A: 수학 reference | F64/FP32 명시 decoded K/V vs 직접 code-space Attention | 합의된 numerical error bound; 원본 K/V 손실과 분리 |
| B: Paged parity | 동일 codec/type/plan에서 contiguous vs page resolver | 모든 code/Attention/logits/token byte mismatch=0 |
| C: 품질 baseline | 원본 FP16/Q8 cache vs codec | PPL/KL/벤치마크/copy 지표; lossless로 부르지 않음 |

A가 numerical tolerance를 통과해도 B는 byte 한 개 차이로 실패한다. B가 통과해도 C가 나쁘면 제품 지원 불가다. OFF+Paged와 OFF+nonpaged는 기존 arithmetic 차이를 진단용으로 측정하지만 본 B의 필수 bit gate로 대체하지 않는다.

## 재현 manifest

engine/compiler/CUDA/driver/SM/GPU UUID/clock/power/ECC, binary identity, codec/model payload identity, base/adapter/GEV version, Q/K/V dtype, quant rounding, FP16 cast, FP32 accumulation, GEMM algo/workspace, attention plan ID, graph state, tile/split, batch membership와 chronological event trace, page size/budget/layout seed, sink/recent/B, RoPE/horizon, sampler/RNG/template/token IDs를 JSON으로 저장한다. 주소는 diagnostics에만 저장한다. session마다 tensor names만으로 물리/논리 layer를 합치지 말고 `(reader,iteration,query_position)`으로 구분한다.

두 모드는 요청 순서, prefill chunk, sufficient capacity와 retry trace를 같게 맞춘다. allocator capacity가 달라 chunk가 변경된 실행은 parity pair가 아니다. 충분한 capacity에서 fragmented layout만 다르게 강제한 pair를 반드시 포함한다. out-of-memory rollback은 별도 테스트다.

## numerical reference 단계

- Encoder: actual source shapes(Full H2/d512, SWA H8/d256, optional V128), heterogeneous F_a, sparse index wrap, alias/replay, h source sum, e_bias, matrix scale, packed nibble를 검사한다. first/last/boundary/half tie/saturated/zero block 및 short B tail을 포함한다. FP32 h reference와 runtime plan의 차이, 그 차이로 pack code가 달라지는 빈도를 기록한다.
- Decoder: 모든 active index를 사용한 F64 decode, folded vs unfurled frame, mu/L/w/c의 inverse round-trip, disk orientation/runtime prepack을 검사한다. codec를 identity/full-rank로 만든 fixture는 compress 손실 없이 wiring을 검증한다.
- Attention: 같은 z로 explicit decode한 K/V와 latent Attention 비교. empty code, no exact, mixed exact, all-masked, zero probability x Inf, uniform 262K, extreme logits, GQA2/8, code width512..8192, head dimension128/256/512, unequal K/V, cyclic wrap을 포함한다. NaN/Inf는 별도 실패다.
- RoPE: Full factor1/1e30 256-vector, SWA base10000, actual model.get_rope_params와 동일 n_rot/partial layout, p=0/1023/32767/131071/262143, position jump, shift epoch 및 nonuniform delta를 비교한다. alpha=1과 1/sqrt(d)를 일부러 바꾼 negative fixture가 실패해야 한다.
- quantization: Q8 canonical CPU ref vs GPU bytes(66B/64), odd INT4 pack/unpack all16 levels, scale underflow/overflow/ties. Q8 values는 qs 계산 전 FP16 scale로 바꾸지 않는 순서를 검증한다.

초기 제안 A gate: FP32 correctness kernel은 fixture의 relative L2<=1e-5 및 max_abs<=1e-4, FP16 Tensor Core optimized path는 relative L2<=2e-3를 시작 기준으로 한다. magnitude가 큰 fixture에는 relative error와 absolute scale를 함께 보고하여 근거 없이 threshold를 넓히지 않는다. 이는 논문에서 대상 모델 성능을 검증한 기준이 아니라 프로젝트가 채택할 초기 기준이다. 실제 모델 출력/품질 gate도 따로 필요하다.

## Paged Bit-Exact 행렬

필수 dtype 각각 FP16, Q8_KV에서 아래 Cartesian coverage를 구성한다. full exhaustive 조합은 작은 synthetic shape, 실제 모델은 boundary pairwise+주요 장문 trace로 자원을 관리한다.

| 축 | 최소 케이스 |
| --- | --- |
| physical layout | identity, reverse, shuffled(seed 0..9), alternating holes, COW relocated tail |
| page size | 1,3,7,16,31,32,64,128 (기존 허용 범위) |
| lengths | 0,1,S-1,S,S+W-1,S+W,S+W+B-1,S+W+B, P-1/P/P+1, 1023/1024/1025, 32768/131072/262144 |
| prefill | single chunk, multiple same-sized chunks, multi-turn append, ubatch가 P/B/SWA window를 넘는 경우 |
| lifecycle | clear/reuse, prefix retain/attach/release, partial-page fork, branch divergence, seq_rm ranges, seq_keep, shift, divide의 명시 지원/거부 |
| sequence | B1,2,4,8; 길이 차이; 동일 prefix; 서로 다른 sequence cache canary |
| CUDA Graph | OFF/OFF vs ON/OFF(Paged 축), OFF/ON vs ON/ON; 실제 capture 확인 |
| readers | Full/SWA, shared source alias, replay 3회, Loop adapter와 GEV 포함 |
| recovery | capacity exhaustion, interrupted plan, malformed state/codec, prefix pin 중 clear, restore failure |

비교는 각 event 완료 및 stream sync 후 수행한다. lifecycle 이벤트 중 pack 전 pending 상태도 logical metadata와 exact bytes를 비교한다. 전체 generation만 비교하면 최초 divergence 원인이 사라질 수 있다.

canonical dump format에는 version/identity, source/reader/seq/token ordinal/visible+encode position/representation/dtype/shape를 먼저 쓰고 active little-endian tensor bytes를 붙인다. code는 물리 page ID를 제외하고 group/seq/token order로 정렬한다. raw padding은 deterministic zero 여부를 따로 검사한다. signed/unsigned byte 해석으로 code를 재정규화하지 않는다.

```
assert byte_length(A) == byte_length(B)
assert memcmp(A.code_bytes, B.code_bytes) == 0
assert memcmp(A.attn_bytes, B.attn_bytes) == 0
assert memcmp(A.logits_bytes, B.logits_bytes) == 0
assert A.token_ids == B.token_ids and A.text_bytes == B.text_bytes
```

host `cmp`는 실제 artifact 비교에 쓴다. `np.allclose`, norm threshold, 같은 argmax는 B 성공 조건으로 사용하지 않는다. mismatch report는 최초 seq/group/source/reader/pass/token/coordinate와 양쪽 hex bits, logical table와 kernel plan 차이를 출력한다. hash 일치만으로 검사 종료하지 않는다. 두 모드 자체의 repeated-run determinism도 10회 확인한다.

## 기존/향후 명령

기존 실행 가능한 읽기 전용 baseline 예:

```sh
build/bin/test-paged-attn-zero
build/bin/test-backend-ops -b CUDA0 -o 'PAGED_ATTN.*'
build/bin/test-backend-ops -b CUDA0 -o 'FLASH_ATTN_EXT.*'
```

이번 조사에서는 첫 명령만 실행했다. 후자 GPU 전체 검사, 모델 inference 및 훈련은 하지 않았다. backend 이름은 `--list-devices` 및 tool help로 다시 확인한다.

미래 구현용 독립 빌드 예(현재 작업에서 실행하지 않음):

```sh
cmake -S . -B experiments/kvbits/build-sm70 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_GRAPHS=ON -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build experiments/kvbits/build-sm70 --target test-backend-ops test-kv-cache test-gemma4-loop llama-bench llama-perplexity llama-kv-quality -j 8
experiments/kvbits/build-sm70/bin/test-backend-ops -b CUDA0 -o 'KVBITS_.*'
experiments/kvbits/build-sm70/bin/test-kv-cache --kvbits-suite paged-bitexact --kvbits-type f16 --kvbits-case all
experiments/kvbits/build-sm70/bin/test-kv-cache --kvbits-suite paged-bitexact --kvbits-type q8_kv --kvbits-case all
```

filter/옵션을 추가하기 전에는 이 두 test-kv-cache 명령은 유효하지 않다. suite가 fake reference 결과만 반환하지 않고 CUDA op가 실제 실행됐는지 backend trace를 검증한다. `GGML_CUDA_DISABLE_GRAPHS=1` 환경과 변수를 unset한 실제 graph capture 실행을 각각 비교한다. high-precision mode로 graph가 꺼진 경우 graph ON 통과로 기록하지 않는다.

모델 수준 기존 baseline 예(모델 위치는 M3, output은 새 artifact 경로):

```sh
build/bin/llama-bench -m /mnt/openwebui/AIKAR/Rocovite-Alpha/Rocovite-Alpha-it-Q4_0.gguf -ngl 99 -sm none -dev CUDA0 -fa on -ctk f16 -ctv f16 -p 512 -n 128
build/bin/llama-kv-quality -m /mnt/openwebui/AIKAR/Rocovite-Alpha/Rocovite-Alpha-it-Q4_0.gguf -ngl 99 -sm none -dev CUDA0 -fa on -ctk q8_kv -ctv q8_kv -p '다음 문장을 이어 쓰세요.' -n 128 -c 2048
```

현재 llama-bench는 자체 parser 및 `to_llama_cparams`에 Paged 옵션을 연결하지 않는다. Paged baseline은 기존 공통 arg를 쓰는 llama-cli/server로 측정하거나, 구현 단계에서 bench에 `--kv-paged/--kv-block-size/--kv-blocks`를 추가해야 한다. 공통 common/arg.cpp에 옵션이 있다는 이유로 bench도 지원한다고 가정하지 않는다. KVBits 버전에서는 기존 tool에 `--kvbits-codec <sidecar>`(제안)를 추가하고 `--kv-paged --kv-block-size 16`만 pair에서 바꾼다. Bit-Exact 검사용 model runner는 `test-gemma4-loop`에 codec/allocator/dump 옵션을 추가하여 전체 reader outputs/logits를 저장한다. 기존 `llama-extract-logits`는 distillation dataset 입력용이므로 raw bit audit tool로 이미 완성돼 있다고 가정하지 않는다.

## 모델 품질 gate

M1/M3를 각각 base identity로 평가하고 M2는 loader/GEV/Loop 지원 후 별도로 평가한다. Full/SWA/group budget/r_j, FP16/Q8 profile의 Pareto table을 만든다. greedy free-running과 seeded sampling, 장문 복사, multi-turn 및 장문 추론을 포함한다.

- heldout PPL 및 tokenwise KL/JS는 2K/8K/32K/128K/262K에서 기록한다. 초기 제안 gate는 matched baseline 대비 PPL 증가<=2%, 평균 KL<=0.05 nats/token이다. 데이터/샘플/신뢰구간을 고정하고 task 실패를 평균으로 숨기지 않는다.
- LongBench 공식 template/task별 score, RULER single/multi-needle 및 variable tracking, 검색 depth와 absolute position heatmap, repeat copy prefix/slips/perfect spans, 장문 추론/한국어 데이터 성능을 측정한다. 초기 aggregate retention>=98%, 개별 task 하락>5 percentage points는 조사/차단 대상으로 제안한다. baseline 점수가 0이거나 아주 낮으면 ratio를 사용하지 않는다.
- copy는 48/128/256-token span의 edit similarity와 첫 오류 위치를 기록한다. 32K 밖 source, 새로 생성되어 recent를 벗어난 source, horizon 말단을 포함한다. teacher-forced로만 통과시키지 않는다.
- 기존 `tools/lumen-heretic/evaluator.*`의 behavior_score/general_kl/same_top1/response_samples를 기존 dataset/template와 함께 연결한다. 특정 production Lumen dataset/자동채점 명령은 조사 중 확보하지 못했다. 해당 config는 구현 전 필요한 입력이며 임의 대체 데이터로 기존 평가 통과를 주장하지 않는다.

품질 threshold는 이 연구의 제안으로 versioned acceptance manifest에 고정할 값이다. 결과를 보고 threshold를 바꾸려면 실패 원인과 변경된 요구를 명시한다. 32K 통과를 262K 통과로 외삽하지 않는다.

## 성능 protocol

주요 baseline은 같은 frozen weights/placement의 기존 FP16, Q8_KV, 각 Paged OFF/ON이다. KVBits도 각 4조합을 측정해 8-cell 표를 채운다. V100 한 장의 KV group에서 시작한다. 16GiB OOM시 weights 일부 CPU offload를 양 baseline/candidate에 똑같이 적용하고 CPU 전송시간을 별도 기록한다. 다른 placement의 숫자를 speedup으로 나누지 않는다.

N=2K/8K/32K/128K/262K, B=1/2/4/8 및 capacity까지, exact KV type, r/r_j, prompt length distribution, page size/fragmentation, graph 조건을 sweep한다. 실동작 전체 모델이 못 맞으면 synthetic operator timing은 별도 표에 표시하고 OOM을 latency로 바꾸지 않는다.

prefill tok/s, TTFT, single/batched decode tok/s와 p50/p95 step latency, per-Attention kernel time, encode flush time와 amortized time, WK/WV projection, mask/mean, table upload/COW/allocator, peak allocated/reserved/live VRAM, code/exact/codec/scratch byte breakdown, capacity, graph capture/update/replay를 측정한다. warmup>=10, timed samples>=30 또는 긴 workload에서 명시한 반복 수, 독립 프로세스 3회, median/IQR를 보고한다. L2-warm 및 cache flush 실험은 별도다. flush 비용은 steady decode에 숨기지 않는다.

projection/encode를 빼고 attention만 측정한 결과는 end-to-end speedup이라고 부르지 않는다. `CUDA_KERNEL_DESIGN.md`의 theoretical DRAM/FLOP와 profiler 실측을 분리한다. 아직 검증하지 않은 bandwidth/occupancy 가설은 가설 열에 둔다. memory-only 개선이라도 보고할 수 있지만 CUDA 안정화 gate에서는 baseline 대비 latency 회귀를 명시해야 한다.

## 회귀 및 release 차단 조건

기존 OFF 상태의 test-kv-cache, PAGED_ATTN/write, FLASH_ATTN_EXT F16/Q8, state save/load, prefix/COW, server continuous batching/cancel/retry, context reuse, existing Loop replay 및 각 지원 모델을 실행한다. shared code를 건드리면 관련 실제 모델 또는 생성한 작은 fixture/slice로 coverage를 확보한다. 원본 모델을 수정하지 않는다.

byte mismatch 한 건, unknown/wrong model semantics, NaN/메모리 오류, stale prefix, rollback 오염, 실제 GPU 미실행, 미검증 장문 범위 enable은 release 차단이다. CUDA 안정화는 이 모든 gate와 장시간 multi-sequence soak를 통과하고 quality/performance report가 있어야 선언한다. 그 뒤에만 Vulkan 구현을 시작한다.
