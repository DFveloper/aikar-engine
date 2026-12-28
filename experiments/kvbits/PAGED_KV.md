# Paged KV와 Bit-Exact 계약

## 현재 기반과 필요한 변화

`llama_kv_cache_paged`는 Full/SWA 두 `domain`, `std::map<logical,page> seqs`, `page{id,bitset<128> mask}`를 가진다. `llama_block_manager`의 physical block refcount, prepare의 candidate state, apply의 page copy, prefix_retain/attach/release를 재사용한다. device table은 `[2,max_blocks*ceil(P/32),n_seq_max] I32`이며 entry는 physical address base와 32-token validity mask를 표현한다. `update_table_page/rebuild_table_cache/set_table_input`은 dirty upload를 한다. 허용 P는 1..32,64,128이다.

현재 `get_can_shift=false`, seq_add/div 거부, Loop/shared-KV 거부, tensor `[d,P,2Hkv,npages]`, fused write+Attention op이므로 latent store에 그대로 적용할 수 없다. 기존 표와 refcount 알고리즘은 활용하되 payload를 layer별 K/V가 아닌 group별 latent 및 source별 exact pool로 분리한다. 기존 OFF 동작을 바꾸지 않는 새로운 memory composition을 만든다.

## 단일 논리 view, 두 storage adapter

```
sequence token record:
  token_id_in_cache (monotonic arrival identity), visible_position, encode_position
  source_ready bitmap, exact_slot_ref, code_ref[group], representation, valid, epoch

code pool[group]: I8 [row_bytes, P, n_physical_pages] (ggml ne order)
  row_bytes = align_up(ceil(r*bits/8),32)
logical block table[group,seq,logical_block] -> physical_page + validity + generation
```

INT4 active r는 짝수/64 정렬로 시작한다. unsigned nibble은 I8 tensor에서도 byte pattern으로 접근한다. padding은 0으로 초기화하지만 canonical dump는 active byte만 포함한다. per-token quant scale은 기본 odd-grid 형식에 없다. future codec가 scale을 추가하면 code record의 일부로 비교한다.

logical position과 arrival/token identity를 분리한다. shift 후 mask/causal/SWA는 visible_position으로 계산하고 latent는 encode_position으로 해석한다. page 번호는 logical ordinal 기준으로 매기며 position gap을 가진 토큰을 임의로 합치지 않는다. 기존 pos/P table을 재사용하는 경우 별도 position tensor를 필수로 공급한다. sparse position/seq_rm 후 hole은 mask=false이고 zero filler가 Attention에 들어가면 안 된다.

Paged ON은 table을 통해 `base+phys_page*page_stride+offset*row_stride`를 해석한다. OFF는 preallocated contiguous backing의 identity table을 만든다. 두 모드 모두 같은 resolver/read ABI와 같은 CUDA kernel binary를 사용하고 ON/OFF 전용 수치 template를 만들지 않는 것을 초기 목표로 한다. OFF에 identity page descriptor를 쓰는 것은 physical page allocator/COW를 사용하는 의미가 아니다. fixed virtual addressing block과 user page size를 분리하여 P가 1,3,16,31,32,64,128이어도 compute tile은 바뀌지 않게 한다.

## exact와 coded의 혼합

Full 그룹은 sink S개, 최근 W개 이상, 최대 B-1개 flush 대기 행을 exact로 보존한다. SWA는 window=1024에 맞춘 별도 exact tier다. sink라도 SWA visibility를 확장하지 않는다. 원본 K/V와 code가 동시에 존재하는 pending 행은 representation bit로 한 번만 attend한다.

토큰 t는 모든 canonical source writer가 끝나고, 그 토큰을 사용하는 현재 graph reader가 종료되고, recent에서 W개 이상 멀어진 뒤 encode 대상이 된다. flush block은 physical page와 무관한 `(sequence,logical_block_of_B_tokens)`로 결정한다. gather workspace `[B,H_a,d]`를 logical 순서로 채우고, tail은 zero pad하며 valid mask를 별도 기록한다. 페이지를 가로지르거나 exact ring이 wrap해도 같은 GEMM shape와 writer 순서로 encode한다. packing/scale/rounding은 `KV_FORMATS.md` 계약을 따른다.

기본은 S=4,W=128,B=16이며 exact capacity는 S+W+B-1이다. 비연속 removal 후 block 구성은 생존 토큰을 page별로 재묶지 않고 immutable token identity의 B-aligned 범위를 따른다. partial prefix 끝에서 flush를 강제하면 shared bytes가 달라질 수 있으므로 flush watermark와 exact frontier도 prefix 상태로 취급한다. 명시 flush API가 필요하면 양 모드에 동일하게 적용한다.

## 할당/해제/COW transaction

prepare에서 code, exact, staging, table, COW에 필요한 전체 page budget을 계산한다. 코드만 먼저 publish하고 exact allocation이 실패하는 상태를 만들지 않는다. 후보 상태로 refcount 및 slots/copies/dirty ranges를 만들고, 실패시 어떠한 live mask/watermark도 바뀌지 않게 한다. apply는 copy -> writes -> encode -> code validity publish -> exact retire 순서로 같은 stream에 배치한다. host refcount=0도 마지막 in-flight reader event가 끝나야 physical page를 재사용한다.

sequence fork는 immutable code page를 retain하고 exact frontier/ready bitmap/flush watermark도 snapshot한다. 일부 page를 수정/삭제하는 fork는 validity metadata를 sequence별로 보유하고 payload overwrite시 COW한다. partial-page copy는 quantized bytes를 그대로 복사한다. dequant/requant는 금지한다. prefix retain은 필요한 SWA history 및 exact frontier까지 pin한다. 동일 code를 한 sequence는 exact, 다른 sequence는 coded로 읽어도 되지만 같은 실행 trace를 비교할 때는 representation schedule이 같아야 한다.

prefix key는 token prefix뿐 아니라 model/codec/source map/RoPE/KV policy/adapter/position policy를 포함한다. 만료된 SWA가 없으면 이어쓰기 전에 필요한 prefix tail을 재계산한다. 이미 compressed prefix에서 잃어버린 exact frontier를 decoder로 복구해 exact라고 표시하지 않는다. prefix builder는 frontier 원본을 유지하거나 안전한 shorter prefix만 publish한다. shortening/rollback/speculative discard도 이 원칙을 지킨다.

공유 Page에 다른 sequence의 position metadata를 써 넣지 않는다. code payload는 immutable이고 visible position/epoch는 sequence-owned metadata다. prefix release, seq_rm, seq_keep, clear, state restore는 동일 refcount API를 통한다. fragmentation은 free list/partial tail/page retention으로 계측한다. compaction은 byte copy+table 교체만 수행하고 canonical arithmetic plan에 관여하지 않는다.

## Context shift의 제안: code를 다시 encode하지 않음

post-RoPE latent에 기존 `build_graph_shift`를 직접 적용할 수 없다. z에서 K를 복원해 shift 후 다시 encode하면 압축 오차가 누적되고 V까지 바뀐다. 위치를 다시 번호 매기는 것만으로도 post-RoPE residual 의미가 틀어진다.

각 토큰에 encode position p_e와 visible position p_v를 보존한다. source a의 회전/scale 연산을 R_a(p)라고 하면 원하는 shifted reconstructed key는 다음과 같다.

```
T_a(t) = R_a(p_v) inverse(R_a(p_e))
k_shift_hat = T_a(t) k_hat_at_encode
q_eff(t)^T = q^T T_a(t)
score = alpha * q_eff(t)^T [A_K z + bK + R_a(p_e)mu]
```

직교 stationary RoPE에서는 같은 delta의 토큰끼리 q_eff를 공유할 수 있다. source마다 frequency/factor/n_rot가 다르므로 동일 delta라도 source별 projection이다. value는 변하지 않는다. exact tier도 encode 당시 K를 저장하고 같은 q_eff 계약으로 읽으면 서로 다른 rounding의 in-place shift를 피할 수 있다. SWA mask는 p_v, mean 복원은 p_e다.

이 방법은 코드 데이터 불변과 양 Paged 모드 parity를 목표로 하는 설계다. 기존 OFF KVBits의 in-place rotate와 bitwise 같다는 보장은 요구하지 않으며 KVBits 두 모드에서 처음부터 동일 shift semantics를 쓴다. token별 nonuniform delta/seq_div는 projection 수가 늘어난다. 초기 correctness는 필요한 q_eff를 token/tile별 계산하고, 다음 단계에서 동일 transform epoch를 묶는다. epoch 그룹별 처리 때문에 softmax 순서를 바꾸지 않는다.

position-dependent scaling 또는 inverse가 불안정한 RoPE는 실제 transform contract를 검증하기 전 지원한다고 표시하지 않는다. 대안은 retained token IDs를 전체 재-prefill하는 느린 canonical shift다. 이때 hidden state 재계산이므로 원래 cache shift와 의미가 달라지는 점을 명시하고 별도 mode로 제공한다. 요구된 shift 기능은 numerical gate 통과 전 release 차단 항목이며 조용히 no-op/reencode로 대체하지 않는다.

## Bit-Exact의 정밀한 정의

고정 model/codec/input/KV type/device/compiler/driver/precision/kernel plan/batch trace/seed에서 allocator ON/OFF만 바꾼다. 다음 모두 `memcmp` mismatch count=0이어야 한다.

1. sequence/group/immutable token identity/coordinate 순서로 dump한 active compressed bytes와 quant metadata. 물리 page ID/slack/free payload는 제외한다. logical positions/valid/representation/frontier도 별도 동일성 검사한다.
2. 모든 logical Attention reader의 출력 dtype bit pattern. Full latent와 SWA exact-only를 모두 포함한다.
3. 각 decode 단계 및 요청된 모든 prefill 위치의 전체 vocabulary logits bit pattern. softcap/normalization 이후와 가능하면 직전도 저장한다.
4. token ID, emitted UTF-8 bytes, stop 위치 및 sampler 상태. greedy tie-break 및 seeded stochastic RNG 소비 순서를 고정한다.

동일 token만 나오는 것은 실패를 숨길 수 있다. tolerance, ULP threshold 또는 KL로 이 gate를 대신하지 않는다. +0/-0도 다르면 실패다. NaN은 동일 pattern이어도 invalid numerical result로 별도 실패한다. hash는 빠른 선별용이며 일치 여부 판정은 실제 bytes로 한다.

## 결정론적 연산 순서

초기 canonical plan C1을 다음처럼 version으로 고정한다. 추후 최적화 plan은 새 version이며 각 plan 안에서 두 모드가 bitwise 같아야 한다.

- sequence/reader/head별 work를 고정한다. Q/K/V GEMM, norm, RoPE, MoE/adapter, output projection 및 graph pruning 여부까지 양쪽 동일하다. 현재 nonpaged-only `prune_shared`와 Paged-only fusion이 KVBits ON 비교에 섞이지 않게 한다.
- encoder는 source ID 오름차순 FP32 합산, B=16 zero-padded logical gather, 같은 GEMM algorithm/output/peak scale 적용 순서다. float atomics로 writer를 scatter-add하지 않는다. 동일 source contribution은 한 producer만 쓴다.
- token compute tile=32 또는 64를 한 plan에서 고정한다. tile 시작은 logical ordinal 0 기준이다. page boundary, active physical page 수, allocator fragmentation이 tile/split을 결정하지 않는다. invalid lane은 양쪽 동일 mask와 reduction tree에 넣는다.
- code coordinate reduction은 같은 lane/warp shuffle tree, exp2 구현, FP32 accumulator, fma/cast 위치다. exact/code 점수를 모두 같은 logical token tile에 매핑한다. sink/recent를 별도 softmax한 후 독립적으로 합치지 않는다.
- initial two-pass plan은 전체 score의 tile max -> fixed binary max tree, exp2 및 sum의 fixed binary tree, code u 및 exact V sum의 fixed tree다. split 수/범위는 logical length와 kernel plan으로만 결정하고 ordered combine을 한다. page별 partial reduction은 금지한다.
- single-pass plan도 tile 순서와 split partial merge를 고정한다. two-pass와 single-pass가 서로 bitwise 같아야 하는 것은 아니다. Paged 옵션에 따라 plan을 바꾸면 안 된다.
- SWA는 같은 exact-only 커널로 양쪽 실행한다. Full에서 latent를 공유해도 SWA의 paged vs fattn 차이가 최종 logits를 바꿀 수 있기 때문이다.
- FP16 Tensor Core/projection cuBLAS algorithm, math mode, workspace, split-K 정책을 고정한다. atomic/heuristic nondeterministic GEMM은 제외한다. pointer alignment 별 algo 변경도 금지한다.

Graph ON/OFF 각각에 Paged ON/OFF를 비교한다. Graph와 eager 사이도 같은 plan이면 byte 일치를 추가 회귀 목표로 두되, 필수 결과는 각 조건 내 Paged parity다. batch membership/SM/compiler가 다른 실행 간 bitwise portability를 주장하지 않는다.

## 반증 중심 검증

[VALIDATION.md](VALIDATION.md)의 property matrix를 실행한다. byte mismatch 발생시 Qcur부터 source writes, h source partial, packed code, q_lat/mean term, tile scores, max/sum, u/mass, V projection, layer output, logits 순서로 첫 차이를 찾는다. allocator table dump를 computational trace와 나란히 저장한다. 같은 byte code라도 결과가 다르면 pack 문제가 아닌 reduction/dispatch/shift/metadata 문제다. 코드가 달라지면 Attention tolerance를 넓히지 말고 write/encoder plan부터 고친다.
