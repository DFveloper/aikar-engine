# CUDA 커널과 V100 비용 모델

## 실제 재사용 지점

`ggml/src/ggml-cuda/fattn.cu`는 `ggml_cuda_flash_attn_ext*` dispatch, Volta Q8 sparse 선택 및 dimension별 mma/vec/tile specialization을 갖는다. `mma.cuh`에는 Volta permutation/MMA primitive가 있다. `pagedattn.cu`의 write, table lookup, GQA head grouping, split partial combine 및 `ggml_cuda_op_paged_attn`를 참고한다. 기존 FA op의 K/V tensor가 latent decoder라는 사실을 숨기지 말고 별도 latent op로 dispatch한다. exact-only SWA도 KVBits ON일 때 같은 op/plan으로 양 storage adapter를 처리한다.

새 연산 이름은 제안이다: `KVBITS_ENCODE`, `KVBITS_PACK`, `KVBITS_ATTN` 또는 명시적 encode/pack과 Attention phase ops. ggml.h/ggml.c의 constructor/type checks, CPU reference, backend support query, CUDA dispatch, graph properties 및 CMake source 등록이 함께 필요하다. runtime code는 I8 packed tensor이며 Q4_0 연산으로 dispatch하지 않는다. host opaque pointer만 op_params에 숨기지 않고 code/exact/table/positions/codec tensor의 lifetime과 dependencies를 scheduler에 보인다. GGML_MAX_SRC를 넘으면 projection/score/reduce/value를 분리하거나 validated descriptor tensor를 사용한다.

## SM70 구현 순서와 precision

1. correctness-first scalar/vector FP32 kernel로 pack, mean, score, max/sum, u, exact V를 분리한다. fixed logical tile/split plan을 사용한다. correctness reference는 F64/FP32 host 및 explicit decoded K/V다.
2. B=16 encoder와 query/output projection을 FP16 input/FP32 accumulate GEMM으로 구현한다. `ggml_mul_mat`와 backend cuBLAS/Volta mma infrastructure를 재사용하되 algorithm/workspace 고정을 검사한다. batch query projection은 `[Hkv,B*G,dK] x [Hkv,dK,r_j]`, value는 `[Hkv,B*G,r_j] x [Hkv,r_j,dV]`다.
3. code scan을 vectorized nibble unpack + shared staging으로 최적화한다. baseline과 같은 logical reduction tree를 유지하는 최적화부터 시작한다. tree를 바꾸면 새로운 plan으로 양 모드 모두 전환하고 quality/parity를 재검증한다.
4. online variant와 Tensor Core score/value GEMM은 별도 plan으로 비교한다. SM70에서는 synchronous global->register->shared load를 사용한다. cp.async, ldmatrix(SM75+), TF32, native BF16, 최신 m16n8k16 가정을 사용할 수 없다. 기존 `mma.cuh`의 SM70 지원 경로 또는 WMMA m16n16k16 계열 FP16/FP32를 우선 검토한다.

V100의 FP16 Tensor Core를 쓰기 위해 signed INT4 Tensor Core 명령이 필요하지 않다. packed code를 FP16으로 unpack하고 matrix multiply한다. WMMA fragment layout을 일반 contiguous array로 가정하지 않고 기존 primitive의 lane mapping을 따른다. 작은 B에서는 projection이 GEMV에 가까워 Tensor Core padding 낭비가 크므로 vec vs batched GEMM을 실측한다.

## packed load와 sector wrap

u0=byte&15, u1=byte>>4, z=2u-15이다. 0x6400 half-bit OR 후 1032를 빼면 u-8을 만들 수 있다. odd map의 2와 +1을 projection/bias에 fold하는 최적화는 value 측 mass를 동일하게 보정해야 한다. 특히 FP16 rounded probability를 쓰면 `sum(p_rounded)`를 추적해야 상수 nibble offset이 잘못 상쇄되지 않는다. 처음에는 명시적 z 변환으로 검증하고 bit trick은 모든 16 nibble/tie/flat-softmax 시험 후 추가한다.

code row는 32B 이상 정렬, global g 및 local b는 64 nibble 단위다. `I_a`를 byte-index global segment와 최대 두 개 ring segment로 미리 표현한다. 토큰 32/64, code byte width 64/128 단위 tile을 warp별 coalesced load한다. 물리 page가 바뀌어도 tile lane의 logical token과 arithmetic 위치는 그대로다. address만 table에서 해석한다. page가 3/31 token처럼 compute tile과 안 맞아도 vector load가 page 밖을 읽지 않도록 row별 경계 검사한다.

Q8 exact read는 66B block alignment를 존중한다. 64 packed 값마다 FP16 d를 FP32로 바꾸며 F16 backing cache를 영구 생성하지 않는다. write quantizer와 read/encoder quantizer는 `KV_FORMATS.md`의 순서를 공유한다. GQA의 동일 code/decoder를 여러 query head가 재사용할 수 있으나 head별 probability는 다르다.

## two-pass와 single-pass 비교

| 항목 | two-pass | single-pass online |
| --- | --- | --- |
| score | code 스캔 후 S[B,Hq,N] 저장 | tile scores를 즉시 normalize |
| code read | 이상적으로 active code 두 번 | resident tile을 score/value에 재사용하면 한 번 |
| softmax | 고정 global max/sum, 구현 쉬움 | m,l,u의 tile별 rescale 및 fixed split merge |
| scratch | score와 split u, N에 비례하는 score | score matrix 제거, split u는 남음 |
| accumulator | pass2 coordinate별 타일로 잘라 관리 가능 | head 수 x r_j FP32 u가 계속 살아 있음 |
| 위험 | score read/write traffic, launch 수 | registers/spills/shared memory/occupancy |
| 용도 | 초기 SM70 기준 구현 | 검증 후 성능 후보 |

online 업데이트는 `m'=max(m,max(s_tile))`, `a=exp2(m-m')`, `l'=a*l+sum(exp2(s-m'))`, `u'=a*u+sum(exp2(s-m')*z)`다. exact V numerator 및 code mass도 같은 normalization 기준으로 갱신한다. split의 m/l/u/mass/exactV를 고정 tree로 merge한다. 첫 코드가 없는 경우, exact-only, 전체 masked, sink dominate, uniform 262K를 별도 처리한다. invalid probability=0인 lane의 Inf V를 곱해 NaN을 만들지 않는다.

Tensor Core probability FP16 cast는 아주 작은 확률을 소실할 수 있다. 공식 online의 probability scaling 아이디어는 참고 가능하지만 상수 2^13이 모든 horizon/score 범위에서 안전하다고 가정하지 않는다. FP32 probability scalar reference 대비 flat softmax 및 extreme logits를 검증한 뒤 precision profile에 고정한다. 최적화와 Paged의 bit parity는 별개다.

## register/shared memory와 occupancy 계산

예를 들어 H_tile=16,r_j=1536의 u만 `16*1536*4=98,304B`다. 384 thread면 thread당 FP32 u 64 register, 같은 크기 q_lat까지 상주하면 128 register가 필요하고 임시 register가 추가된다. 159 register/thread면 384*159=61,056 32-bit register로 64K register budget 대부분을 소모한다. 실제 allocation granularity를 반영한 occupancy는 ptxas/occupancy API로 구한다. 작은 thread 수가 무조건 유리하지 않다.

32-token x 768-byte code tile은 24KiB이고 double buffering은 48KiB(패딩 제외)다. unpacked FP16 tile은 `32*1536*2=96KiB`라 다른 scratch와 공존하기 어렵다. SM70에서 register에 전부 unpack하지 말고 byte tile에서 warp별 partial unpack을 검토한다. query head tile 2/4/8/16과 code width 512/1024/1536/2048의 sweep이 필요하다.

V100은 [NVIDIA 자료](https://developer.nvidia.com/blog/nvidia-ampere-architecture-in-depth/)상 shared memory가 최대 96KiB/SM이며 실제 block opt-in 한도는 device query로 확인한다. 이 호스트의 Vulkan 제한과 CUDA 한도를 혼동하지 않는다. [V100 datasheet](https://images.nvidia.com/content/technologies/volta/pdf/tesla-volta-v100-datasheet-letter-fnl-web.pdf)는 peak memory 900GB/s를 제시한다. 둘 다 achieved bandwidth나 현재 clock 측정값이 아니다.

Split-K는 B=1의 부족한 CTA를 채우지만 U scratch/merge와 rounding을 늘린다. 현재 pagedattn은 target_blocks/shape/SM별 heuristic으로 split을 고른다. 새 plan은 logical N/B/head/SM 및 precision만으로 결정하고 physical page/free budget와 독립시킨다. canonical tree를 공유하면 split count를 page size에 맞출 필요가 없다. q_eff shift epoch 증가가 batched projection 비용에 미치는 영향도 별도 sweep한다.

## 대상 모델의 정량 비용: 이론적 추정

단일 Full reader는 Hq=16,Hkv=2,dK=dV=512, r_j=1536이다. 아래 payload read는 모든 query head가 같은 loaded cache를 이상적으로 재사용하고 추가 split 재읽기가 없다는 낙관적 하한이다. 실제 DRAM은 CTA/head 재읽기 및 L2 hit에 따라 다르다.

| Full layer의 과거 token당 | FP16 baseline | Q8_KV baseline | KVBits two-pass | KVBits resident online |
| --- | ---: | ---: | ---: | ---: |
| KV/code payload B | 4096 | 2112 | 1536 | 768 |
| score+weighted-value FLOP | 32768 | 32768 + dequant | 98304 + mean | 98304 + mean |
| code 폭/기존 d 비 | 1 | 1 | 3x scan FLOP | 3x scan FLOP |

baseline FLOP=`2*Hq*N*(dK+dV)`; latent scan=`4*Hq*N*r_j`다. projection은 query+value 합 `2*Hq*r_j*(dK+dV)=50,331,648 FLOP/reader/step`이다. Full 5개면 약 251.7MF/step, encoder 평균은 `2*sum F_a*r_a=31.46MF/new-token`, B=16 flush는 약 503MF다. source별 bias/mean/quant 및 exact 작업은 추가다.

32K, Full 5 reader, B=1의 이상적 수치는 다음과 같다.

| 항목 | bytes 또는 FLOP |
| --- | ---: |
| 기존 FP16 Full payload read | 640 MiB/step |
| 기존 Q8 Full payload read | 330 MiB/step |
| code two-pass payload read | 240 MiB/step |
| code online payload read | 120 MiB/step |
| WK+WV FP16 parameter read | 30 MiB/step (E 제외) |
| E parameter read | 30 MiB/flush, 이상적 평균 1.875 MiB/step |
| two-pass score write+read 최소 | 20 MiB/step (F32 S, 16 heads, 5 reader) |
| 기존 Full Attention scan | 약 5.37 GF/step |
| latent Full scan | 약 16.11 GF/step + RoPE mean |

따라서 Q8 대비 two-pass의 이상적 payload 절감은 90MiB지만 projection/E/score를 포함하면 약 38.125MiB만 남는다. normalization workspace, exact rows, u partial, gather, decoder scale, cache write 등은 여전히 빠져 있다. 각 head CTA가 code를 재읽으면 이 이득도 사라질 수 있다. 논문의 BF16 기준 2.67x를 V100 Q8 대비 속도라고 부르면 안 된다. code가 모든 head에 공유되는 반면 기존 GQA KV도 8개 query에 재사용된다는 점을 공평하게 계산한다.

Full grouping만 해도 SWA Attention 비용은 제거되지 않는다. SWA는 Q8 기준 `25*1024*4224=103.125MiB`의 ideal decode payload가 있고 기본 exact kernel의 성능 변화도 측정해야 한다. M2에서 예상 Full 11회 reader이면 scan과 projection read/FLOP는 11/5배, encoder와 저장 payload는 그대로다. alias decoder matrix가 L2에 남는지는 실측사항이다.

roofline 추정은 `t >= max(actual_DRAM/BW_eff, executed_FLOP/FLOPS_eff)`에 launches, projections, encode, table update, reduction을 더한다. peak 900GB/s를 적용한 240MiB scan 최소 시간 약 0.28ms는 실제 latency 예측이 아니다. baseline weights/MoE routing/CPU offload가 decode를 지배할 수도 있다. Nsight의 DRAM bytes, L2 bytes, register/local loads, occupancy와 CUDA event 구간을 함께 기록한다.

## 최적화 gate

ptxas `-v`로 registers, spill load/store, stack, static/dynamic shared memory를 shape별 기록한다. Nsight Compute가 V100과 설치 버전에서 지원되는지 먼저 확인하고, 미지원이면 CUDA event와 지원 profiler/counters를 사용한다. zero spill은 목표이지 모든 shape의 전제 조건이 아니다. spilling online이 느리면 two-pass를 유지하거나 active width/head tile을 줄인다. online이 느리다는 이유로 codec 품질 gate를 건너뛰고 rank를 줄이지 않는다.

CUDA Graph는 pool/scratch 주소 고정, table 내용 업데이트, encode/nonencode event 의존성, graph property 추적으로 검증한다. runtime malloc/JIT/host sync를 captured path에 넣지 않는다. build는 SM70을 명시하고 최신 SM80 path가 없어도 기능이 동작해야 한다. Vulkan 지원을 위한 subgroup 제약을 이 CUDA layout/kernel에 강요하지 않는다.
