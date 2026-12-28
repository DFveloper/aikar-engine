# Codec 학습과 배포 워크플로

## 재사용과 선행 조건

공식 [heal.py](https://github.com/hashgrid-labs/kvbits/blob/fc751bd765354a0b58c81af2ec67a7637b8071bd/kvbits/heal.py), `shared.py`, `calib.py`, `codes.py`, `cache.Codec.from_heal`를 기반으로 frame/PCA/ridge/STE/KL 및 fold/export를 확장한다. 새 optimizer/전체 학습 프레임워크를 만들 필요가 없다. 그러나 공식 구현은 config의 단일 H,d,theta, layer별 독립 writer와 Qwen/Llama Attention hook을 가정하므로 현 Gemma/Lumen에 바로 실행할 수 없다.

필요한 확장은 source/reader adapter, 이종 shape, alpha=1, Full/SWA mask, proportional/partial RoPE, tied raw K/V 및 norm, repeated reader/first-pass writer, GEV/adapter preserved forward다. codec는 source별 E/D를 갖고 공유 reader별 query metric을 집계한다. W_O가 pass/adapter에 의해 변하면 실제 reader transform의 metric을 수집하거나 empirical output sensitivity로 대체한다. 단순 base W_O metric만 쓰는 ablation은 명시한다.

지금 이용 가능한 것은 GGUF 3개다. 대응하는 HF checkpoint와 Lumen training forward는 확인하지 못했다. 기존 미커밋 `convert_gguf_to_hf.py`를 수정하거나 신뢰성 검증 없이 학습 baseline으로 쓰지 않는다. 이번 조사에서 모델 변환/학습은 하지 않았다. 다음 구현자는 동일 frozen weights와 adapter를 읽을 수 있는 offline loader 또는 검증된 HF 원본을 준비해야 한다. GGUF에서 dequant한 weight로 학습하면 teacher도 동일 양자화 weight여야 한다. 다른 BF16 base로 codec을 학습한 뒤 Q4_0 GGUF와 같다고 가정하지 않는다.

V100 16GiB 두 장의 존재는 확인했으나 26B를 FP16으로 올리는 데 약 52GB 이상이 필요해 단일 V100에 맞지 않는다. codec 학습 자원은 별도 계획이 필요하다. quantized frozen-base loader, CPU offload 및 여러 장/큰 GPU를 비교하되 변환/훈련시간을 측정 전 단정하지 않는다. runtime은 PyTorch/Triton 불필요, offline 학습 환경에만 허용한다.

## 재사용 라이선스 확인

고정 revision의 [LICENSE](https://github.com/hashgrid-labs/kvbits/blob/fc751bd765354a0b58c81af2ec67a7637b8071bd/LICENSE)는 `MIT + NO CLAUDE License (MITNC-1.0)`, SPDX `LicenseRef-MITNC-1.0`이다. 표준 MIT로 간주하지 않는다. 원문에는 Anthropic/Claude 관련 제외 및 제3자 제공 제한, notice와 제외 조건의 downstream 유지 조항이 있다. 위 재사용 계획은 사용 주체/도구/배포 경로가 해당 조건을 충족하는지 확인한 뒤 진행하는 조건부 계획이다. 이 문서는 법적 허용이나 다른 라이선스와의 양립성을 확정하지 않는다. 복사/수정/학습 산출물 배포에 필요한 원문 고지와 적용 범위를 먼저 정하고, 조건이 맞지 않으면 해당 공식 코드 재사용을 진행하지 않는다.

## 1. teacher와 capture reference

모델별 base payload identity, tokenizer/template, recurrent/GEV semantics, environment override, attention scale 및 RoPE를 고정한다. M2 loader 지원 이전에는 backbone-only 실험을 M2 전체 모델 통과로 기록하지 않는다. `llama-eval-callback`의 cb_eval 및 기존 graph callback 지점을 재사용하는 dump 확장을 계획한다. source별 post-norm/post-RoPE K, post-norm V, 모든 reader Q, reader output과 logits를 logical 위치/iteration과 함께 수집한다. 임의 신규 executable 대신 기존 평가 도구 옵션을 확장한다.

teacher는 우선 각 exact KV type의 현재 OFF baseline이다. 단, 수치 kernel 차이와 codec 오차를 분리하기 위해 같은 canonical Attention 커널의 uncompressed reference도 같이 둔다. official healing은 teacher에서 얻은 KV를 고정해 reconstructed cache로 student forward를 돌리는 surrogate를 포함한다. 실제 autoregressive cache drift를 자동으로 해결하는 학습이라고 해석하지 않고 free-running generation으로 별도 확인한다.

capture schema: K `[N,H_a,dK_a]`, V `[N,H_a,dV_a]`, Q `[N,Hq_j,dK_a]`, encode/visible position `[N]`, source ID/reader iteration, KV-type canonical bytes 및 FP32 view. per-sequence samples와 content split을 보존하고 page 배치는 training feature로 쓰지 않는다.

## 2. 데이터와 frame

한국어/영어 일반 문서, 대화, 코드, 긴 문서 연결, 사실 검색, copy, 장문 추론을 섞고 라이선스/출처/seed 및 tokenizer token IDs를 기록한다. train/dev/test는 문서 및 passage 기준으로 겹치지 않게 한다. LongBench/RULER 테스트 prompt로 codec를 조정하지 않는다. Lumen 기존 behavior dataset은 별도 holdout으로 둔다.

초기 통계는 공식 방식의 여러 4K chunk를 낮은/middle/high position에 배치해 시작하되 target source/reader 수에 맞춰 N을 늘린다.

1. canonical FP16 또는 Q8 write/read pipeline을 통과시킨 K/V에서 inverse RoPE mean mu를 구한다.
2. reader별 alpha-scaled Q second moment와 output sensitivity로 LK/LV를 만든다. 동일 writer의 모든 반복 reader를 집계하며 `adaptive_kv=false`라도 Q 분포는 반복마다 다를 수 있다.
3. eigenvalue floor, wK/wV, c를 구하고 train/dev residual 및 saturation을 출력한다.
4. global PCA -> local cyclic bucket residual PCA -> ridge D -> pseudo-inverse E -> quant spread 보정 -> quantized-code decoder refit를 수행한다.

covariance/eigensolve는 FP64/FP32, 저장 frame은 충분한 정밀도로 유지한다. M1/M3 metadata가 같아도 weight payload identity를 확인 전 같은 codec를 공유하지 않는다.

## 3. KL healing, QAT, STE

모든 base weights, LoRA/Loop/GEV weights를 freeze하고 E/D 및 필요 bias만 trainable로 둔다. teacher/student mask, scale, KV representation, sink/recent flush 정책이 runtime과 같아야 한다. loss는 `mean KL(p_teacher || p_student)`이며 logits의 softcap 및 temperature를 teacher와 맞춘다. output vocabulary partition/GEV output이 따로 있으면 별도 metric을 유지한다.

odd INT4 rounding을 forward에서 적용하고 STE로 gradient를 통과시킨다. FP16 projection, peak scale, Q8 round-trip과 probability cast를 QAT/validation에 포함한다. official `Pair.round`, `step_grads`, `kl_grad`, coordinate-normalized Adam을 재사용한다. 초기 후보는 수백 step으로 Pareto 선별 후 수천 step으로 healing하고 loss 안정화/heldout 개선으로 결정한다. 공식 L4의 시간/step을 V100/MoE 학습시간으로 인용하지 않는다.

학습 sample 마지막 1/4을 이전 32-256 token span으로 채우는 repeat-copy를 기본 후보로 한다. random contiguous offset만 사용하면 긴 상대 거리와 horizon 말단 source가 부족하다. source region과 repeat tail 사이 position jump를 넣고 각 source/query position histogram을 검사한다. source가 holdout tail near horizon에도 실제 나타나야 한다. teacher-forced KL과 free-running copy slip은 함께 기록한다.

## 4. context horizon

| 목표 | 초기 training position 후보 | 검증 |
| --- | --- | --- |
| 32K | S_pos=36864부터 시작 | 0..32768와 continuation 말단 source/query |
| 128K | 128K보다 큰 margin, 실제 RoPE 지원 검증 | random gap + 실제 128K contiguous run |
| 262144 | target+generation+repeat-source margin | 원모델 허용 범위 및 runtime override와 함께 검증 |
| 262K 초과 | 별도 base RoPE 정책/학습 profile | 지원 확인 전 비활성, 품질 미보장 |

margin은 고정 +4K 법칙이 아니다. 훈련 길이 T, repeat source 범위, 최대 생성 길이를 반영한다. metadata context=262144를 넘는 position을 학습할 때 base의 extrapolation 자체를 codec 오차와 분리해 보고한다. position jump는 long-range angle calibration에는 유용하지만 실제 긴 문맥의 누적 hidden state/attention entropy를 대체하지 않는다. 32K 통과 후 128K,262K contiguous closed-loop를 따로 수행한다.

## 5. FP16/Q8 profile 선택

`KV_FORMATS.md`의 5-arm ablation을 수행한다. 먼저 codec_F를 FP16 train하고 Q8에서도 평가한다. Q8 input error가 남으면 동일 초기 frame을 Q8에서 재추정하고 codec_Q를 별도 healing한다. 하나의 codec가 두 profile 품질 gate를 모두 통과하면 header에 둘을 허용하고 배포를 단순화한다. 아니면 별도 artifact를 제공한다. FP16/Q8 결과 간 Bit-Exact는 요구하지 않으며 각 profile 내 Paged parity만 필수다.

teacher logits를 저장해 offline KL을 계산하면 대형 weight forward를 줄일 수 있지만 student forward 및 gradients는 여전히 필요하다. cached teacher dataset만으로 end-to-end healing이 완료되는 것은 아니다. 최소 데이터 기반 linear fit만 성공하면 MSE-init 단계라고 명확히 기록한다.

## 6. fold/export와 로딩

권장 초기 배포는 immutable 별도 GGUF codec 파일이다. 원본 GGUF를 수정하지 않고 독립 codec를 교체/비교할 수 있다. weights_only=False torch checkpoint를 runtime이 직접 읽게 하지 않는다. offline exporter가 검증된 숫자 tensor와 metadata만 GGUF로 변환하고 C++ loader가 bounds/type/shape/version를 검사한다.

| 저장 방식 | 이점 | 비용/선택 |
| --- | --- | --- |
| sidecar GGUF | 원본 유지, codec_F/Q 및 budget/horizon 별도 version, 기존 GGUF loader 재사용 | base hash 연결 필요; 초기 권장 |
| 모델 내 GGUF tensors/keys | 단일 파일 배포, metadata 동기화 | 큰 모델 재배포, 모델 hash 변화; 안정화 후 새 배포 artifact만 생성 |

제안 key는 `kvbits.version`, `kvbits.model_identity`, `kvbits.input_pipeline`, `kvbits.precision_plan`, `kvbits.horizon`, `kvbits.group.*`, `kvbits.source.*`, `kvbits.reader.*`다. tensor는 group e_bias, source E_f/sE/mu, WK/WV 및 sK/sV/bK/bV, explicit active index와 RoPE factors를 저장한다. version1은 수학 matrix와 디스크 ggml operand의 orientation을 다음처럼 고정한다.

| 연산 | 수학 row-vector matrix | GGUF operand ggml ne | operand의 행렬 원소 |
| --- | --- | --- | --- |
| encoder x E | E=[F_a,r_a] | [F_a,r_a] | A[out,in]=E[in,out] |
| query q A_K | A_K=[H,dK,r_a] | [dK,r_a,H] | A[h,out,in]=A_K[h,in,out] |
| value u A_V | A_V=[H,r_a,dV] | [r_a,dV,H] | A[h,out,in]=A_V[h,in,out] |

`ggml_mul_mat(A,X)`는 A의 ne[0]를 입력 폭으로, ne[1]를 출력 폭으로 사용한다. 따라서 수학 matrix를 단순 ne 순서로 복사하지 않는다. runtime CUDA batched GEMM/prepack은 load시에 한 번 만들 수 있고 `[r_a,dK,H]` 또는 `[dV,r_a,H]` 같은 다른 ne view를 사용할 수 있지만 header/dump에 디스크 layout과 구분해 기록한다. exporter/loader/reference의 원소 단위 round-trip 테스트를 필수로 둔다.

loader는 dimension product overflow, index 중복/범위, source cycle, group retention, nonfinite scale, zero inverse norm, model/adapter mismatch, invalid Q8 head multiple, unsupported horizon/RoPE를 allocation 전에 거부한다. codec ID는 prefix/state key에도 포함된다. runtime 학습/JIT/download 없이 local artifact만 로딩한다.

## 공식 학습 재현 명령과 미래 산출물

다음은 공식 checkout과 지원 HF 모델에서만 유효한 실제 CLI 예다. 현재 지정 GGUF에 그대로 실행 가능한 명령은 아니다.

```sh
python3 -m kvbits.heal train --model Qwen3-4B --seq-len 4096 --steps 1200 --lr 0.002 --r 4096 --r-layer 1536 --global-vars 256 --levels 16 --cyclic --pos-jump --s-pos 36864 --repeat 1024 --name sector1536_probe
```

Gemma/Lumen adapter 준비 후 동일 training loop에 manifest 기반 입력을 붙이는 명세를 만들고, `frame`, train curve, holdout results, code byte fixture, folded codec GGUF, numerical export round-trip report를 남긴다. 이 작업에서 위 명령을 실행하지 않았다. Lumen의 첫 학습 gate는 HF/engine exact Q/K/V/output/logits가 올바른 모델 의미로 대응한다는 검증이다.
