# FP16 및 Q8_KV 연동 계약

## 현재 표현

`GGML_TYPE_F16`은 element당 2B다. `GGML_TYPE_Q8_KV=151`은 runtime-only이며 QK8_KV=64, block은 FP16 d와 signed int8 qs[64], 총 66B다. Q8_0와 다른 타입이다. ref quantization은 `amax=max(abs(x))`, `d=amax/127`, zero이면 id=0, `qs=clamp(roundf(x*id),-127,127)`다. scale을 FP16에 저장하지만 qs 계산은 원래 FP32 d에서 한다. 이 cast 순서를 바꾸면 byte가 달라질 수 있다.

기존 nonpaged `is_rowwise_kv_type`은 head row 단위로 shape를 잡고 constructor가 cache 영역 내 KV head 수 상수를 요구한다. Full/SWA가 iswa로 분리되어 Hkv=2/8 차이를 처리한다. Paged는 domain 내 K/V 타입 일치 및 head dimension을 검사하고 `paged_write`에서 quantize한다. 기존 nonpaged write와 별개의 quantization 경로를 KVBits 두 모드에서 그대로 쓰면 parity를 보장하지 못한다.

## 지원 표

| 외부 KV type | KVBits | Paged | runtime 의미 / 인수 기준 |
| --- | --- | --- | --- |
| FP16 | OFF | OFF | 기존 cache/FA 경로 유지, 회귀 baseline |
| FP16 | OFF | ON | 기존 paged 경로 유지, 기존 지원 범위의 회귀 baseline |
| FP16 | ON | OFF | canonical FP16 exact + independent INT4 group, contiguous allocator |
| FP16 | ON | ON | 위와 동일 codec/kernel, paged allocator; ON/OFF bytes 전부 동일 |
| Q8_KV | OFF | OFF | 기존 rowwise Q8/FA, 회귀 baseline |
| Q8_KV | OFF | ON | 기존 Q8 paged, 회귀 baseline |
| Q8_KV | ON | OFF | canonical Q8 exact + independent INT4 group, contiguous allocator |
| Q8_KV | ON | ON | 위와 동일 codec/kernel, paged allocator; ON/OFF bytes 전부 동일 |

OFF의 기존 미지원 조합(예: Loop+Paged)은 기존 오류를 유지하는 것이 하위 호환성이다. ON release에는 지정 Lumen 모델의 선행 loader/Loop 과제를 해결한 뒤 필요한 조합을 enable한다. FP16과 Q8 사이의 Bit-Exact는 요구하지 않는다. 기존 OFF Paged/nonpaged도 수치 차이가 있어 이들의 Bit-Exact를 소급 약속하지 않는다. Full/SWA 별도 타입 옵션은 descriptor별로 가능하지만 우선 표의 uniform type 조합부터 gate를 통과시킨다.

## 선택한 데이터 의미

외부 KV type은 exact tier와 canonical encoder 입력 경로를 결정한다. latent 자체는 codec 내부 INT4다. 이름을 Q8_KV+KVBits라 해도 INT4 bytes에 Q8 quantization을 다시 적용하지 않는다.

| 구성요소 | FP16 정책 | Q8_KV 정책 |
| --- | --- | --- |
| writer의 원래 activation | norm/RoPE 이후 graph activation | 동일, activation 계산은 KV 설정으로 변경하지 않음 |
| canonical write | 고정 round-to-nearest-even F32->F16 | 고정 Q8 ref 수식의 GPU 구현, 64-element block |
| sink/recent/SWA | 저장 F16, 읽기 F32 | 저장 Q8 bytes, 읽기 F32(dequant) |
| encoder input | 저장 F16을 F32로 해석; projection 입력에서 F16 cast 위치 고정 | 저장 Q8을 F32로 dequant; projection용 F16 cast 위치 고정 |
| latent | odd-grid INT4, matrix FP16+FP32 scale | 동일 packed 형식; codec weights/profile은 다를 수 있음 |
| accumulation | score/softmax/u/exact V/h FP32 | 동일 FP32 |
| output | reader dtype에 정해진 한 위치에서 cast | 동일 |

canonical write op는 storage adapter와 독립이다. 두 모드 모두 같은 함수가 contiguous scratch 또는 destination row를 쓰고, 페이지 scatter는 byte copy 또는 동일 op의 address resolver만 다르다. fused RoPE+quant이 canonical rounding을 바꾸면 enable하지 않는다. Q8와 F16 각각에서 source-ready 이후 읽는 값이 exact Attention과 encoder에 같아야 한다. source matrix scale 및 bias는 FP32다.

Q8_KV 기반 codec는 `Q8 round-trip -> latent projection -> INT4`이므로 원본 activation 대비 두 단계의 손실을 가진다. 이 선택은 cache-type의 의미를 명료하게 하고 기존 Q8 memory 이득을 exact 영역에 유지한다. full FP16 shadow를 영구 보관하지 않는다. 임시 B-token dequant scratch만 허용한다. encoder GEMM에 들어가기 위한 Q8->F32->F16 비용과 error는 별도 측정한다.

대안 `raw-input`은 writer activation을 곧바로 encoder에 보내며 recent를 Q8로만 유지한다. eviction 때 raw가 사라지므로 per-token partial h를 W 동안 저장하거나 raw shadow가 필요하고, input 시점과 flush 시점의 arithmetic도 달라진다. 초기 기본으로 채택하지 않는다. 실험 시 명시적인 별도 codec profile로 취급하고 memory 및 정확도 이득이 입증되어야 한다.

## calibration과 double quantization

FP16 learned codec을 Q8에 그대로 사용하면 input distribution, rounding tie, saturation 및 value norm 분포가 변한다. 손실이 작을 수 있지만 사전 보장하지 않는다. 같은 source E/D로 두 profile을 비교한 뒤 Q8-specific frame/calibration/healing이 필요한지 결정한다. codec header는 허용 exact type 목록과 입력 pipeline version을 담는다. 허용하지 않는 profile이면 조용히 재사용하지 않고 오류를 낸다.

실험은 동일 frozen base에 대해 (1) FP16 OFF, (2) Q8 OFF, (3) FP16+codec_F, (4) Q8+codec_F, (5) Q8+codec_Q를 비교한다. `KL(1||2)`는 Q8 손실, `KL(1||3)`는 FP16 기반 codec 손실, `KL(2||4/5)`는 Q8 baseline 대비 추가 codec 손실이다. KL은 더해서 분해할 수 없으므로 차이를 선형 error budget으로 취급하지 않는다. paired generation/PPL/copy 결과도 기록한다.

Q8 encoder의 kernel reference는 scale rounding, half underflow, signed zero, tie away-from-zero(roundf), clipping, nonfinite 입력 거부를 포함한다. odd latent quantization은 round-even으로 별도 명세한다. 같은 rounding 함수를 두 quantizer에 무심코 재사용하지 않는다.

## 메모리 이득과 혼합 Attention

Q8의 element당 payload는 FP16의 51.5625%다. INT4 group code는 양 정책에서 같은 byte 폭이므로 Q8의 추가 절감은 sinks/recent/SWA에 집중된다. 특히 대상은 25개 SWA layer의 bounded payload가 커서 Q8 exact가 유용하다. INT4 code에 또 Q8를 적용하면 크기가 오히려 늘고 의미도 달라진다.

혼합 Attention은 coded score와 exact F16/Q8 score를 하나의 normalization에 포함하고 coded u, code mass, exact V accumulator를 FP32로 유지한다. Q8를 전체 context F16 tensor로 확장하지 않는다. logical tile 내부에서만 dequant한다. 각 source geometry와 GQA mapping을 따라 읽으며 mode에 따라 기존 `fattn` 대 `pagedattn`으로 갈라지지 않는다. noncompressed SWA도 KVBits ON 두 모드에서 같은 exact-only path를 쓴다.

FP16/BF16을 혼동하지 않는다. V100은 native BF16 Tensor Core가 없으므로 공식 bf16 training/runtime default를 serving에 가져오지 않는다. V100 런타임 projection은 FP16 input/FP32 accumulate를 우선으로 하고 허용 범위를 넘는 scale은 loader 검증 및 FP32 reference로 확인한다.
