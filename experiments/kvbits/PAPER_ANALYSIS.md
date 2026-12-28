# 논문 및 공식 구현 분석

## 자료 고정과 재현 범위

[논문 v1](https://arxiv.org/html/2612.40502v1)의 1-6절(방법, 실험, ablation, 관련 연구, 제한사항)을 조사했다. 공식 구현은 [fc751bd](https://github.com/hashgrid-labs/kvbits/tree/fc751bd765354a0b58c81af2ec67a7637b8071bd)로 고정한다. 아래 수식은 codec 계약을 설명하기 위한 일반화이며, 현재 엔진의 이종 head와 scale에 맞게 재유도했다. 공식 코드의 단일 `H,d,theta` 가정을 그대로 복제하지 않는다.

v1은 Qwen3-0.6B/4B 및 Llama-3.1-8B의 32K 품질과 two-pass Triton을 다룬다. 최신 저장소에는 Qwen3-32B, SM80+ online CUDA와 다른 capacity 결과가 추가됐다. v1의 two-pass 결과를 최신 online CUDA 측정과 섞으면 안 된다. 대상 Gemma 4, Lumen 4 및 V100에 대한 결과는 이 자료들로 입증되지 않는다.

## 표기와 준비 변환

row-vector 표기를 쓴다. 고유 KV writer를 a, reader를 j, 토큰 수를 T, KV head를 H_a, K/V dimension을 dK_a/dV_a, 그룹 총 latent를 r, reader active width를 r_j=g+b_j로 둔다. 그룹 입력 폭은 F_a=H_a(dK_a+dV_a)다. key는 norm과 RoPE 이후, value는 모델의 V norm 이후 값이다. reader의 Attention scale은 alpha_j다. Gemma 4의 alpha=1을 반드시 유지한다.

key의 pre-RoPE mean과 Attention metric은 다음과 같다.

```
mu[a,h] = mean_t inverse(R_a(p_t)) k[t,a,h]       [H_a,dK_a]
A_K[a,h] = sum_{reader j using a} sum_{GQA heads} E[(alpha_j q)^T(alpha_j q)]
A_V[a,h] = sum_{reader j using a} sum_{GQA heads} W_O[j,h,g]^T W_O[j,h,g]
L_K = sqrt(A_K), L_V = sqrt(A_V)                 [H_a,d,d]
```

공식 `calib.value_metric`, `calib.collect`, `codes.sqrt_metric`, `codes.remove_rope_mean`가 대응한다. reader 집계는 기존 공유 KV와 반복 query 분포를 고려한 본 설계의 확장이다. eigenvalue floor를 평균 eigenvalue의 1e-4 수준으로 두어 inverse가 폭주하지 않게 하고, floor 및 energy scale을 codec에 기록한다. RoPE가 비직교 scaling을 가지면 transpose 대신 inverse가 필요하다.

```
y[t,a] = concat(wK_a vec((k[t,a]-R_a(p_t)mu_a)LK_a),
                wV_a vec(v[t,a] LV_a))                         [T,F_a]
c_a = mean_t y[t,a]                                             [F_a]
```

wK/wV는 K/V block의 energy를 정규화한다. whitening은 단순 데이터 covariance whitening과 다르며 query 및 output projection이 만드는 오차 metric이다. 원래 K/V와 최적 reconstruction 사이에는 이미 손실이 있다.

## 선형 encoder/decoder와 sector

```
E_a: [F_a,r_a], D_a: [r_a,F_a]
h_t = e_bias + sum_a scatter(I_a, x[t,a] E_f[a])       [T,r], FP32
z_t = Q_M(h_t)                                        [T,r]
y_hat[t,a] = z[t,I_a] D_a + c_a
Q_M(h) = clip(2*round_even((h+M-1)/2)-(M-1), -(M-1), M-1)
```

E_f는 LK/LV 및 w를 fold한 matrix이고 x는 mean을 뺀 K와 V다. e_bias는 `-sum scatter(c_a E_a)`다. h의 writer 합산은 고정 순서다. 공식 `Codec.encode_layer_into`는 FP16 GEMM/FP32 output 뒤 FP32 scale과 index_add를 사용한다. 초기 PCA/ridge와 healing은 `heal.Pair.start_band`, `Pair.encode_layers`, `Pair.read`에 있다.

Global 좌표 `[0,g)`는 모든 writer가 공유하고, local ring `[g,r)`에서 각 writer/reader가 b개를 읽는다.

```
s_a = g + (64*round_even(a*(r-g)/(64*A))) mod (r-g)
I_a = [0,g) union { g+((s_a-g+i) mod (r-g)) : i=0..b_a-1 }
```

공식 `cache.band_slices/band_indices`는 64-nibble 정렬과 cyclic wrap을 구현한다. 배포 시 index 배열을 저장해 언어별 round 차이를 없앤다. 전체 r=4096, g=256, b=1280, active=1536은 참고 후보일 뿐이다. 그룹이 5개 writer인 대상 모델은 원 논문의 28-36개 writer와 redundancy가 다르다. reader가 공유하는 source를 새 writer로 중복 합산하지 않는다.

M=16이면 z는 {-15,-13,...,15} odd-grid다. 이는 signed two's-complement INT4 {-8,...,7}과 다른 codec이다. unsigned nibble u=(z+15)/2를 사용하고 `packed[t,c]=u[t,2c] | (u[t,2c+1]<<4)`로 저장한다. 메모리 `[B,T,r/2]` uint8, inner byte contiguous다. code axis를 `[even | odd]`로 재배열한 WK/WV와 짝을 맞춘다. 공식 `decode_kernel.pack`, `_nibbles`, `halves`가 대응한다. latent에 별도의 token별 scale이 없는 odd-grid 형식이며 matrix peak scale은 FP32 별도 저장한다.

## 직접 latent Attention의 정확한 의미

decoder 및 inverse frame을 fold한 source/head별 matrix를 A_K `[H,dK,r_j]`, A_V `[H,r_j,dV]`, bias bK/bV로 정의한다.

```
k_hat[t,h] = z[t,I] A_K[h]^T + bK[h] + R_a(p_t) mu[a,h]
v_hat[t,h] = z[t,I] A_V[h]   + bV[h]
q_lat = alpha_j q A_K[h]                          [B,Hq,r_j]
s[t] = q_lat z[t,I]^T + alpha_j q bK[h]^T
       + alpha_j q (R_a(p_t)mu[a,h])^T + mask[t]
p[t] = exp(s[t]-m) / sum_all_visible exp(s-m)
u = sum_coded p[t] z[t,I]                         [B,Hq,r_j]
o_code = u A_V[h] + mass_code bV[h]               [B,Hq,dV]
o = o_code + sum_exact p[t] v[t]
```

exp2 커널에서는 score 전체에 log2(e)를 곱한다. 공식 `decode_kernel.layers`는 alpha=1/sqrt(d)를 고정 fold하므로 Gemma에 그대로 쓰면 안 된다. cV bias에 곱할 것은 coded 확률질량이며 1이 아니다. key의 상수 cK는 exact/code 혼합에서 code 쪽에만 적용되므로 softmax에서 무조건 지울 수 없다. mean의 pair별 `A cos(p omega)+B sin(p omega)` 보정도 score에 넣는다. nonrotary 부분은 항등 회전이다.

위 등식은 실수 산술에서 reconstructed K/V와 latent Attention 사이의 대수적 등식이다. 원본 K/V와 reconstructed K/V가 동일하다는 뜻도, FP16/FP32 연산 재배치가 bitwise 같다는 뜻도 아니다. 공식 `tests/test_decode_kernel.py`, `tests/test_online.py`는 허용 오차를 쓰므로 본 작업의 Paged Bit-Exact gate를 대신하지 못한다.

## sink/recent 및 block encoding의 시간 의미

`cache.KVBitsCache`는 `kx/vx[L,B,H,sinks+window,d]` 및 `Zp[B,max_len,r/2]`를 갖는다. 초기 prefill은 exact Attention을 실행하면서 layer별 h를 누적해 마지막 layer에서 pack한다. decode에서는 layer 0 진입 시 오래된 16-token block을 flush한 후 exact ring에 새 K/V를 쓴다. 모든 writer의 값이 존재한 과거 토큰만 encode할 수 있다. 초기 prompt 이후 multi-token prefill은 `_update_layer` assertion으로 제한되므로 continuous batching/chunked prefill을 지원한다고 가정하면 안 된다.

공식 flush는 window의 일부를 block 단위로 미리 압축할 수 있다. aikar 설계는 최근 최소 W개를 exact로 남기고 W+B-1 용량을 두는 독립 정책을 택한다. flush 정책도 학습과 런타임에서 일치시켜야 한다. sink/recent의 exact는 codec 손실이 없다는 의미다. Q8_KV 정책에서는 원본 FP16에 대한 quantization 손실은 남는다.

## 학습과 검증 해석

`heal._build_frame`은 여러 position offset의 calibration을 수집한다. `Pair.start_band`는 global PCA 후 local 128-variable bucket residual PCA, ridge decoder 및 inverse encoder/refit를 만든다. raw depth 전체 tensor를 만들지 않고 writer별 projection을 합치는 구조를 재사용할 수 있다.

`heal.Pair.round`는 forward에서 odd quantization, backward에서 STE를 쓴다. 1/2-bit에서는 clamp된 gradient를 사용한다. `step_grads`, `kl_grad`는 frozen teacher와 coded student의 next-token KL을 줄이며 E/D만 학습한다. `train`의 coordinate-normalized Adam은 coordinate scale 차이를 보정한다. `repeat`는 마지막 구간을 이전 32-256-token passage로 채우고 `positions`는 tail offset 및 gap을 만든다. source-position 분포와 query-source 거리 분포를 함께 학습해야 한다.

논문의 MSE-only 및 block-skipping ablation은 teacher-forced 지표가 free-running copy 품질을 보증하지 못함을 보여준다. INT4가 다른 bit 폭보다 유리하다는 결과 역시 해당 모델/예산에서의 경험적 결과다. LongBench와 RULER, recall phase A/B를 각각 보아야 하며 baseline도 copy를 틀릴 수 있다. 32K 품질, 128K kernel timing, 262K 품질은 서로 다른 주장이다.

## 최신 online CUDA와 이식 한계

[공식 online 설계](https://github.com/hashgrid-labs/kvbits/blob/fc751bd765354a0b58c81af2ec67a7637b8071bd/docs/online-softmax.md) 및 `_online_cuda.cu`는 cp.async, FP16 MMA, TF32 RoPE를 사용한다. `_load_online_cuda`는 compute major<8이면 반환하며 d=128 및 특정 r_layer에 특화된다. V100에는 native BF16/TF32/cp.async가 없다. 최신 online은 two-pass와 bitwise 동등하지 않다고 공식 문서도 명시한다. 최신 kernel을 그대로 SM70에 빌드하거나 Paged OFF에는 two-pass, ON에는 online을 택하면 요구를 충족하지 못한다.

고정 revision은 표준 MIT가 아닌 `LicenseRef-MITNC-1.0`이다. 재사용 조건은 CODEC_TRAINING의 라이선스 절을 따른다. 라이선스 원문은 [LICENSE](https://github.com/hashgrid-labs/kvbits/blob/fc751bd765354a0b58c81af2ec67a7637b8071bd/LICENSE)를 Lumen이 실제 재사용할 revision에서 재확인하고 copyright notice를 보존한다. 학습 알고리즘과 numerical reference를 재사용하고, 런타임은 GGML/CUDA C++로 구현한다. Python/Triton JIT를 serving 의존성으로 추가하지 않는다.
