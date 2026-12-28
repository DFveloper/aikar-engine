# 로컬 모델 및 아키텍처 분석

## 조사 방법과 사실의 경계

GGUFReader(mode='r')로 메타데이터와 전체 tensor descriptor를 읽었다. 큰 weight payload 전체를 읽거나 hash/비교하지 않았다. `rope_freqs.weight` 1024 bytes만 별도로 읽었다. 모델 파일을 쓰기 모드로 열지 않았다. descriptor 비교는 weight 동일성 증명이 아니다. 각 파일의 size/mtime은 [model-1.json](evidence/model-1.json), [model-2.json](evidence/model-2.json), [model-3.json](evidence/model-3.json)에 기록했다.

| ID | 지정 경로 | 실제 general.architecture | bytes / tensor 수 | 현재 no-alloc load |
| --- | --- | --- | --- | --- |
| M1 | `/mnt/openwebui/AIKAR/Lumen-4-Pulsar/Lumen-4-Exp-Q4_0.gguf` | gemma4 | 14,324,738,176 / 608 | exit 0 |
| M2 | `/mnt/openwebui/AIKAR/Lumen-4-Pulsar/Lumen-4-MoE-Rocovite-Alpha-long01-GEV.gguf` | lumen4moe, base gemma4 | 14,537,864,384 / 1227 | exit 1, unknown model architecture |
| M3 | `/mnt/openwebui/AIKAR/Rocovite-Alpha/Rocovite-Alpha-it-Q4_0.gguf` | gemma4 | 14,324,738,176 / 608 | exit 0 |

M1/M3의 비-tokenizer 메타데이터와 모든 tensor descriptor(name/shape/type/offset/nbytes)는 동일하다. M1/M3는 F32 392, Q4_0 200, Q8_0 16개이며 M2는 F32 961, Q4_0 250, Q8_0 16개다. 파일 이름의 Q4_0는 KV 타입을 뜻하지 않는다.

## 공통 backbone metadata

모두 GGUF V3, physical block_count=30, embedding=2816, context_length=262144, Q heads=16, expert_count=128, expert_used_count=8, dense FF=2112, expert FF=704, RMS epsilon 약 1e-6, final logit softcap=30이다. per-layer input embedding은 0이다. `attention.shared_kv_layers=0`으로 metadata상 마지막 layer 공유는 없다. Full layers는 0-based 5,11,17,23,29이고 나머지 25개는 SWA다. SWA window=1024다.

| 구분 | Hq | Hkv | GQA | dK / dV | metadata n_rot | RoPE base | 독립 writer 수 |
| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: |
| Full | 16 | 2 | 8 | 512 / 512 | 512 | 1,000,000 | 5 |
| SWA | 16 | 8 | 2 | 256 / 256 | 256 | 10,000 | 25 |

전 레이어는 [layers-1.csv](evidence/layers-1.csv), [layers-2.csv](evidence/layers-2.csv), [layers-3.csv](evidence/layers-3.csv)에 있다. metadata와 현재 Gemma graph로 도출한 backbone 규칙이며 M2의 실제 실행을 측정한 표는 아니다.

## 실제 tensor와 Attention 의미

GGUF/ggml의 ne[0] 우선 shape를 사용한다. M1/M3의 SWA layer는 `blk.i.attn_qkv.weight=[2816,8192]`로 Q4096+K2048+V2048을 fuse한다. `attn_output=[4096,2816]`, Q/K norm=[256]이다. Full은 `attn_q=[2816,8192]`, `attn_k=[2816,1024]`, `attn_output=[8192,2816]`, norm=[512]이며 V projection tensor가 없다. `src/models/gemma4.cpp:573` 이후 raw K projection을 V로 사용한 뒤 K에는 learned RMS scale, V에는 unscaled RMS norm을 각각 적용한다. K는 그 후 RoPE를 거친다. 따라서 cached K와 V가 같다고 저장을 합치면 틀린다.

M2 SWA는 별도 Q `[2816,4096]`, K/V 각각 `[2816,2048]`을 갖는다. Full의 descriptor는 M1/M3와 같다. M2에는 `recurrent_adapter.*` 157개, `gev.*` 410개, `decision.*` 2개가 추가된다. 임의로 architecture 문자열만 gemma4로 바꾸면 adapter/decision이 빠진 다른 모델이 된다. 변환으로 우회하지 않는다.

## RoPE: 128과 512를 구분

세 파일의 `rope_freqs.weight=[256] F32`는 앞 64개가 1.0, 뒤 192개가 약 1e30이다. [실제 값](evidence/rope-1.json)을 보라. Full graph는 이 proportional frequency factor를 사용하며 SWA는 사용하지 않는다. `ggml-cuda/rope.cu`는 angle을 factor로 나눈다. Full은 512-dim NEOX 회전 중 128개 coordinate가 보통 크기의 회전을 하고 나머지는 매우 작은 회전을 한다. metadata n_rot=512를 n_rot=128로 임의 변경하면 Bit-Exact하지 않다. 이 설계에서는 실제 frequency vector와 RoPE parameters를 codec identity에 넣고 모두 유지한다.

`lumen4exp`라는 별도 현재 엔진 경로는 Full n_rot를 128로 바꾸고 V cache는 128, K tail로 V tail을 재구성한다(`n_embd_head_v_cache`, `build_attn_mha`). 하지만 M1의 general.architecture는 gemma4이므로 이 최적화/공유를 적용받는다고 계산하지 않는다.

## 반복 및 기존 KV 공유

M1/M3에는 recurrent metadata와 tensor가 없다. 기본 graph는 physical=logical=30, 기본 KV writer=30이며 공유가 없다. 환경 `KVSHARER_MAP`이나 외부 Loop adapter가 있으면 실행 구조가 바뀌므로 calibration/benchmark 환경에서는 해제하거나 별도 codec fingerprint에 포함한다.

M2는 core_start=6, core_end=24, default_passes=3, workspace_streams=4, adaptive_kv=false, coda_adapter=true를 선언한다. 현재 `looped_gemma4` graph 규칙을 적용한다면 `[0,6)` 1회 + `[6,24)` 3회 + `[24,30)` 1회, logical Attention=66, first-pass KV writer=30이다. core의 Full 11/17/23은 3회 읽으므로 Full reader는 11회, Full 고유 writer는 여전히 5개다. SWA reader=55회다. 추가 cache 3배는 필요 없다.

단, 현재 `llm_arch_from_string`은 `looped_gemma4` alias만 처리하고 `lumen4moe`를 등록하지 않는다. [load-2.log](evidence/load-2.log)에서 실제 거부를 재현했다. `lumen4moe`의 GEV decision과 반복 시점별 query/adaptation 의미는 이 checkout에서 실행 정의를 찾지 못했다. 위 66회와 메모리는 현 Gemma Loop semantics에 따른 예상이지 M2 실행 확인값이 아니다. Lumen은 원 구현/학습 export contract를 확인한 뒤 base/adapters/GEV를 보존하는 지원을 선행해야 한다.

현재 `llama_model::create_memory`는 recurrent_loop+Paged를 거부한다. `gemma4.cpp`도 adapter+Paged를 거부하며 `llama_kv_cache_paged`는 shared KV layer를 거부한다. 이 제약을 지우기만 해서는 replay/write/assertion 문제가 해결되지 않는다.

## 현재 KV 메모리 계산

아래는 FP16 양쪽 K/V, FA on, 공유 없음, 압축 없음 기준의 논리 payload다. Q8_KV는 64개+FP16 scale=66 bytes이므로 element당 66/64 bytes다. alignment/page/slot slack/graph scratch/model weight는 제외한다. M2는 로더 해결 후 first-pass replay를 유지할 때의 예상값이다.

| 영역 | FP16 B/token/layer | Q8_KV B/token/layer | 전체 layer B/token |
| --- | ---: | ---: | --- |
| Full: 2*(512+512) | 4096 | 2112 | 20480 FP16 / 10560 Q8 |
| SWA: 8*(256+256) | 8192 | 4224 | 204800 FP16 / 105600 Q8 |
| 모든 writer에 한 토큰 저장 | 225280 (220 KiB) | 116160 (113.4375 KiB) | SWA는 무한 증가하지 않음 |

긴 context N에서 실질 증가량은 Full의 20 KiB 또는 10.3125 KiB/token이다. SWA의 ideal live 비용은 200 MiB FP16, 103.125 MiB Q8다. 현재 `llama-kv-cache-iswa.cpp`는 SWA capacity를 `pad256(min(N,window*(unified?n_seq_max:1)+n_ubatch))`로 할당하므로 실제 reserve는 live보다 크다. `--swa-full`이면 30-layer 전체 크기가 N에 비례한다. non-FA transposed V는 최대 폭 padding도 확인해야 한다.

Paged는 Full/SWA 두 pool budget을 초기 예약하며 cache shape는 `[d,P,2Hkv,npages]`다. live page 수만으로 VRAM 절감을 주장하면 안 된다. 실제 reserve는 각 layer의 `ggml_row_size(type,d)*P*2Hkv*npages` 합과 page table `[2,max_blocks*ceil(P/32),n_seq_max] I32`, staging, refcount, retained prefix를 포함한다.

## 적용 후보와 압축률: 추정

초기 후보 G_full은 고유 Full writer 5개를 묶고 `(r,g,b)=(4096,256,1280)` odd-INT4를 저장한다. SWA는 기존 FP16/Q8_KV 유지한다. coded token=2048B, Full-only raw 비율은 FP16 10x, Q8 5.15625x다. 모델 전체에 72x를 적용할 수 없다. 참고 budget 1/2/4 KiB, active 512/1024/1536/2048을 실험하고 최적점을 정한다.

아래는 sinks+recent=132, N>132, exact SWA live=1024, slack=0, codec parameter 제외의 단일 sequence 계산이다. staging 및 W+B-1 정책의 최대 15개 추가 exact token도 제외한 비교용 하한 모델이다.

| N | FP16 baseline MiB | Q8 baseline MiB | KVBits/FP16 MiB | KVBits/Q8 MiB | payload 비율 FP16 / Q8 |
| ---: | ---: | ---: | ---: | ---: | --- |
| 32768 | 840 | 433.125 | 266.3203 | 168.1965 | 3.154 / 2.575 |
| 131072 | 2760 | 1423.125 | 458.3203 | 360.1965 | 6.022 / 3.951 |
| 262144 | 5320 | 2743.125 | 714.3203 | 616.1965 | 7.448 / 4.452 |

계산식: `M_base=N*full_bytes+1024*swa_bytes`; `M_code=(N-132)*2048+132*full_bytes+1024*swa_bytes`이다. 구현 메모리 표에는 이를 실제 page reserve와 분리한다.

이 후보의 E 및 decoder FP16 parameter는 `4*5*2048*1536=62,914,560 bytes=60 MiB`이고 scale/mean/bias는 추가다. 코드만의 savings가 codec parameter를 상쇄하는 coded 토큰 수는 FP16 약 3414, Q8 약 7391이다. Loop reader용 projection을 중복 저장하지 않으면 같은 source matrix를 재사용할 수 있다. query 분포는 모든 pass를 포함해 학습한다.

단일 전층 latent는 raw FP16 110x(225280/2048)가 가능해 보이지만 bounded SWA 데이터를 긴 context 동안 보존하고 25개 SWA writer의 encoding/projection을 추가한다. 32K의 실제 비용 및 bandwidth에는 이런 raw 비율이 적용되지 않는다. 대안은 SWA 그룹을 따로 만들고 1024까지만 latent를 유지하는 것이다. Full/SWA는 visibility와 eviction 단위가 달라 초기부터 분리하는 편이 낫다.

## 모델/타입별 codec 계약

| 모델 | FP16 codec 입력 | Q8_KV codec 입력 | 우선 지원 상태 |
| --- | --- | --- | --- |
| M1/M3 gemma4 | Full 5개, 각 [T,2,512] K/V, FP16 round-trip 후 FP32 | 같은 geometry, canonical Q8 quant-dequant 후 FP32 | 설계 가능, 학습/실측 필요 |
| M2 lumen4moe | 위 geometry, first-pass writer만; 모든 pass Q metric | 동일 + Q8 round-trip calibration | architecture/GEV 지원 선행, 현재 실행 불가 |
| 현재 lumen4exp 확장 | canonical Full K512+V128, source23->17 등 반영 | 축소 V cache geometry별 calibration | 지정 모델이 아님, 범용 adapter 확장 후보 |

FP16과 Q8에 동일 folded weights를 쓰는 것은 ablation 후보다. Q8의 double-quantization 효과가 품질 gate를 넘지 못하면 별도 healing codec을 제공한다. 모든 후보는 Gemma scale=1, proportional RoPE vector, writer map, Loop policy, base weight identity와 연결한다. 262K metadata는 codec 장문 품질의 증거가 아니다.
