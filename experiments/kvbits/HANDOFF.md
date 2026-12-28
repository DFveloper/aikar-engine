# Lumen 작업 지시서: KVBits 통합

## 작업 상태와 목표

이 문서만으로 다음 구현 작업을 시작할 수 있도록 핵심 계약과 순서를 정리한다. 2026-12-28 조사 기준 aikar-engine HEAD는 `1e5373946a10dd61327b3b78b6c29c2713d5828d`, 공식 KVBits는 `fc751bd765354a0b58c81af2ec67a7637b8071bd`다. 이번 작업은 연구/설계/문서만 완료했다. KVBits engine code, codec 학습 결과, 품질/성능 측정은 아직 없다. 실제 구현은 별도 후속 작업에서 수행한다.

목표는 Gemma 4와 Lumen 4 우선의 범용 cross-layer latent KV다. CUDA 우선이며 Volta SM70/V100을 필수 대상으로 한다. CUDA correctness/안정성/성능 gate가 끝난 다음 Vulkan을 구현한다. FP16/Q8_KV, KVBits ON/OFF, Paged ON/OFF의 8개 실행 조합을 다룬다. 기존 OFF 지원 범위는 유지한다.

후속 구현 전 현재 변경사항을 다시 확인하고 `AGENTS.md`, 존재하면 `AGENTS.local.md`, 관련 code-review 지침을 읽는다. 이 연구 시작시 `convert_gguf_to_hf.py`, `benches/q4-f-s/`, `scripts/convert_ct_with_gguf_embedding.py`는 사용자 변경이었다. 수정/정리/커밋하지 않는다. 모델 3개는 원본을 읽기 전용으로 유지한다. 현재 연구의 변경 허용 범위는 `experiments/kvbits/`뿐이며 별도 구현 지시 전 엔진을 수정하지 않는다. 커밋/푸시를 하지 않는다.

## 먼저 해결할 실제 blocker

1. M2의 실제 architecture는 `lumen4moe`이고 현 `llm_arch_from_string`/모델 등록에 없다. 기존 no-alloc runner도 `unknown model architecture: 'lumen4moe'`로 실패했다. 이름만 gemma4로 바꾸거나 adapter/GEV를 생략해 통과시키면 다른 모델이다. 실제 export/training runtime 계약을 확보하고 adapter/GEV/first-pass replay 의미를 지원해야 한다.
2. 공식 학습/runtime은 단일 H,d와 alpha=1/sqrt(d)를 가정한다. 대상은 Full/SWA shape와 RoPE가 다르고 Gemma alpha=1이다. official codec를 그대로 적용하면 안 된다.
3. 최신 공식 CUDA online은 SM80+,d128에 특화되고 cp.async/TF32를 쓴다. V100에 직접 이식할 수 없다. 현재 엔진의 Volta MMA와 synchronous staging을 사용해야 한다.
4. 기존 Paged는 Loop/shared-KV/context shift를 거부하고 nonpaged FA와 arithmetic이 다르다. 기존 함수에 codec를 붙이는 정도로 Bit-Exact를 달성할 수 없다.
5. 대응 HF checkpoint, Lumen authoritative forward, production Lumen 평가 dataset/config 및 codec 학습 자원은 확보하지 못했다. 이 입력이 없으면 해당 단계는 미완료로 보고한다.
6. 공식 [LICENSE](https://github.com/hashgrid-labs/kvbits/blob/fc751bd765354a0b58c81af2ec67a7637b8071bd/LICENSE)는 표준 MIT가 아닌 `LicenseRef-MITNC-1.0`이다. 원문에는 Anthropic/Claude 관련 제외와 제3자 제공 제한, notice/flow-down 조건이 있다. 학습 코드/가중치/자료를 재사용하거나 배포할 경로가 이 조건을 충족하는지 먼저 확인한다. 이 문서는 법적 허용을 확정하지 않으며 공식 자료를 무조건 MIT로 재배포하라고 지시하지 않는다.

## 지정 모델의 확인값

| ID | 절대 경로 | 실제 구조 및 확인 결과 |
| --- | --- | --- |
| M1 | `/mnt/openwebui/AIKAR/Lumen-4-Pulsar/Lumen-4-Exp-Q4_0.gguf` | general.architecture=gemma4, 608 tensors, no-alloc exit0 |
| M2 | `/mnt/openwebui/AIKAR/Lumen-4-Pulsar/Lumen-4-MoE-Rocovite-Alpha-long01-GEV.gguf` | lumen4moe/base gemma4, 1227 tensors, no-alloc exit1 |
| M3 | `/mnt/openwebui/AIKAR/Rocovite-Alpha/Rocovite-Alpha-it-Q4_0.gguf` | gemma4, 608 tensors, no-alloc exit0 |

모두 backbone은 30 physical layer, embedding2816, Q16, MoE128/top8, max context metadata262144다. Full은 0-based5/11/17/23/29(Hkv2,dK=dV512,GQA8), 나머지 SWA25개(Hkv8,dK=dV256,GQA2,window1024)다. shared_kv_layers=0이다. 기본 M1/M3에는 반복이 없다. Full V projection이 없으므로 raw K를 V로 쓰고 서로 다른 norm 후 K에 RoPE를 적용한다. cached K/V는 동일하지 않다.

M2 metadata는 core[6,24), passes3, workspace4, adaptive_kv=false, coda_adapter=true다. 현 Loop 방식이 맞다면 Attention reader66, writer30, Full reader11/Full writer5다. 이는 metadata/현재 Gemma Loop로 계산한 예상이며 M2 forward 실측이 아니다. `recurrent_adapter.*`157, `gev.*`410, `decision.*`2가 있다. 이 tensor들의 의미를 버리지 않는다.

Full RoPE metadata n_rot=512이고 factor tensor256개 중 앞64는1, 뒤192는약1e30이다. SWA n_rot256/base10000, Full base1e6다. Full을 임의 n_rot128로 바꾸면 안 된다. 별도 현재 `lumen4exp`는 n_rot128/K512/Vcache128/V-tail-from-K 및 source23->17 공유 최적화가 있지만 지정 M1은 그 architecture가 아니다.

근거는 `evidence/model-1/2/3.json`(비-tokenizer metadata 전체+모든 tensor descriptor), `layers-*.csv`, `rope-*.json`, `load-*.log`다. M1/M3 descriptor와 metadata는 같지만 전체 weight bytes를 비교한 것은 아니다. load exit0은 no-alloc이며 inference 성공 판정이 아니다.

## 구현해야 할 범용 구조

제안 `kvbits_codec`는 E_f/WK/WV/bias/mean/scale/index와 precision/horizon/model identity를 갖는 immutable sidecar다. `kvbits_group_desc`는 source별 geometry와 reader/iteration/visibility/RoPE를 기술한다. `kvbits_model_adapter`만 Gemma/Lumen의 source/loop/V 재구성 규칙을 안다. generic kernel에 특정 layer 번호를 하드코딩하지 않는다.

제안 `llama_kv_cache_latent`는 memory_i로 exact tiers와 group code를 소유한다. storage view는 동일 logical token order를 contiguous 또는 paged backing으로 해석한다. KVBits OFF는 기존 memory/FA path를 유지하고 ON은 Paged 여부와 무관하게 동일 수치 graph/kernel plan을 사용한다. 압축하지 않는 SWA도 두 모드에서 같은 exact-only kernel로 실행해야 logits parity를 목표로 할 수 있다.

우선 Full 고유 writer5개를 한 group으로 묶고 SWA는 bounded exact로 둔다. candidate `(r,g,b)=(4096,256,1280)`, active1536은 시작점이다. 2KiB/token을 고정하지 말고 1/2/4KiB와 active512..2048을 quality/perf Pareto로 선택한다. 별도 SWA latent 그룹은 이후 실험이다. 전층 단일 latent도 수학적으로 가능하지만 SWA retention과 불필요한 encoding을 늘린다.

## 수식 및 layout 계약

수학 row-vector 표기:

```
y_a = [ wK_a vec((k_a-R_a(p)mu_a)LK_a), wV_a vec(v_a LV_a) ]
h = e_bias + sum_source_fixed_order scatter(I_a, x_a E_f[a])  [T,r], F32
z = clip(2*round_even((h+15)/2)-15,-15,15)                   [T,r]
k_hat = z[I] A_K^T + bK + R(p_e)mu
v_hat = z[I] A_V + bV
q_lat = alpha q A_K
s_t = q_lat z_t[I]^T + alpha q bK^T + alpha q(R(p_e)mu)^T
u = sum_coded p_t z_t[I]; mass = sum_coded p_t
o = u A_V + mass*bV + sum_exact p_t v_t
```

Full source의 F=Hkv*(dK+dV)=2048이다. 수학 shape는 E=[2048,r_a], A_K=[2,512,r_a], A_V=[2,r_a,512]다. alpha=1을 유지하고 exp2를 쓰면 score 전체에 log2(e)를 곱한다. 이 식은 복원 K/V에 대한 실수 대수적 등가성이며 원본 KV의 무손실이나 floating-point Bit-Exact를 뜻하지 않는다.

odd INT4는 z={-15,-13,...,15}다. u=(z+15)/2를 unsigned nibble로 보고 even은 low, odd는 high에 pack한다. Q4_0와 호환되지 않는다. runtime I8 tensor를 byte pattern으로 사용하며 초기에는 새 일반 ggml_type을 추가하지 않는다.

code pool은 ggml ne=[aligned_row_bytes,P,npages], h는 ne=[r,B] F32, exact는 source별 K/V geometry다. sidecar E operand는 ne=[F_a,r_a], Q projection은 ne=[dK,r_a,H], V projection은 ne=[r_a,dV,H]를 권장한다. CUDA prepack은 디스크 형식과 별개이며 orientation을 loader/exporter 테스트로 고정한다.

## FP16/Q8_KV의 의미

FP16 exact는 2B/element다. Q8_KV는 signed int8 64개와 FP16 scale의 66B block이며 Q8_0가 아니다. Q8 qs는 FP32 amax/127로 roundf(away-from-zero)를 계산하고 scale은 F16으로 저장한다. latent odd quantizer의 round-even과 구분한다.

외부 KV type은 sink/recent/SWA exact storage와 encoder 입력을 결정한다. 저장 FP16 round-trip 또는 canonical Q8 quant-dequant 값을 encoder에 전달한다. latent는 둘 다 독립 INT4다. INT4 bytes를 Q8로 재압축하지 않는다. score/softmax/u/h/exactV는 FP32, projection은 FP16 input/FP32 acc를 초기 방침으로 한다. Q8의 추가 손실은 codec_F 공용과 codec_Q 재healing을 비교한다. FP16과 Q8 결과 사이의 bitwise 동일성은 요구하지 않는다.

source별 exact write/quantization은 두 storage에서 같은 op와 순서를 사용한다. Paged write와 기존 nonpaged write를 각각 흐르게 하여 rounding 차이를 만들지 않는다. 영구 F16 shadow는 두지 않는다.

## block, page, prefix, shift

Full은 S4 sink, 최소 W128 recent, B16 flush staging 최대 15개의 exact 행을 시작 후보로 둔다. 모든 source K/V가 준비된 뒤 encode한다. 앞쪽 reader 시점에는 뒤쪽 layer의 K/V가 없으므로 현재 토큰은 exact로 읽는다. 현재 prefill chunk 내부도 exact로 읽고 완료된 과거 chunk만 code로 만든다. 두 모드의 chunk schedule을 동일하게 한다.

flush 경계는 immutable token identity의 B16 단위이고 물리 페이지와 독립적이다. P=1..32/64/128에서도 logical gather는 같은 B16 scratch를 채운다. tail/holes도 동일한 mask/shape로 표현한다. page 경계에서 GEMM shape나 source 순서를 바꾸지 않는다.

prepare는 candidate allocation/COW/table/slots를 만들고 실패하면 기존 상태를 유지한다. apply는 copy/write/encode/publish/retire 순서다. source alias/replay는 중복 write하지 않는다. immutable code page는 retain/COW로 공유하고 exact frontier/flush watermark도 snapshot한다. prefix shortening으로 잃어버린 recent 원본을 decoder에서 복원한 뒤 exact로 표시하지 않는다. 안전한 짧은 prefix를 쓰거나 필요한 tail을 재계산한다. free는 GPU event 완료 뒤 수행하고 sequence metadata를 physical payload와 분리한다.

Context shift에서는 code를 decode-rotate-reencode하지 않는다. 토큰별 p_e(encode 위치)와 p_v(visible 위치)를 보존하고 T=R(p_v)inverse(R(p_e)), q_eff^T=q^T T로 encode 당시 key에 대한 score를 계산한다. mu는 p_e에서 복원하고 mask/SWA는 p_v, V는 불변이다. 같은 transform epoch의 query projection을 재사용할 수 있지만 softmax 순서는 logical token 순서로 유지한다. 실제 RoPE/scaling 검증과 비용 측정 전에는 미해결 release gate다. seq_div 등의 일반 변환은 별도 지원 검증 전 명시적으로 거부한다.

## 완화하지 않는 Bit-Exact 계약

동일 model/input/codec/KV type/precision/kernel plan/device/compiler/batch trace에서 Paged만 변경하고 다음을 byte 비교한다.

- 논리 순서의 active code/quant metadata, position/mask/representation/frontier.
- 모든 logical reader의 Attention output bit pattern. Full/SWA와 Loop 각 pass를 포함한다.
- 모든 decode step 및 대상 prefill 위치의 전체 vocabulary logits bit pattern.
- token IDs, 출력 UTF-8, stop 위치, sampler/RNG state.

mismatch=0이 필수다. tolerance, KL, 같은 argmax나 같은 token만으로 통과시키지 않는다. +0/-0 차이도 실패이고 NaN은 같은 bits여도 별도 실패다. hash는 빠른 선별용이며 실제 bytes를 memcmp/cmp한다.

source 합산 순서, B16 GEMM/cast, tile32/64, coordinate shuffle tree, exp2, FP32 max/sum, split 범위/merge tree, projection algorithm/workspace를 versioned plan에 고정한다. 물리 page 수/page size/fragmentation/pointer에 따라 수치 plan을 선택하지 않는다. OFF allocator도 identity address table로 같은 kernel을 호출한다. 기존 nonpaged 전용 pruning/FA와 Paged 전용 fusion이 KVBits ON 비교에 섞이지 않게 전체 graph를 통일한다. Graph ON/OFF 각각에서 Paged pair를 검증한다. two-pass와 online을 Paged 옵션으로 나누어 쓰지 않는다.

## 성능의 출발점: 실측 아님

Full baseline은 FP16=20480B/token, Q8=10560B/token이다. SWA live payload는 각각 200MiB/103.125MiB다. 2KiB group code의 Full raw 비율은 10x/5.15625x다. 32K에서 S+W132, SWA1024, slack/codec 제외 payload는 baseline840/433.125MiB, candidate266.3203/168.1965MiB로 약3.154x/2.575x다. 후보 E+decoder 약60MiB가 추가된다.

active1536 Full layer의 two-pass ideal read는 1536B/token이며 Q8 baseline은 2112B다. latent scan FLOP는 d512 기존 경로의 약3배이고 u accumulator가 occupancy를 낮출 수 있다. Full5/32K의 ideal code scan240MiB에 WK/WV30MiB, E 평균1.875MiB, score write/read 최소20MiB가 추가된다. Q8 Full330MiB 대비 이득은 작고 CTA별 재읽기로 사라질 수 있다. V100 실제 속도를 측정하기 전에 빠르다고 주장하지 않는다.

two-pass correctness부터 시작하고 packed load, branchless unpack, cyclic coalescing, GQA reuse, Volta FP16 MMA/WMMA, batched projection, fixed Split-K를 최적화한다. online은 code read를 줄이지만 u의 register/shared pressure와 spill이 크다. ptxas/profiler/event phase 및 encode 포함 end-to-end를 비교해 선택한다. cp.async/TF32/native BF16에 의존하지 않는다.

## 구현 위치와 순서

기존 진입점은 src/llama-model.cpp::create_memory/create_memory_attn, llama-kv-cache.*, llama-kv-cache-iswa.*, llama-kv-cache-paged.*, llama-block-manager.*, llama-hparams.*, src/models/gemma4.cpp, llama-graph.cpp::build_attn/build_attn_mha, ggml.h/ggml.c, ggml-cuda.cu의 dispatch/support/graph, fattn.cu/mma.cuh, pagedattn.cu, rope.cu, server-context.cpp/server-task.cpp의 prefix cache다.

권장 순서는 (1) 모델/loader 계약, (2) codec/reference, (3) 범용 구조/sidecar loader, (4) 모델 graph, (5) CUDA correctness, (6) FP16/Q8, (7) Paged/lifecycle/shift, (8) byte 검증, (9) SM70 최적화/Graph, (10) 장문 품질/성능, (11) OFF 회귀/배포, (12) CUDA 안정화, (13) Vulkan이다. 각 단계의 파일/shape/방법/선행조건/명령/통과 기준/실패 대응은 [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md)를 구현 티켓으로 사용한다.

## 테스트와 중단 조건

현재 실행 가능한 기존 읽기 전용 검사:

```sh
build/bin/test-paged-attn-zero
build/bin/test-gemma4-loop /mnt/openwebui/AIKAR/Lumen-4-Pulsar/Lumen-4-MoE-Rocovite-Alpha-long01-GEV.gguf experiments/kvbits/artifacts/noalloc-unused.bin 0 8 4 0 layer 0 1
```

두 번째는 현재 unknown architecture로 실패하는 기준이다. no-alloc이라 OUT을 열지 않지만 후속 실제 실행에서는 artifact directory를 먼저 준비한다.

미래 구현용 명령(test option은 아직 존재하지 않음):

```sh
cmake -S . -B experiments/kvbits/build-sm70 -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=70 -DGGML_CUDA_GRAPHS=ON -DLLAMA_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build experiments/kvbits/build-sm70 -j 8
experiments/kvbits/build-sm70/bin/test-backend-ops -b CUDA0 -o 'KVBITS_.*'
experiments/kvbits/build-sm70/bin/test-kv-cache --kvbits-suite paged-bitexact --kvbits-type f16 --kvbits-case all
experiments/kvbits/build-sm70/bin/test-kv-cache --kvbits-suite paged-bitexact --kvbits-type q8_kv --kvbits-case all
```

P1/3/7/16/31/32/64/128, 연속/비연속 페이지, P/B/SWA 경계, shift/fork/prefix reuse, single/multi sequence, Graph ON/OFF를 포함한다. 신규 production CLI를 만들지 않고 기존 test/eval/bench를 확장한다.

numerical A는 reference 재구성과 비교, B는 Paged byte 완전 일치, C는 모델 품질로 독립적이다. 초기 C 제안은 PPL 증가<=2%, 평균 KL<=0.05nats, LongBench/RULER aggregate retention>=98% 및 개별 task/copy 감시다. threshold는 결과를 보기 전에 manifest에 확정하고 실패에 맞춰 완화하지 않는다. 32K/128K/262K 이상을 별도로 평가하며 32K를 외삽하지 않는다. 기존 Lumen evaluator의 behavior/general KL과 실제 권위 있는 dataset도 연결한다.

base weights를 freeze하고 조건에 맞게 공식 PCA/ridge/KL/STE 학습을 재사용한다. Gemma/Lumen adapter, repeat-copy, position jump, source-position horizon margin을 추가한다. HF/quantized GGUF teacher identity가 맞지 않으면 training 시작 gate 미달이다. runtime은 PyTorch/Triton 없이 sidecar GGUF만 읽고 원본 GGUF를 덮어쓰지 않는다.

최초 byte 차이, 잘못된 모델 의미, NaN, 메모리 파손, stale prefix, rollback 실패, GPU 미실행, 필수 기능 미검증은 release 차단이다. code -> q_lat/mean -> scores/max/sum -> u/mass -> Attention -> logits에서 첫 차이를 추적한다. 미해결 blocker를 남긴 채 CUDA 완료 또는 Vulkan 시작으로 표시하지 않는다.

## 이어서 읽을 문서

[README](README.md)에 전체 인덱스가 있다. [PAPER_ANALYSIS](PAPER_ANALYSIS.md)는 공식 코드 대응, [MODEL_ANALYSIS](MODEL_ANALYSIS.md)는 metadata/메모리, [ARCHITECTURE](ARCHITECTURE.md)는 실제 source map, [PAGED_KV](PAGED_KV.md)는 결정론/lifecycle, [KV_FORMATS](KV_FORMATS.md)는 타입, [CUDA_KERNEL_DESIGN](CUDA_KERNEL_DESIGN.md)는 SM70 비용, [CODEC_TRAINING](CODEC_TRAINING.md)는 학습/배포, [VALIDATION](VALIDATION.md)는 전체 gate, [VULKAN_ROADMAP](VULKAN_ROADMAP.md)는 후속 backend 계획이다. 모두 검증 가능한 설계와 작업 계획이며 측정 완료된 구현이 아니다.
