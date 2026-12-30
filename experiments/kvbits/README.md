# KVBits 통합 연구 및 인수인계

Current runtime: Q4_0-only version 2 sidecars; see [KVBits Q4_0 cache](../../docs/backend/KVBITS.md). Older design notes below describe the retired version 1 Odd INT4 format.

조사일: 2026-12-28. 엔진 기준: `1e5373946a10dd61327b3b78b6c29c2713d5828d`. 공식 구현 기준: `fc751bd765354a0b58c81af2ec67a7637b8071bd`. 이 디렉터리는 연구와 구현 명세이며 KVBits 엔진 구현은 포함하지 않는다. 실제 구현 담당자는 Lumen이다.

## 결론

범용 codec/group/store 계층을 새로 두고 CUDA에서 동일한 latent Attention 커널에 연속 주소 및 페이지 주소를 공급하는 구성을 권장한다. 우선 Full Attention의 고유 KV writer들을 하나의 압축 그룹으로 묶고, 제한된 SWA 캐시는 별도 유지한다. FP16/Q8_KV는 exact 영역 및 encoder의 입력 계약을 선택하며, latent는 독립된 INT4 코드다. CUDA 검증이 끝난 뒤 Vulkan을 진행한다.

지정된 MoE 파일은 실제 `lumen4moe`지만 현재 엔진 등록 및 기존 바이너리는 이를 지원하지 않는다. `Lumen-4-Exp-Q4_0.gguf`는 이름과 달리 `lumen4exp`가 아닌 `gemma4`다. 이 둘을 혼동하면 KV 크기, 반복 횟수, RoPE 및 codec calibration이 모두 잘못된다.

Paged KV와 기존 FlashAttention의 수치 경로는 현재 서로 다르다. 기존 경로를 각각 수정해 연결하는 것만으로 Bit-Exact가 보장되지 않는다. KVBits ON인 두 모드에 같은 kernel family, split 범위, softmax tree, cast 위치 및 encoder 실행 순서를 강제해야 한다. 이 문서는 그 계약과 검증 장치를 설계했으며 달성했다고 주장하지 않는다.

공식 코드 재사용에는 별도 조건이 있다. 확인한 [LICENSE](https://github.com/hashgrid-labs/kvbits/blob/fc751bd765354a0b58c81af2ec67a7637b8071bd/LICENSE)는 표준 MIT가 아닌 `LicenseRef-MITNC-1.0`이며, 제한 및 downstream 고지 조건을 학습/배포 계획에 기록했다.

## 문서 인덱스

| 문서 | 내용 |
| --- | --- |
| [PAPER_ANALYSIS.md](PAPER_ANALYSIS.md) | 논문 v1, 공식 코드, 수식과 구현 차이 |
| [MODEL_ANALYSIS.md](MODEL_ANALYSIS.md) | 3개 GGUF 실측 메타데이터, 텐서, 메모리 계산 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 실제 엔진 경로, 범용 구조 및 모델 어댑터 |
| [PAGED_KV.md](PAGED_KV.md) | 주소, 수명, 공유, shift 및 결정론 계약 |
| [KV_FORMATS.md](KV_FORMATS.md) | 8개 실행 조합과 FP16/Q8_KV 의미 |
| [CUDA_KERNEL_DESIGN.md](CUDA_KERNEL_DESIGN.md) | SM70 커널과 비용 모델 |
| [CODEC_TRAINING.md](CODEC_TRAINING.md) | 오프라인 학습, calibration, 배포 |
| [VALIDATION.md](VALIDATION.md) | 수치, byte 비교, 품질, 성능 gate |
| [IMPLEMENTATION_PLAN.md](IMPLEMENTATION_PLAN.md) | 의존 순서, 파일/함수, 테스트 및 실패 대응 |
| [VULKAN_ROADMAP.md](VULKAN_ROADMAP.md) | CUDA 안정화 이후 단계 |
| [HANDOFF.md](HANDOFF.md) | 대화 없이 실행할 수 있는 작업 지시서 |

## 근거와 상태 표기

- `확인`: 현재 소스 또는 읽기 전용 GGUF에서 확인했다. [evidence](evidence/)의 `model-1/2/3.json`은 tokenizer 대형 배열을 제외한 전체 메타데이터와 모든 tensor descriptor다. `rope-*.json`은 작은 F32 RoPE tensor의 실제 값이며, `layers-*.csv`는 메타데이터와 graph 규칙으로 유도한 전 레이어 표다. MoE의 방문 횟수는 metadata 기반 예상이다.
- `실행`: 기존 `test-gemma4-loop`의 no-alloc 검사에서 모델 1/3은 exit 0, 모델 2는 exit 1이다. [load-2.log](evidence/load-2.log)에 unknown architecture 오류가 있다. 기존 `test-paged-attn-zero` CPU 검사도 PASS했다. 이 검사는 KVBits, 실제 모델 inference, V100 성능을 검증하지 않는다. 바이너리를 재빌드하지 않았다.
- `설계`: 이후 추가할 이름, 형식 및 API는 제안이다. 기존 명령과 향후 테스트 인터페이스를 문서에서 구분한다.
- `추정`: 메모리/연산 수치는 명시한 가정에 따른 계산이다. KVBits 학습/품질/성능 실측은 없다.
- `미해결`: MoE 실행 의미/GEV, 장문 학습 자원, 그룹별 최적 rank, shift의 성능, SM70 최적 kernel은 아직 실험이 필요하다.

논문은 [arXiv v1](https://arxiv.org/html/2612.40502v1)을 기준으로 읽었다. 공식 [저장소 고정 revision](https://github.com/hashgrid-labs/kvbits/tree/fc751bd765354a0b58c81af2ec67a7637b8071bd)의 `paper/main.tex`는 v1 이후 결과를 포함하므로 별도 자료로 취급한다. 웹의 lossless 표현은 bitwise lossless 의미가 아니다.

SQLiteCG는 `DFveloper/aikar-engine`의 `7c9aac5c` 색인을 제공했다. 현재 HEAD가 달라 주요 파일을 직접 읽어 대조했다. 외부 upstream 기여 작업이 아니며 소스, 빌드, 의존성, 모델을 변경하지 않았다. 기존 변경 `convert_gguf_to_hf.py`, `benches/q4-f-s/`, `scripts/convert_ct_with_gguf_embedding.py`를 보존한다. 커밋/푸시는 하지 않는다.

## 요구사항 대조 및 검토 결과

| 요구사항 | 주 문서 |
| --- | --- |
| 대상 모델 3개 실제 metadata/전 레이어/공유/반복/메모리 | MODEL_ANALYSIS, evidence/model-*.json, layers-*.csv |
| 논문 연산/공식 코드/수식/형식 차이 | PAPER_ANALYSIS, CODEC_TRAINING |
| 현재 엔진의 cache/graph/backend/serving 경로 | ARCHITECTURE |
| Paged/code/exact/frontier/COW/prefix/shift/격리 | PAGED_KV |
| 8개 조합 및 이중 양자화 의미 | KV_FORMATS |
| SM70/MMA/online/two-pass/정량 Q8 비교 | CUDA_KERNEL_DESIGN |
| 오프라인 학습/동결 base/배포/horizon | CODEC_TRAINING |
| code/Attention/logits/generation byte gate와 품질/성능 | VALIDATION |
| 단계별 파일/방법/shape/선행/명령/gate/실패 대응 | IMPLEMENTATION_PLAN |
| CUDA 이후 Vulkan | VULKAN_ROADMAP |
| 독립 인수인계 및 blocker | HANDOFF |

문서 검토에서 GGUF 구조, 메모리 산식, matrix orientation, benchmark의 자체 Paged 옵션 미연결, 기존 수치 경로 차이, 라이선스 조건을 대조했다. 12개 문서와 내부 파일 링크를 검사했으며 모델의 size/mtime은 조사 전후 동일하다. 이는 문서 검토 결과이며 codec/runtime 검증 완료를 뜻하지 않는다.
