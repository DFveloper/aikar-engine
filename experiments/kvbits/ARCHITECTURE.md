# aikar-engine 통합 아키텍처

## 현재 실행 경로 지도

기준 HEAD는 README와 같다. 다음은 실제 읽은 소스의 진입점이다. 파일 링크는 현재 checkout이며 변경 시 line은 이동할 수 있다.

| 영역 | 소유 파일/심볼 | 확인 사항 및 통합 지점 |
| --- | --- | --- |
| model 등록/metadata | [llama-arch.cpp](../../src/llama-arch.cpp), `llm_arch_from_string`; [llama-model-loader.cpp](../../src/llama-model-loader.cpp), constructor/get_key/get_arr | gemma4/lumen4exp와 looped_gemma4 alias; lumen4moe 등록 없음 |
| hparams | [llama-hparams.cpp](../../src/llama-hparams.cpp), n_head_kv/n_rot/n_embd_head_v_cache/kv_source/has_kv | layer별 geometry, Full/SWA 및 source canonicalization |
| memory 선택 | [llama-model.cpp](../../src/llama-model.cpp):3189, create_memory/create_memory_attn/get_memory_layers | Paged가 먼저 분기, Loop 거부; nonpaged는 iswa 분리 |
| 기본 cache | [llama-kv-cache.h](../../src/llama-kv-cache.h), [cpp](../../src/llama-kv-cache.cpp), constructor/find_slot/prepare/apply_ubatch | cells/stream/slot, rowwise Q8, alias map_layer_ids, alloc/no_alloc |
| cache write/read | 같은 cpp, cpy_k/cpy_v/get_k/get_v | SET_ROWS 경로, tensor view/stride/transpose, Q8 row=one head |
| 수명/shift | 같은 cpp, seq_rm/seq_cp/seq_add/seq_div/update/build_graph_shift/state_read/state_write | metadata 소유권과 tensor 수명; shift시 K RoPE graph 실행 |
| interleaved SWA | [llama-kv-cache-iswa.cpp](../../src/llama-kv-cache-iswa.cpp), constructor | base/SWA filter, 독립 타입/capacity, lazy managed buffer |
| Paged | [llama-kv-cache-paged.h](../../src/llama-kv-cache-paged.h), [cpp](../../src/llama-kv-cache-paged.cpp), prepare/apply/prefix_* | 두 domain, refcount/COW, masks, dirty table upload |
| page allocator | [llama-block-manager.h](../../src/llama-block-manager.h), checkout_gpu_blocks/retain_gpu_block/release_gpu_blocks | pool refcount를 재사용할 기반 |
| Gemma graph | [gemma4.cpp](../../src/models/gemma4.cpp), load_arch_hparams/load_arch_tensors/build graph; [gemma4-common.h](../../src/models/gemma4-common.h) | Q/K norm, V norm, alternative V, replay와 physical/logical 분리 |
| Attention graph | [llama-graph.cpp](../../src/llama-graph.cpp), build_attn/build_attn_mha/build_attn_inp_kv_paged | nonpaged FA/기본 matmul, Lumen V-from-K, Paged 별도 op |
| ggml | [ggml.h](../../ggml/include/ggml.h), [ggml.c](../../ggml/src/ggml.c), ggml_tensor/ggml_type/ggml_op/ggml_paged_attn | ne[0] inner, nb byte stride, op_params, src tensor dependencies |
| Q8 | [ggml-common.h](../../ggml/src/ggml-common.h):298, [ggml-quants.c](../../ggml/src/ggml-quants.c):291 | QK8_KV=64, block 66B, roundf ref quantization |
| CUDA dispatch | [ggml-cuda.cu](../../ggml/src/ggml-cuda/ggml-cuda.cu), compute_forward/supports_op/graph_compute | PAGED_ATTN과 FLASH_ATTN_EXT는 별도 dispatch, 지원 불가시 명시 거부 |
| CUDA FA | [fattn.cu](../../ggml/src/ggml-cuda/fattn.cu), ggml_cuda_flash_attn_ext*, fattn-mma-f16.cuh/fattn-tile.cuh/fattn-vec.cuh | Volta Q8 sparse/mma 분기 및 dimension template |
| CUDA Paged | [pagedattn.cu](../../ggml/src/ggml-cuda/pagedattn.cu), paged_write/paged_decode/paged_combine/ggml_cuda_op_paged_attn | page 조회, online FP32, shape/SM별 split 선택 |
| RoPE | [rope.cu](../../ggml/src/ggml-cuda/rope.cu), rope_yarn/rope kernel; model.get_rope_params/build_rope | 실제 frequency factors 및 per-layer base/scale |
| scheduler/batch | [llama-batch.cpp](../../src/llama-batch.cpp), [llama-context.cpp](../../src/llama-context.cpp) | ubatch 분할, memory prepare/apply 및 graph input reuse |
| serving | [server-context.cpp](../../tools/server/server-context.cpp), server_slot::copy_prefix_to; [server-task.cpp](../../tools/server/server-task.cpp), server_resident_prefix_cache | seq_cp, prefix_retain/attach/release, shared prompt 및 continuous batching |
| 테스트/평가 | [attention.cpp](../../tests/test-backend-ops/attention.cpp), test_paged_attn/test_paged_attn_write_quant; test-kv-cache/test-save-load-state/test-gemma4-loop | 기존 lifecycle 및 quant byte 검사 재사용, latent test 추가 필요 |
| 품질/성능 | examples/kv-quality/kv-quality.cpp, tools/perplexity, tools/llama-bench, tools/lumen-heretic/evaluator.cpp | KL/JS/PPL, bench 및 Lumen behavior metric, Bit-Exact와 별도 |

`Hybrid`라는 말은 여기서 Full/SWA의 혼합을 우선 뜻한다. 엔진의 `llama_memory_hybrid`/hybrid_iswa는 recurrent state 혼합 모델에도 쓰이므로 KVBits가 state-space memory를 압축한다고 가정하지 않는다.

## 제안하는 계층과 identity

아래 심볼은 새로 만들 후보이며 존재하는 API가 아니다.

| 계층 | 역할 | 수명/shape |
| --- | --- | --- |
| kvbits_codec | immutable folded E/WK/WV, bias/mean/scale/index, 형식 version | model/codec fingerprint, device별 한 copy |
| kvbits_group_desc | source IDs, reader IDs, geometry, RoPE, visibility, precision contract | hparams/adapter 검증 후 생성 |
| kvbits_model_adapter | physical writer/reader/iteration, source, V 재구성 및 scale 기술 | Gemma와 Lumen 특수 규칙은 이곳에만 둠 |
| llama_kv_cache_latent (가칭) | llama_memory_i 구현, exact tiers+latent, lifecycle transaction | context당 pool, sequence별 logical state |
| kvbits_store_view | logical token->address/page/valid/position/representation mapping | contiguous/paged 두 allocator, 동일 read ABI |
| GGML latent encode/pack/attn ops | backend에 shape/precision을 보이는 명시적 연산 | scheduler/graph dependency로 side effect 순서 고정 |

store와 codec을 ggml_type 하나에 넣지 않는다. INT4 odd code를 기존 Q4_0로 위장하지 않는다. Q4_0의 block scale/부호와 다르다. 새 일반 ggml_type을 만들지 않고 runtime I8 byte tensor에 unsigned bit pattern을 담고, op별 descriptor로 의미를 제한하는 쪽이 초기 변경 범위가 작다. 타입 체계에 정말 새 type이 필요한지는 이후 다중 backend 비용을 평가한다.

identity는 model revision/content manifest, tokenizer/template 평가 조건, source/reader map, adapter 및 pass 정책, RoPE frequency payload, alpha/softcap, KV exact 타입, rounding, h accumulation, code order/version, horizon, sink/recent/flush 정책을 포함한다. prefix/state 재사용은 identity가 같을 때만 허용한다. descriptor 일치만으로 모델 payload identity를 대체하지 않는다.

## 그룹 선택과 공유 보존

단일 latent는 이종 F_a를 concat하지 않고 source별 E_a를 합하면 수학적으로 가능하다. 그러나 모든 source 준비 완료를 기다려야 하고 Full/SWA retention이 얽힌다. 초기 기본은 Full writer 그룹, SWA 별도 exact다. 선택적 SWA 그룹은 같은 visibility/eviction domain끼리 묶고 source가 없는 reader는 해당 source group을 참조한다. geometry가 달라도 matrix 폭은 source별로 허용하지만 kernel specialization과 calibration은 호환 group으로 제한한다.

writer key는 `(canonical_source, first_write_epoch)`다. reader key는 `(physical_layer, iteration, attention_instance)`이며 모델의 query/output 경로를 유지한다. replay query도 source codec WK/WV를 사용하되 source의 mean/RoPE와 reader의 alpha를 적용한다. repeated layer를 새로운 cache writer로 만들지 않는다. 기존 `kvsharer_map` 및 `kv_source` chain을 검증/flatten하고 alias cycle, 뒤 source, shape 불일치는 거부한다.

M2는 먼저 lumen4moe의 export/runtime 의미를 구현해야 한다. 현재 Loop 방식 first-pass replay가 맞다고 확인되면 metadata 30 writer/66 reader를 선언한다. GEV를 생략한 pseudo-model로 품질 gate를 통과시키지 않는다. 별도 lumen4exp 확장에서는 K512/V128 representation과 V tail decoder를 adapter에 둔다. generic core에 `il==23` 등의 규칙을 넣지 않는다.

## runtime 데이터 흐름

```
load immutable codec -> validate adapter/group -> allocate pools and scratch
batch prepare (no mutation) -> reserve exact/code/COW pages -> commit plan
per reader: Q norm/RoPE -> same latent/exact Attention op -> W_O -> model FFN
per unique writer: K norm/RoPE, V norm -> canonical exact representation write
all writers ready -> eligible block gather -> E projections in fixed source order
                    -> FP32 h -> pack INT4 -> publish validity -> retire exact rows
```

현재 토큰의 모든 Full writer 값은 그 토큰의 앞쪽 reader가 실행될 때 아직 존재하지 않는다. 새 토큰은 exact tier로 읽으며 완성된 과거 토큰만 code로 publish한다. graph의 writer-ready bitmap과 commit epoch를 만들고 late writer 전에 pack하지 않는다. `ggml_build_forward_expand`만 믿지 말고 encode/commit/read의 dependency tensor를 연결한다. source alias와 replay에서는 추가 write가 없다.

prefill은 초기 chunk 내부에서 기존 exact Attention을 유지하고, 이전 chunk는 coded/exact 혼합으로 읽는다. chunk 끝에 모든 source가 준비된 토큰을 encode한다. chunked prefill, multi-turn append를 공식 assertion 경로와 달리 구현해야 한다. chunk schedule에 따라 compression 시점이 달라져 출력이 달라질 수 있으므로 Paged 두 모드에서 같은 n_batch/n_ubatch/chunk schedule을 강제하고 기록한다. chunk-invariance는 별도 품질 실험이며 Bit-Exact 필수 범위로 몰래 추가하거나 제거하지 않는다.

Full exact tier는 sink S, recent 최소 W, flush staging 최대 B-1를 갖는다. W=128,B=16,S=4는 시작 후보다. SWA exact는 window=1024이며 sink pinning 때문에 SWA mask 밖 토큰을 보이게 하면 안 된다. runtime layout은 source별 K `[dK,H,T]`, V `[dV,H,T]` ggml view, code `[row_bytes,P,npages] I8`, h `[r,B] F32`, WK/WV는 CODEC_TRAINING의 디스크 operand와 CUDA runtime prepack을 구분한다. CUDA prepack은 WK `[r_j,dK,H]`, WV `[dV,r_j,H]` 같은 ne를 선택할 수 있다. 수학 shape와 ggml ne를 혼동하지 않는다.

## CUDA Graph와 scheduling

현 ggml CUDA graph는 Volta 이상에서 사용 가능하지만 high-precision mode 등으로 비활성화될 수 있다. `ggml_cuda_graph_check_compability`, update_required, graph_key 및 tensor property 검사를 살펴 latent op의 data/op_params 변화가 추적되도록 한다. device table/length/mask/epoch/scratch 주소는 capture 동안 고정하고 내용만 같은 stream에서 update한다. allocator/COW와 host decision은 capture 밖에서 수행한다. encode flush/nonflush graph variant를 미리 만들거나 fixed maximum masked work를 사용한다.

pool relocation/codec 교체/shape 변경시 synchronize 후 invalidate/recapture한다. page 순서, free count, pointer alignment를 보고 다른 수치 kernel을 선택하지 않는다. GEMM algorithm/workspace/precision은 session plan에 고정한다. graph 켜짐/꺼짐 각각에서 Paged parity를 검증하고 graph capture가 실제 됐는지도 측정한다.

Continuous batching은 sequence별 encoded watermark, recent ring, writer-ready state, position map을 가진다. 길이가 다른 sequence를 batch로 모아도 다른 sequence token이나 scale에 접근하지 않는다. batching으로 projection GEMM의 M이 바뀌면 arithmetic도 바뀔 수 있으므로 배치 구성은 exact 비교 조건에 포함한다. page allocator가 microbatch 분할을 바꾸지 않게 충분한 동일 logical capacity를 확보한다. 실패하면 양쪽 모두 같은 logical chunk로 retry하고 transaction은 원상 복구한다.

## 호환성 및 확장 원칙

KVBits OFF면 memory 선택 및 Attention graph는 기존 경로를 유지한다. ON은 codec/group를 먼저 검증하고 하나의 latent memory를 선택한 뒤 allocator만 Paged 옵션으로 고른다. 기존 create_memory의 Paged early return에 latent를 끼워 넣기만 하는 방식은 피한다. 외부 옵션은 common/arg 및 context params에서 기존 도구에 추가하고 새 CLI binary를 만들지 않는다.

지원 불가 backend, 손상 codec, 다른 model/adapter, unsupported multimodal position semantics는 allocation 전에 명시 오류를 준다. 실제로 없는 kernel에 CPU fallback을 허용해 CUDA 검증을 통과시키지 않는다. CPU numerical reference는 테스트 목적이고 production CPU 지원은 별도다. multi-GPU는 group writer가 한 device에 있는 경우부터 시작한다. 여러 device에 걸친 h 합산/수치 순서와 통신량은 별도 설계 후 enable한다. 현재 Paged는 CPU+한 GPU 제한이므로 초기 release의 명시 제약으로 기록한다.

기존 state format은 바꾸지 않고 latent state에 별도 version/magic을 둔다. codec reference/fingerprint, source descriptors, encoded p, logical p, masks, exact bytes, latent bytes, flush state, prefix refs를 저장한다. 검증 완료 전 current state를 교체하지 않는 transactional restore를 유지한다. codec를 요청 중 바꾸거나 다른 codec의 prefix를 붙이지 않는다.
