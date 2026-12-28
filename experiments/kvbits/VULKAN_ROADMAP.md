# CUDA 안정화 이후 Vulkan 지원 계획

Vulkan 구현은 IMPLEMENTATION_PLAN 단계12의 CUDA 안정화 보고서 이후에 시작한다. 이번 작업은 문서 설계만 수행했다. CUDA 성능/레이아웃을 Vulkan subgroup 제약에 맞춰 낮추지 않는다.

## 공유할 계약과 backend별 자유도

공유 대상은 codec version/identity, writer-reader/group map, packed odd INT4 논리 형식, nibble order, FP16/Q8 exact policy, RoPE/position semantics, transaction/COW/prefix API, canonical dump와 acceptance gates다. CUDA-specific runtime prepack, head tile, WMMA layout, shared swizzle, graph strategy는 Vulkan 공통 형식으로 강제하지 않는다. Vulkan은 load시 자기 packed matrix variant를 만들어도 된다.

Vulkan 내부에서 Paged ON/OFF만 바꿀 때 code/Attention/logits/token은 bitwise 같아야 한다. CUDA와 Vulkan의 exp2/FMA/GEMM 결과까지 bitwise 같을 필요는 없다. backend별 numerical reference와 품질 gate는 여전히 통과해야 한다.

## 현재 기반

`ggml/src/ggml-vulkan/vulkan-shaders/paged_attn.comp` 및 `ggml-vulkan.cpp`의 PAGED_ATTN dispatch가 현재 존재한다. cache side의 Vulkan Paged 타입은 F16/Q8_KV를 지원하는 조건이며 CPU+단일 accelerator 제한은 현 memory layer에서 온다. 기존 테스트 결과를 새 latent 지원의 근거로 삼지 않는다. 이번 host query에서 V100 Vulkan은 FP16 사용 가능, subgroup32로 보고됐고 P620은 FP16 미지원으로 보고됐다. 실제 backend device enumeration과 capability는 구현 시 다시 조회한다.

## V1: correctness와 capability

수정 대상은 Vulkan supports_op/dispatch, shader build registration 및 제안 `kvbits_encode.comp`, `kvbits_pack.comp`, `kvbits_scores.comp`, `kvbits_values.comp`, `kvbits_reduce.comp`다. 모든 신규 파일명은 후보이다. CPU reference와 같은 tensor/metadata bounds를 확인하고, F16 storage와 arithmetic/subgroup feature가 없으면 명시적으로 거부하거나 별도 검증된 FP32 fallback profile을 제공한다.

처음은 two-pass FP32 score/softmax/u 및 explicit INT4 unpack으로 구현한다. source별 shape와 nonrotary/proportional RoPE, Q8 66B block alignment, cV mass, exact-only SWA를 포함한다. DISPATCH 경계의 memory barrier와 encode->publish->read ordering을 검증한다. host dirty table update와 descriptor set lifetime은 in-flight queue completion 전 해제하지 않는다.

선행은 frozen CUDA schema 및 CPU fixture다. `test-backend-ops -b Vulkan1 -o 'KVBITS_.*'`는 미래 op filter 명령이며 실제 backend 이름은 재확인한다. A numerical gate와 Q8/pack byte fixture, malformed input/capability 거부를 통과해야 한다. 실패하면 shader phase별 dump를 CPU와 비교하고 integer offset/row stride부터 확인한다.

## V2: Paged parity 및 lifecycle

두 allocator가 동일 shader, fixed logical tile와 same reduction tree를 사용한다. physical page order/page size로 dispatch partition을 바꾸지 않는다. FP16 rounding 및 Q8 quantizer를 shader 하나로 통합하고 nonpaged exact write의 별도 경로를 사용하지 않는다.

VALIDATION의 P1/3/7/16/31/32/64/128, shuffled pages, COW/partial prefix/shift/sequence isolation/restore matrix를 Vulkan에서 반복한다. 미래 `test-kv-cache --kvbits-suite paged-bitexact --kvbits-type f16 --kvbits-case all`에 backend 선택을 추가하고 q8_kv도 실행한다. raw memcmp=0 외에는 통과로 세지 않는다. subgroup size specialization을 바꾸는 경우 ON/OFF pair에서 동일하게 고정한다.

## V3: 품질과 최적화

Gemma/M2 전체 모델과 32K/128K/262K 품질 gate를 재실행한다. shader math가 CUDA와 조금 다르면 codec 품질도 다시 확인해야 한다. serving validation은 prefix retain/fork, cancel/retry 및 context shift를 포함한다.

성능은 two-pass vs online, subgroup head tile, code tile와 shared memory, vendor matrix instructions의 capability별 후보를 비교한다. 온라인 u accumulator의 pressure가 높으면 two-pass를 유지한다. Vulkan pipeline cache/command buffer reuse 및 table updates를 측정하되 CUDA Graph 수치를 Vulkan에 대입하지 않는다. 같은 backend의 FP16/Q8 기존 구현을 baseline으로 한다.

통과 조건은 Vulkan 내부 Bit-Exact, 안정성, 공개한 지원 범위 및 재현 가능한 성능/품질 보고서다. SM70 CUDA 구현이 이미 검증됐다면 Vulkan을 위해 공통 type/ABI를 바꿀 때 CUDA 회귀를 전부 실행한다. 실패시 Vulkan-specific prepack/layout을 선택하는 것이 우선 대안이다.
