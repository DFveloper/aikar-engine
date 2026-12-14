
#pragma once
#include <cuda_runtime.h>
#include <cutlass/arch/memory.h>

static_assert(R2P_MODE == 1);

__device__ __forceinline__
void r2p_load4(
    uint2* d,
    void const* const* ptr,
    unsigned mask
) {
    asm volatile(
        "{\n"
        ".reg .pred p<4>;\n"
        ".reg .b32 t<4>;\n"
        ".reg .b32 v<8>;\n"
        "mov.b32 v0, %0;\n"
        "mov.b32 v1, %1;\n"
        "mov.b32 v2, %2;\n"
        "mov.b32 v3, %3;\n"
        "mov.b32 v4, %4;\n"
        "mov.b32 v5, %5;\n"
        "mov.b32 v6, %6;\n"
        "mov.b32 v7, %7;\n"
        "and.b32 t0, %12, 1;\n"
        "and.b32 t1, %12, 2;\n"
        "and.b32 t2, %12, 4;\n"
        "and.b32 t3, %12, 8;\n"
        "setp.ne.b32 p0, t0, 0;\n"
        "setp.ne.b32 p1, t1, 0;\n"
        "setp.ne.b32 p2, t2, 0;\n"
        "setp.ne.b32 p3, t3, 0;\n"
        "@p0 ld.global.v2.u32 {v0, v1}, [%8];\n"
        "@p1 ld.global.v2.u32 {v2, v3}, [%9];\n"
        "@p2 ld.global.v2.u32 {v4, v5}, [%10];\n"
        "@p3 ld.global.v2.u32 {v6, v7}, [%11];\n"
        "mov.b32 %0, v0;\n"
        "mov.b32 %1, v1;\n"
        "mov.b32 %2, v2;\n"
        "mov.b32 %3, v3;\n"
        "mov.b32 %4, v4;\n"
        "mov.b32 %5, v5;\n"
        "mov.b32 %6, v6;\n"
        "mov.b32 %7, v7;\n"
        "}\n"

        : "+r"(d[0].x), "+r"(d[0].y),
          "+r"(d[1].x), "+r"(d[1].y),
          "+r"(d[2].x), "+r"(d[2].y),
          "+r"(d[3].x), "+r"(d[3].y)
        : "l"(ptr[0]), "l"(ptr[1]),
          "l"(ptr[2]), "l"(ptr[3]),
          "r"(mask)
        : "memory"
    );
}
