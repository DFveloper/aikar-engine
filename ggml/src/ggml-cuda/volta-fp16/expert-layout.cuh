#pragma once

// A group has 512 bytes of quants followed by 64 bytes of FP16 scales.
// Groups can span rows. Expert and gate/up boundaries are group aligned.
struct q4_expert_group {
    uint4 quants[32];
    half scales[32];
};
static_assert(sizeof(q4_expert_group) == 32*sizeof(block_q4_0));

static __device__ __forceinline__ const uint4 & expert_q4_quants(const void * data, int block) {
    return static_cast<const q4_expert_group *>(data)[block/32].quants[block%32];
}

static __device__ __forceinline__ half expert_q4_scale(const void * data, int block) {
    return static_cast<const q4_expert_group *>(data)[block/32].scales[block%32];
}

bool ggml_cuda_volta_expert_layout(const ggml_tensor * w);

// Consecutive groups follow the SM70 K loop. A gate group holds 16 gate and 16 up rows.
static __host__ __device__ __forceinline__ int expert_tile_index(int block, int stride) {
    if (stride == 88) {
        const int row = block/88;
        const int col = row%1408;
        const int r = row-col + (col%704/16)*32 + (col%16) + (col/704)*16;
        return (r/32*88 + block%88)*32 + r%32;
    }
    const int row = block/22;
    return (row/32*22 + block%22)*32 + row%32;
}
