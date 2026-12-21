#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/volta-fp16/exact-q4.cuh"
#include "ggml-cuda/volta-fp16/kernel.cuh"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

static __global__ void reference(mmq_args args, float * dst, bool gated) {
    const int i = threadIdx.x;
    const auto tile = args.tile_spec[blockIdx.y];
    const int j = tile.col_low + blockIdx.x;
    if (j >= tile.col_high) {
        return;
    }
    float sum[2] = {};
    for (int z = 0; z <= int(gated); ++z) {
        const auto * w = (const block_q4_0 *) (z ? args.fusion.gate : args.x) + tile.expert*args.stride_channel_x + i*args.stride_row_x;
        for (int p = 0; p < args.ncols_x/32; ++p) {
            const auto & y = ((const block_q8_1_mmq *) args.y)[(p/4)*args.ncols_y + j];
            int u[8], v[4];
            for (int q = 0; q < 4; ++q) {
                v[q] = get_int_b2(w[p].qs, q);
                u[2*q]   = ((const int *) y.qs)[p%4*8 + q];
                u[2*q+1] = ((const int *) y.qs)[p%4*8 + q + 4];
            }
            sum[z] += vec_dot_q4_0_q8_1_impl<4>(v, u, __half2float(w[p].d), y.ds4[p%4]);
        }
    }
    dst[args.ids_dst[j]*args.nrows_dst+i] = gated ? ggml_cuda_op_glu_single(GGML_GLU_OP_GEGLU, sum[1], sum[0], 0) : sum[0];
}

template<class T>
static T * allocate(size_t n) {
    T * p;
    GGML_ASSERT(cudaMallocManaged(&p, n*sizeof(T)) == cudaSuccess);
    return p;
}

static void check_upload(bool gate) {
    auto backend = ggml_backend_cuda_init(0);
    auto ctx = ggml_init({2 << 20, nullptr, true});
    auto w = ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_0, gate ? 2816 : 704, gate ? 1408 : 2816, 128);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer);
    ggml_backend_buffer_set_usage(buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<uint8_t> bytes(ggml_nbytes(w)), readback(bytes.size());
    for (size_t i = 0; i < bytes.size(); ++i) {
        bytes[i] = (i*13 + i/31) & 255;
    }
    ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
    uint8_t group[sizeof(q4_expert_group)];
    GGML_ASSERT(cudaMemcpy(group, w->data, sizeof(group), cudaMemcpyDeviceToHost) == cudaSuccess);
    for (int i = 0; i < 32; ++i) {
        const int block = gate ? (i%16 + (i/16)*704)*88 : i*22;
        GGML_ASSERT(!std::memcmp(group + 16*i, bytes.data() + 18*block + 2, 16));
        GGML_ASSERT(!std::memcmp(group + 512 + 2*i, bytes.data() + 18*block, 2));
    }
    ggml_backend_tensor_get(w, readback.data(), 0, bytes.size());
    GGML_ASSERT(readback == bytes);
    ggml_backend_tensor_set(w, bytes.data(), 0, bytes.size());
    bytes[575] ^= 1;
    ggml_backend_tensor_set(w, bytes.data()+575, 575, 2);
    ggml_backend_tensor_get(w, readback.data(), 0, bytes.size());
    GGML_ASSERT(readback == bytes);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static __global__ void reference_adapter(const float2 * w, const float2 * x, const float * base, float * dst, float scale) {
    const int row = (blockIdx.x*blockDim.x + threadIdx.x)/8;
    const int lane = threadIdx.x%8;
    const float2 a = w[row*8 + lane];
    const float2 b = x[lane];
    float sum = 0.0f;
    ggml_cuda_mad(sum, a.x, b.x);
    ggml_cuda_mad(sum, a.y, b.y);
    sum = warp_reduce_sum<8>(sum);
    if (lane == 0) {
        dst[row] = base[row] + __fmul_rn(sum, scale);
    }
}

static __global__ void reference_rank(const float2 * a, const float2 * x, const float * mod, float * rank, int k) {
    const int t = threadIdx.x;
    float sum = 0.f;
    for (int i = t; i < k/2; i += 256) {
        ggml_cuda_mad(sum, a[blockIdx.x*(k/2)+i], x[i]);
    }
    __shared__ float partial[8];
    sum = warp_reduce_sum<32, true>(sum);
    if (t%32 == 0) {
        partial[t/32] = sum;
    }
    __syncthreads();
    if (t < 32) {
        sum = warp_reduce_sum<32, true>(t < 8 ? partial[t] : 0.f);
        if (t == 0) {
            rank[blockIdx.x] = sum*mod[blockIdx.x];
        }
    }
}

static void check_single_adapter(int k, int n, int sms) {
    std::mt19937 gen(321);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    auto x = allocate<float2>(k/2);
    auto a = allocate<float2>(8*k);
    auto b = allocate<float2>(8*n);
    auto mod = allocate<float>(16);
    auto rank = allocate<float>(16);
    auto tmp = allocate<half>(k);
    auto ref = allocate<float>(n);
    auto dst = allocate<float>(n);
    const int blocks = n*(k/32);
    auto w = allocate<uint4>(blocks + blocks/8);
    for (int i = 0; i < blocks; ++i) {
        w[i] = make_uint4(gen(), gen(), gen(), gen());
        reinterpret_cast<half *>(w + blocks)[i] = __float2half(0.025f*dist(gen));
    }
    for (int i = 0; i < 8*k; ++i) {
        a[i] = make_float2(dist(gen), dist(gen));
        if (i < k/2) {
            x[i] = make_float2(dist(gen), dist(gen));
        }
        if (i < 16) {
            mod[i] = dist(gen);
        }
    }
    for (int i = 0; i < 8*n; ++i) {
        b[i] = make_float2(dist(gen), dist(gen));
    }
    ggml_cuda_volta_q4_vec(w, reinterpret_cast<float *>(x), tmp, ref, n, k, nullptr, nullptr, false, false, nullptr);
    reference_rank<<<16, 256>>>(a, x, mod, rank, k);
    reference_adapter<<<n/16, 128>>>(b, reinterpret_cast<float2 *>(rank), ref, ref, -0.75f);
    GGML_ASSERT(cudaMemset(tmp, 0, k*sizeof(half)) == cudaSuccess);
    GGML_ASSERT(cudaMemset(rank, 0, 16*sizeof(float)) == cudaSuccess);
    GGML_ASSERT(ggml_cuda_volta_q4_lora_single(w, x, a, mod, b, -0.75f, dst, n, k, tmp, rank, sms, nullptr));
    GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
    GGML_ASSERT(std::memcmp(ref, dst, n*sizeof(float)) == 0);
    for (void * ptr : std::vector<void *>{w, x, a, b, mod, rank, tmp, ref, dst}) {
        GGML_ASSERT(cudaFree(ptr) == cudaSuccess);
    }
}

static void check_qkv_decode() {
    std::mt19937 gen(123);
    auto x = allocate<float>(2816);
    auto tmp = allocate<half>(2816);
    auto ref = allocate<float>(8192);
    auto dst = allocate<float>(8192);
    for (int i = 0; i < 2816; ++i) {
        x[i] = std::uniform_real_distribution<float>(-1.f, 1.f)(gen);
    }
    auto packed = [&](int rows) {
        const int blocks = rows * 88;
        auto w = allocate<uint4>(blocks + blocks/8);
        auto scales = reinterpret_cast<half *>(w + blocks);
        for (int i = 0; i < blocks; ++i) {
            w[i] = make_uint4(gen(), gen(), gen(), gen());
            scales[i] = __float2half(std::uniform_real_distribution<float>(0.001f, 0.25f)(gen));
        }
        return w;
    };
    auto q = packed(4096);
    auto k = packed(2048);
    auto v = packed(2048);
    ggml_cuda_volta_q4_vec(q, x, tmp, ref,      4096, 2816, nullptr, nullptr, false, false, nullptr);
    ggml_cuda_volta_q4_vec(k, x, tmp, ref+4096, 2048, 2816, nullptr, nullptr, false, false, nullptr);
    ggml_cuda_volta_q4_vec(v, x, tmp, ref+6144, 2048, 2816, nullptr, nullptr, false, false, nullptr);
    ggml_cuda_volta_q4_qkv(x, tmp, q, k, v, dst, dst+4096, dst+6144, nullptr);
    GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
    GGML_ASSERT(std::memcmp(ref, dst, 8192*sizeof(float)) == 0);

    auto rank = allocate<float2>(8);
    auto adapter = allocate<float2>(4096*8);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);
    for (int i = 0; i < 4096*8; ++i) {
        adapter[i] = make_float2(dist(gen), dist(gen));
        if (i < 8) {
            rank[i] = make_float2(dist(gen), dist(gen));
        }
    }
    reference_adapter<<<256, 128>>>(adapter, rank, ref, ref, 0.75f);
    ggml_cuda_volta_q4_lora(q, tmp, dst, 4096, 2816, adapter, rank, 0.75f, nullptr);
    GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
    GGML_ASSERT(std::memcmp(ref, dst, 4096*sizeof(float)) == 0);
    for (void * p : std::vector<void *>{x, tmp, ref, dst, q, k, v, rank, adapter}) {
        GGML_ASSERT(cudaFree(p) == cudaSuccess);
    }
}

static void check_expert_mma(bool gate) {
    constexpr int rows = 115;
    const int k = gate ? 2816 : 704;
    const int n = gate ? 704 : 2816;
    const int planes = gate ? 2 : 1;
    auto w = allocate<block_q4_0>(2*planes*n*(k/32));
    auto x = allocate<float>(rows*k);
    auto y = allocate<float>(rows*n);
    auto compact = allocate<half>((rows+63)*k);
    auto src = allocate<int>(rows);
    auto out = allocate<int>(rows);
    auto scales = allocate<float>(2);
    scales[0] = 0.75f;
    scales[1] = 1.25f;
    auto tiles = allocate<ggml_cuda_mm_id_tile_spec>(4);
    tiles[0] = {1, 0, 64, 0};
    tiles[1] = {0, 64, 65, 0};
    tiles[2] = {0, 65, rows, 0};
    tiles[3] = {};

    std::mt19937 rng(587);
    for (int r = 0; r < rows; ++r) {
        src[r] = rows-1-r;
        out[r] = (r+5)%rows;
    }
    for (int i = 0; i < rows*k; ++i) {
        x[i] = (int(rng()%97)-48)/63.0f;
    }
    for (int i = 0; i < 2*planes*n*(k/32); ++i) {
        w[i].d = __float2half((int(rng()%9)-4)/512.f);
        for (auto & byte : w[i].qs) {
            byte = rng();
        }
    }
    ggml_cuda_volta_q4_experts(x, w, y, compact, src, out, tiles, 4, rows, gate, nullptr, gate ? nullptr : scales);
    GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);

    // Sample columns across all thread blocks, including the last column.
    for (int r = 0; r < rows; ++r) {
        for (int c = n-1; c >= 0; c -= 17) {
            float v[2] = {};
            for (int b = 0; b < planes; ++b) {
                const auto * row = w + (((r < 64)*planes + b)*n + c)*(k/32);
                for (int j = 0; j < k; ++j) {
                    const auto & block = row[j/32];
                    const int q = (block.qs[j%16] >> (4*((j/16)%2))) & 15;
                    v[b] += __half2float(block.d)*(q-8)*__half2float(__float2half(x[src[r]*k+j]));
                }
            }
            const float g = v[0];
            const float expected = gate ? v[1]*0.5f*g*(1 + tanhf(0.7978845608028654f*g*(1 + 0.044715f*g*g))) : g*scales[r < 64];
            GGML_ASSERT(fabsf(expected - y[out[r]*n+c]) < 1e-4f);
        }
    }
    auto tiled = allocate<q4_expert_group>(2*planes*n*(k/32)/32);
    auto check = allocate<float>(rows*n);
    for (int i = 0; i < 2*planes*n*(k/32); ++i) {
        const int pos = expert_tile_index(i, k/32);
        memcpy(&tiled[pos/32].quants[pos%32], w[i].qs, 16);
        tiled[pos/32].scales[pos%32] = w[i].d;
    }
    ggml_cuda_volta_q4_experts(x, tiled, check, compact, src, out, tiles, 4, rows, gate, nullptr, gate ? nullptr : scales, true);
    GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
    GGML_ASSERT(!std::memcmp(check, y, rows*n*sizeof(float)));
    if (gate) {
        // Use the same packed bytes for both projections, with independent expert strides.
        auto reference = allocate<float>(rows*2816);
        auto fused = allocate<float>(rows*2816);
        auto hidden = allocate<half>((rows+63)*704);
        ggml_cuda_volta_q4_experts(y, tiled, reference, hidden, out, out, tiles, 4, rows, false, nullptr, scales, true);
        ggml_cuda_volta_q4_ffn(x, tiled, tiled, scales, fused, compact, hidden, src, out, tiles, 4, rows, nullptr, true);
        GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
        GGML_ASSERT(std::memcmp(reference, fused, rows*2816*sizeof(float)) == 0);

        constexpr int tile_count = (rows + 63)/64 + 128;
        auto grouped_tiles = allocate<ggml_cuda_mm_id_tile_spec>(tile_count);
        auto ordered_tiles = allocate<ggml_cuda_mm_id_tile_spec>(tile_count + 1);
        auto routes = allocate<int>(rows);
        auto grouped_src = allocate<int>(rows);
        auto grouped_out = allocate<int>(rows);
        for (int route_stride : {4, 25}) {
            for (int r = 0; r < rows; ++r) {
                routes[r] = r%19 == 0 ? -1 : (r%route_stride == 0 ? 1 : 0);
            }
            GGML_ASSERT(cudaMemsetAsync(grouped_tiles, 0, tile_count*sizeof(*grouped_tiles)) == cudaSuccess);
            ggml_cuda_launch_mm_ids_helper(routes, grouped_src, grouped_out, grouped_tiles, 128, rows, 1, 1, 64, 1, 1, false,
                reference, 2816, 2816, 2816, nullptr);
            ggml_cuda_volta_q4_ffn(x, tiled, tiled, scales, reference, compact, hidden, grouped_src, grouped_out, grouped_tiles, tile_count, rows, nullptr, true);
            for (bool tall : {false, true}) {
                ggml_cuda_launch_mm_ids_helper(routes, grouped_src, grouped_out, grouped_tiles, 128, rows, 1, 1, 64, 1, 1, false,
                    fused, 2816, 2816, 2816, nullptr);
                ggml_cuda_volta_q4_ffn(x, tiled, tiled, scales, fused, compact, hidden, grouped_src, grouped_out, grouped_tiles,
                    tile_count, rows, nullptr, true, ordered_tiles, tall);
                GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
                GGML_ASSERT(std::memcmp(reference, fused, rows*2816*sizeof(float)) == 0);
            }
        }

        auto ids = allocate<int>(8);
        for (int i = 0; i < 8; ++i) {
            ids[i] = i == 3 ? -1 : i%2;
        }
        ggml_cuda_volta_q4_vec(tiled, x, compact, check, 704, 2816, ids, nullptr, false, true, nullptr);
        ggml_cuda_volta_q4_down_vec(tiled, check, hidden, reference, ids, scales, nullptr);
        ggml_cuda_volta_q4_ffn_vec(x, tiled, tiled, scales, fused, compact, hidden, ids, nullptr);
        GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
        GGML_ASSERT(std::memcmp(reference, fused, 8*2816*sizeof(float)) == 0);
        for (void * p : std::vector<void *>{ids, hidden, reference, fused, routes, grouped_src, grouped_out, grouped_tiles, ordered_tiles}) {
            GGML_ASSERT(cudaFree(p) == cudaSuccess);
        }
    }
    GGML_ASSERT(cudaFree(tiled) == cudaSuccess);
    GGML_ASSERT(cudaFree(check) == cudaSuccess);
    if (gate) {
        auto reference = allocate<float>(rows*2816);
        auto fused = allocate<float>(rows*2816);
        auto hidden = allocate<half>((rows+63)*704);
        ggml_cuda_volta_q4_experts(y, w, reference, hidden, out, out, tiles, 4, rows, false, nullptr, scales);
        ggml_cuda_volta_q4_ffn(x, w, w, scales, fused, compact, hidden, src, out, tiles, 4, rows, nullptr);
        GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
        GGML_ASSERT(std::memcmp(reference, fused, rows*2816*sizeof(float)) == 0);
        GGML_ASSERT(cudaFree(reference) == cudaSuccess);
        GGML_ASSERT(cudaFree(fused) == cudaSuccess);
        GGML_ASSERT(cudaFree(hidden) == cudaSuccess);
    }
    for (void * p : std::vector<void *>{w, x, y, compact, src, out, tiles, scales}) {
        GGML_ASSERT(cudaFree(p) == cudaSuccess);
    }
}

int main() {
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess || prop.major != 7 || prop.minor != 0) {
        return 77;
    }
    check_upload(false);
    check_upload(true);
    check_qkv_decode();
    if (prop.cooperativeLaunch && prop.multiProcessorCount >= 80) {
        check_single_adapter(2816, 4096, prop.multiProcessorCount);
        check_single_adapter(2816, 8192, prop.multiProcessorCount);
        check_single_adapter(4096, 2816, prop.multiProcessorCount);
        check_single_adapter(8192, 2816, prop.multiProcessorCount);
    }
    check_expert_mma(true);
    check_expert_mma(false);
    std::mt19937 gen(48);
    constexpr int m = 40;
    for (bool gated : { false, true }) {
        const int k = gated ? 2816 : 704;
        const int n = gated ? 16 : 32;
        const int blocks = k/32;
        auto w = allocate<block_q4_0>(4*n*blocks);
        auto packed = allocate<q4_expert_group>(4*n*blocks/32);
        auto x = allocate<block_q8_1_mmq>((blocks+3)/4*m);
        auto tile = allocate<ggml_cuda_mm_id_tile_spec>(2);
        auto ids = allocate<int>(m);
        auto out = allocate<float>(m*n);
        auto fragments = allocate<uint2>(2*32*k/4);
        auto ref = allocate<float>(m*n);
        for (int i = 0; i < 4*n*blocks; ++i) {
            w[i].d = __float2half((int(gen()%101)-50)*0.0007f);
            for (auto & b : w[i].qs) {
                b = gen();
            }
            std::memcpy(&packed[i/32].quants[i%32], w[i].qs, 16);
            packed[i/32].scales[i%32] = w[i].d;
        }
        for (int i = 0; i < (blocks+3)/4*m; ++i) {
            for (auto & d : x[i].ds4) {
                d = __floats2half2_rn((gen()%100)*0.001f, int(gen()%100)-50);
            }
            for (auto & b : x[i].qs) {
                b = gen();
            }
        }
        for (int i = 0; i < m; ++i) {
            ids[i] = m-1-i;
        }

        mmq_args args = {};
        args.x = (const char *) w;
        args.fusion.gate = w + 2*n*blocks;
        args.fusion.glu_op = GGML_GLU_OP_GEGLU;
        args.ncols_x = k;
        args.stride_channel_x = n*blocks;
        args.stride_row_x = blocks;
        args.ncols_y = m;
        args.nrows_dst = n;
        args.y = (const int *) x;
        args.ids_dst = ids;
        args.tile_spec = tile;
        args.dst = out;
        mmq_args reordered = args;
        reordered.x = (const char *) packed;
        reordered.fusion.gate = packed + 2*n*blocks/32;
        for (int rows = 0; rows <= 32; ++rows) {
            const int warps = std::max(1, (rows+7)/8);
            tile[0] = {0, 0, 3, 0};
            tile[1] = {1, 5, 5+rows, 0};
            const size_t bytes = sizeof(float)*m*n;
            std::memset(out, 0xad, bytes);
            std::memset(ref, 0xad, bytes);
            reference<<<dim3(32,2),n>>>(args, ref, gated);
            prepare_q8_mma<<<dim3(blocks,2), warps*64>>>(args, fragments);
            if (gated) {
                exact_q4_experts<true><<<dim3(1,2),dim3(32,warps)>>>(args, fragments);
            } else {
                exact_q4_experts<false><<<dim3(1,2),dim3(32,warps)>>>(args, fragments);
            }
            GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
            if (std::memcmp(out, ref, bytes)) {
                std::fprintf(stderr, "Q4 MMA mismatch for gated=%d rows=%d\n", gated, rows);
                return 1;
            }
            std::memset(out, 0xad, bytes);
            if (gated) {
                exact_q4_experts<true, true><<<dim3(1,2),dim3(32,warps)>>>(reordered, fragments);
            } else {
                exact_q4_experts<false, true><<<dim3(1,2),dim3(32,warps)>>>(reordered, fragments);
            }
            GGML_ASSERT(cudaDeviceSynchronize() == cudaSuccess);
            GGML_ASSERT(!std::memcmp(out, ref, bytes));
        }
        for (void * p : std::initializer_list<void *> { w, packed, x, tile, ids, out, ref, fragments }) {
            GGML_ASSERT(cudaFree(p) == cudaSuccess);
        }
    }
    return 0;
}
