#pragma once

// The tile, warp mapping, and prefetch schedule follow volta-nvfp4.cu.
__device__ __forceinline__ void g16_mma884(float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    NO_DEVICE_CODE;
#endif
}

// ACT selects G16, Q8_1, or FP16 activation staging.
template<int ACT>
static __device__ __forceinline__ float expert_activation_value(const void * activation, int row, int index, int rows) {
    if constexpr (ACT == 0) {
        const auto & q = static_cast<const block_q4_g16 *>(activation)[size_t(index/32)*rows + row];
        const auto * bytes = reinterpret_cast<const uint8_t *>(q.qs);
        return __half2float(q.d[(index%32)/16])*(int((bytes[index%16] >> (4*((index%32)/16))) & 15) - 8);
    } else if constexpr (ACT == 1) {
        const auto & q = static_cast<const block_q8_1 *>(activation)[size_t(index/32)*rows + row];
        return __half2float(__low2half(q.ds))*q.qs[index%32];
    } else {
        const auto * values = reinterpret_cast<const half *>(static_cast<const uint4 *>(activation) + size_t(index/8)*rows + row);
        return __half2float(values[index%8]);
    }
}

template<int BM, int BK, int UNROLL, int ACT = 0>
struct g16_mma_tile {
    static constexpr int BN = 64;
    static constexpr int WM = 2;
    static constexpr int WN = 2;
    static constexpr int threads = (BM/(WM*8))*(BN/(WN*32))*32;

    template<int ROWS>
    struct prefetch {
        static constexpr int count = (BK/32)*ROWS;
        static constexpr int slots = (count + threads - 1)/threads;
        uint32_t words[slots][ACT == 0 ? 4 : 16];
        uint32_t scales[slots];
    };

    template<int ROWS, bool WEIGHT = false>
    static __device__ __forceinline__ void load(const void * packed, const int32_t * source_rows, size_t weight_stride,
            prefetch<ROWS> & pf, int row0, int k0, int rows, int k, int quant_rows) {
        if (threadIdx.x >= threads) {
            return;
        }
        constexpr int k_tile = BK/32;
        #pragma unroll
        for (int slot = 0; slot < prefetch<ROWS>::slots; ++slot) {
            const int i = threadIdx.x + slot*threads;
            const int row = row0 + (WEIGHT ? i/k_tile : i%ROWS);
            const int kb = k0/32 + (WEIGHT ? i%k_tile : i/ROWS);
            pf.scales[slot] = 0;
            #pragma unroll
            for (int j = 0; j < (ACT == 0 || WEIGHT ? 4 : 16); ++j) {
                pf.words[slot][j] = ACT == 0 || WEIGHT ? 0x88888888u : 0;
            }
            if (i < prefetch<ROWS>::count && row < rows && kb < k/32) {
                if constexpr (WEIGHT) {
                    const auto & w = *reinterpret_cast<const block_q4_0 *>(static_cast<const char *>(packed) + size_t(row)*weight_stride + size_t(kb)*sizeof(block_q4_0));
                    const uint32_t d = __half_as_ushort(w.d);
                    pf.scales[slot] = d | (d << 16);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        pf.words[slot][j] = load_weight(w.qs + 4*j);
                    }
                } else if constexpr (ACT == 2) {
                    const int source = source_rows ? source_rows[row] : row;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint4 value = static_cast<const uint4 *>(packed)[size_t(kb*4 + j)*quant_rows + source];
                        pf.words[slot][4*j] = value.x;
                        pf.words[slot][4*j + 1] = value.y;
                        pf.words[slot][4*j + 2] = value.z;
                        pf.words[slot][4*j + 3] = value.w;
                    }
                } else if constexpr (ACT == 1) {
                    const int source = source_rows ? source_rows[row] : row;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        const float lo = expert_activation_value<ACT>(packed, source, kb*32 + 2*j, quant_rows);
                        const float hi = expert_activation_value<ACT>(packed, source, kb*32 + 2*j + 1, quant_rows);
                        pf.words[slot][j] = uint32_t(__half_as_ushort(__float2half_rn(lo))) |
                            (uint32_t(__half_as_ushort(__float2half_rn(hi))) << 16);
                    }
                } else {
                    const auto & a = static_cast<const block_q4_g16 *>(packed)[size_t(kb)*quant_rows + (source_rows ? source_rows[row] : row)];
                    pf.scales[slot] = uint32_t(__half_as_ushort(a.d[0])) | (uint32_t(__half_as_ushort(a.d[1])) << 16);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        pf.words[slot][j] = a.qs[j];
                    }
                }
            }
        }
    }

    static __device__ __forceinline__ int bank_row(int row) {
        return row ^ (((row >> 3) & 1) << 2);
    }

    static __device__ __forceinline__ uint32_t decode_pair(uint32_t codes, uint32_t scale) {
        uint32_t value = (codes & 0x000f000fu) | 0x64006400u;
        asm("sub.rn.f16x2 %0, %0, %1;" : "+r"(value) : "r"(0x64086408u));
        asm("mul.rn.f16x2 %0, %0, %1;" : "+r"(value) : "r"(scale));
        return value;
    }

    template<int ROWS, bool SWIZZLE = false, bool WEIGHT = false>
    static __device__ __forceinline__ void commit(const prefetch<ROWS> & pf, uint4 tile[BK/8][ROWS], int * wide_scale) {
        if (threadIdx.x >= threads) {
            return;
        }
        constexpr int k_tile = BK/32;
        #pragma unroll
        for (int slot = 0; slot < prefetch<ROWS>::slots; ++slot) {
            const int i = threadIdx.x + slot*threads;
            if (i < prefetch<ROWS>::count) {
                const int r = WEIGHT ? i/k_tile : i%ROWS;
                const int kb = WEIGHT ? i%k_tile : i/ROWS;
                const int row = SWIZZLE ? bank_row(r) : r;
                if ((pf.scales[slot] & 0x7fffu) > 0x6fffu || ((pf.scales[slot] >> 16) & 0x7fffu) > 0x6fffu) {
                    atomicExch(wide_scale, 1);
                }
                if constexpr (ACT != 0 && !WEIGHT) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        tile[4*kb + j][row] = make_uint4(pf.words[slot][4*j], pf.words[slot][4*j + 1],
                            pf.words[slot][4*j + 2], pf.words[slot][4*j + 3]);
                    }
                } else {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint32_t d = (pf.scales[slot] >> (16*h)) & 0xffffu;
                        const uint32_t scale = d | (d << 16);
                        #pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            const uint32_t x = pf.words[slot][2*j] >> (h*4);
                            const uint32_t y = pf.words[slot][2*j + 1] >> (h*4);
                            tile[4*kb + 2*h + j][row] = make_uint4(
                                decode_pair(__byte_perm(x, 0u, 0x4140), scale),
                                decode_pair(__byte_perm(x, 0u, 0x4342), scale),
                                decode_pair(__byte_perm(y, 0u, 0x4140), scale),
                                decode_pair(__byte_perm(y, 0u, 0x4342), scale));
                        }
                    }
                }
            }
        }
    }

    static __device__ __forceinline__ void run(const void * a, const char * b, float * c,
            int m0, int m_hi, int n0, int n, int k, int quant_rows, size_t weight_stride,
            const int32_t * source_rows, const int32_t * output_rows, uint4 * smem) {
        auto (*as)[BM] = reinterpret_cast<uint4 (*)[BM]>(smem);
        auto (*bs)[BN] = reinterpret_cast<uint4 (*)[BN]>(smem + (BK/8)*BM);
        __shared__ int wide_scale;
        if (threadIdx.x == 0) {
            wide_scale = 0;
        }
        __syncthreads();
        const bool active = threadIdx.x < threads;
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int wm = (warp/(BN/(WN*32)))*(WM*8);
        const int wn = (warp % (BN/(WN*32)))*(WN*32);
        const int group = (lane >> 2) & 3;
        const int idx = (lane & 3) + ((lane & 16) ? 4 : 0);
        const int bidx = bank_row(group*8 + idx);
        float acc[WM][WN][8] = {};
        prefetch<BM> pa;
        prefetch<BN> pb;
        load<BM>(a, source_rows, weight_stride, pa, m0, 0, m_hi, k, quant_rows);
        load<BN, true>(b, nullptr, weight_stride, pb, n0, 0, n, k, quant_rows);
        commit<BM>(pa, as, &wide_scale);
        commit<BN, true, true>(pb, bs, &wide_scale);
        __syncthreads();
        for (int k0 = 0; k0 < k; k0 += BK) {
            const bool has_next = k0 + BK < k;
            if (has_next) {
                load<BM>(a, source_rows, weight_stride, pa, m0, k0 + BK, m_hi, k, quant_rows);
                load<BN, true>(b, nullptr, weight_stride, pb, n0, k0 + BK, n, k, quant_rows);
            }
            if (active) {
                if constexpr (BK >= 64) {
                    #pragma unroll UNROLL
                    for (int w = 0; w < BK/8; w += 2) {
                        uint4 ar[WM], br[WN], an[WM];
                        #pragma unroll
                        for (int mi = 0; mi < WM; ++mi) {
                            ar[mi] = as[w][wm + mi*8 + idx];
                        }
                        #pragma unroll
                        for (int ni = 0; ni < WN; ++ni) {
                            br[ni] = bs[w][wn + ni*32 + bidx];
                        }
                        #pragma unroll
                        for (int mi = 0; mi < WM; ++mi) {
                            an[mi] = as[w + 1][wm + mi*8 + idx];
                        }
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            #pragma unroll
                            for (int mi = 0; mi < WM; ++mi) {
                                #pragma unroll
                                for (int ni = 0; ni < WN; ++ni) {
                                    g16_mma884(acc[mi][ni], h ? ar[mi].z : ar[mi].x, h ? ar[mi].w : ar[mi].y,
                                           h ? br[ni].z : br[ni].x, h ? br[ni].w : br[ni].y);
                                }
                            }
                        }
                        #pragma unroll
                        for (int ni = 0; ni < WN; ++ni) {
                            br[ni] = bs[w + 1][wn + ni*32 + bidx];
                        }
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            #pragma unroll
                            for (int mi = 0; mi < WM; ++mi) {
                                #pragma unroll
                                for (int ni = 0; ni < WN; ++ni) {
                                    g16_mma884(acc[mi][ni], h ? an[mi].z : an[mi].x, h ? an[mi].w : an[mi].y,
                                           h ? br[ni].z : br[ni].x, h ? br[ni].w : br[ni].y);
                                }
                            }
                        }
                    }
                } else {
                    #pragma unroll UNROLL
                    for (int w = 0; w < BK/8; ++w) {
                        uint4 ar[WM], br[WN];
                        #pragma unroll
                        for (int mi = 0; mi < WM; ++mi) {
                            ar[mi] = as[w][wm + mi*8 + idx];
                        }
                        #pragma unroll
                        for (int ni = 0; ni < WN; ++ni) {
                            br[ni] = bs[w][wn + ni*32 + bidx];
                        }
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            #pragma unroll
                            for (int mi = 0; mi < WM; ++mi) {
                                #pragma unroll
                                for (int ni = 0; ni < WN; ++ni) {
                                    g16_mma884(acc[mi][ni], h ? ar[mi].z : ar[mi].x, h ? ar[mi].w : ar[mi].y,
                                           h ? br[ni].z : br[ni].x, h ? br[ni].w : br[ni].y);
                                }
                            }
                        }
                    }
                }
            }
            if (has_next) {
                __syncthreads();
                commit<BM>(pa, as, &wide_scale);
                commit<BN, true, true>(pb, bs, &wide_scale);
                __syncthreads();
            }
        }

        __syncthreads();
        if (wide_scale) {
            for (int i = threadIdx.x; i < BM*BN; i += blockDim.x) {
                const int row = m0 + i/BN;
                const int col = n0 + i%BN;
                if (row < m_hi && col < n) {
                    const int source = source_rows ? source_rows[row] : row;
                    const auto * w = reinterpret_cast<const block_q4_0 *>(b + size_t(col)*weight_stride);
                    float sum = 0.0f;
                    if constexpr (ACT == 0) {
                        for (int kb = 0; kb < k/32; ++kb) {
                            const auto & q = static_cast<const block_q4_g16 *>(a)[size_t(kb)*quant_rows + source];
                            int lo = 0, hi = 0;
                            #pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const uint32_t pw = load_weight(w[kb].qs + 4*j);
                                lo = __dp4a(unpack_signed(pw), unpack_signed(q.qs[j]), lo);
                                hi = __dp4a(unpack_signed(pw >> 4), unpack_signed(q.qs[j] >> 4), hi);
                            }
                            sum = fmaf(__half2float(w[kb].d),
                                fmaf(float(lo), __half2float(q.d[0]), float(hi)*__half2float(q.d[1])), sum);
                        }
                    } else {
                        for (int j = 0; j < k; ++j) {
                            const auto & q = w[j/32];
                            const float weight = __half2float(q.d)*(int((q.qs[j%16] >> (4*((j%32)/16))) & 15) - 8);
                            sum = fmaf(weight, expert_activation_value<ACT>(a, source, j, quant_rows), sum);
                        }
                    }
                    c[size_t(output_rows ? output_rows[row] : row)*n + col] = sum;
                }
            }
            return;
        }
        if (active) {
            #pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
                #pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    #pragma unroll
                    for (int j = 0; j < 8; j += 2) {
                        const int row = m0 + wm + mi*8 + (lane & 1) + (j & 2) + ((lane & 16) ? 4 : 0);
                        const int col = n0 + wn + ni*32 + group*8 + (lane & 2) + (j & 4);
                        if (row < m_hi && col < n) {
                            const int out_row = output_rows ? output_rows[row] : row;
                            c[size_t(out_row)*n + col] = acc[mi][ni][j];
                            if (col + 1 < n) {
                                c[size_t(out_row)*n + col + 1] = acc[mi][ni][j + 1];
                            }
                        }
                    }
                }
            }
        }
    }
};

template<int BM, int BK, int UNROLL>
__global__ void mul_mat_q4_g16_mma(const block_q4_g16 * a, const char * b, float * c,
        int m, int n, int k, size_t weight_stride) {
    __shared__ uint4 smem[(BK/8)*(BM + 64)];
    g16_mma_tile<BM, BK, UNROLL>::run(a, b, c, blockIdx.y*BM, m, blockIdx.x*64, n, k, m,
        weight_stride, nullptr, nullptr, smem);
}

template<int ACT>
static __device__ __forceinline__ void g16_mma_8x32_id(const void * a, const char * b, float * c,
        int n, int k, int quant_rows, size_t weight_stride, const ggml_cuda_mm_id_tile_spec & spec,
        const int32_t * source_rows, const int32_t * output_rows, int lane, int n0) {
    const int group = (lane >> 2) & 3;
    const int idx = (lane & 3) + ((lane & 16) ? 4 : 0);
    const int row = spec.col_low + idx;
    const int col = n0 + group*8 + idx;
    const bool va = row < spec.col_high;
    const bool vb = col < n;
    const int source = va ? (source_rows ? source_rows[row] : row) : 0;
    const auto * w = reinterpret_cast<const block_q4_0 *>(b + size_t(col)*weight_stride);
    float acc[8] = {};
    bool wide = false;
    for (int kb = 0; kb < k/32; ++kb) {
        uint32_t aw[ACT == 0 ? 4 : 16] = {}, bw[4] = {};
        uint32_t ad[2] = {}, wd = 0;
        if constexpr (ACT == 0) {
            if (va) {
                const auto & q = static_cast<const block_q4_g16 *>(a)[size_t(kb)*quant_rows + source];
                ad[0] = __half_as_ushort(q.d[0]);
                ad[1] = __half_as_ushort(q.d[1]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    aw[j] = q.qs[j];
                }
            }
        } else if constexpr (ACT == 2) {
            if (va) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint4 value = static_cast<const uint4 *>(a)[size_t(kb*4 + j)*quant_rows + source];
                    aw[4*j] = value.x;
                    aw[4*j + 1] = value.y;
                    aw[4*j + 2] = value.z;
                    aw[4*j + 3] = value.w;
                }
            }
        } else if (va) {
            #pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float lo = expert_activation_value<ACT>(a, source, kb*32 + 2*j, quant_rows);
                const float hi = expert_activation_value<ACT>(a, source, kb*32 + 2*j + 1, quant_rows);
                aw[j] = uint32_t(__half_as_ushort(__float2half_rn(lo))) |
                    (uint32_t(__half_as_ushort(__float2half_rn(hi))) << 16);
            }
        }
        if (vb) {
            wd = __half_as_ushort(w[kb].d);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                bw[j] = load_weight(w[kb].qs + 4*j);
            }
        }
        wide |= (ad[0] & 0x7fffu) > 0x6fffu || (ad[1] & 0x7fffu) > 0x6fffu || (wd & 0x7fffu) > 0x6fffu;
        const uint32_t ws = wd | (wd << 16);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t as = ad[h] | (ad[h] << 16);
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                uint32_t ar[4], br[4];
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    const int word = 2*j + pair/2;
                    const int perm = pair % 2 ? 0x4342 : 0x4140;
                    if constexpr (ACT == 0) {
                        ar[pair] = g16_mma_tile<16, 32, 4>::decode_pair(__byte_perm(aw[word] >> (4*h), 0u, perm), as);
                    } else {
                        ar[pair] = aw[8*h + 4*j + pair];
                    }
                    br[pair] = g16_mma_tile<16, 32, 4>::decode_pair(__byte_perm(bw[word] >> (4*h), 0u, perm), ws);
                }
                g16_mma884(acc, ar[0], ar[1], br[0], br[1]);
                g16_mma884(acc, ar[2], ar[3], br[2], br[3]);
            }
        }
    }
    if (__any_sync(0xffffffff, wide)) {
        const int output_col = n0 + lane;
        if (output_col < n) {
            const auto * weight = reinterpret_cast<const block_q4_0 *>(b + size_t(output_col)*weight_stride);
            for (int r = spec.col_low; r < spec.col_high; ++r) {
                float sum = 0.0f;
                if constexpr (ACT == 0) {
                    for (int kb = 0; kb < k/32; ++kb) {
                        const auto & q = static_cast<const block_q4_g16 *>(a)[size_t(kb)*quant_rows + (source_rows ? source_rows[r] : r)];
                        int lo = 0, hi = 0;
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t pw = load_weight(weight[kb].qs + 4*j);
                            lo = __dp4a(unpack_signed(pw), unpack_signed(q.qs[j]), lo);
                            hi = __dp4a(unpack_signed(pw >> 4), unpack_signed(q.qs[j] >> 4), hi);
                        }
                        sum = fmaf(__half2float(weight[kb].d),
                            fmaf(float(lo), __half2float(q.d[0]), float(hi)*__half2float(q.d[1])), sum);
                    }
                } else {
                    const int input_row = source_rows ? source_rows[r] : r;
                    for (int j = 0; j < k; ++j) {
                        const auto & q = weight[j/32];
                        const float value = __half2float(q.d)*(int((q.qs[j%16] >> (4*((j%32)/16))) & 15) - 8);
                        sum = fmaf(value, expert_activation_value<ACT>(a, input_row, j, quant_rows), sum);
                    }
                }
                c[size_t(output_rows[r])*n + output_col] = sum;
            }
        }
        return;
    }
    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        const int r = spec.col_low + (lane & 1) + (j & 2) + ((lane & 16) ? 4 : 0);
        const int col0 = n0 + group*8 + (lane & 2) + (j & 4);
        if (r < spec.col_high && col0 < n) {
            c[size_t(output_rows[r])*n + col0] = acc[j];
            if (col0 + 1 < n) {
                c[size_t(output_rows[r])*n + col0 + 1] = acc[j + 1];
            }
        }
    }
}

template<int MAX_BM, int ACT = 0>
__global__ void mul_mat_q4_g16_mma_id(const void * a, const char * b, float * c,
        int n, int k, int quant_rows, size_t weight_stride, size_t expert_stride,
        const ggml_cuda_mm_id_tile_spec * tile_spec, const int32_t * source_rows, const int32_t * output_rows, bool compact_tiles) {
    const auto spec = tile_spec[blockIdx.y];
    const int rows = spec.col_high - spec.col_low;
    if (spec.expert < 0 || rows <= 0) {
        return;
    }
    b += size_t(spec.expert)*expert_stride;
    extern __shared__ uint4 smem[];
    const int n0 = blockIdx.x*64;
    if (compact_tiles && rows <= 8) {
        if (threadIdx.x < 64) {
            g16_mma_8x32_id<ACT>(a, b, c, n, k, quant_rows, weight_stride, spec,
                source_rows, output_rows, threadIdx.x & 31, n0 + (threadIdx.x >> 5)*32);
        }
        return;
    }
    if (rows <= 16) {
        g16_mma_tile<16, 32, 4, ACT>::run(a, b, c, spec.col_low, spec.col_high, n0, n, k, quant_rows,
            weight_stride, source_rows, output_rows, smem);
    } else if (rows <= 32) {
        g16_mma_tile<32, 32, 4, ACT>::run(a, b, c, spec.col_low, spec.col_high, n0, n, k, quant_rows,
            weight_stride, source_rows, output_rows, smem);
    } else if (rows <= 64) {
        g16_mma_tile<64, 32, 4, ACT>::run(a, b, c, spec.col_low, spec.col_high, n0, n, k, quant_rows,
            weight_stride, source_rows, output_rows, smem);
    } else if constexpr (MAX_BM >= 128) {
        if (rows <= 128) {
            g16_mma_tile<128, 64, 1, ACT>::run(a, b, c, spec.col_low, spec.col_high, n0, n, k, quant_rows,
                weight_stride, source_rows, output_rows, smem);
        } else if constexpr (MAX_BM >= 192) {
            g16_mma_tile<192, 64, 1, ACT>::run(a, b, c, spec.col_low, spec.col_high, n0, n, k, quant_rows,
                weight_stride, source_rows, output_rows, smem);
        }
    }
}
