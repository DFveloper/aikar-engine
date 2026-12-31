#pragma once

#include <cutlass/arch/memory.h>
#include <cutlass/array.h>
#include <cutlass/cutlass.h>
#include <cutlass/numeric_types.h>
#include <cutlass/transform/threadblock/predicated_tile_access_iterator.h>

#include <cstdint>
#include "native.cuh"

namespace volta_fp4 {

CUTLASS_DEVICE
uint32_t mul2(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("mul.rn.f16x2 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}

// E4M3 scale * 128, broadcast to half2.
CUTLASS_DEVICE
uint32_t fold_scale(uint32_t code) {
    return code * 0x00800080u;
}

// Eight logical FP4 elements per access.

template <int N> struct RawFragment {
    static_assert(N % 8 == 0);

    static constexpr int kElements = N;
    static constexpr int Groups    = N / 8;

    uint32_t words[Groups];
    uint32_t scales[Groups];

    CUTLASS_DEVICE
    void clear() {
#pragma unroll
        for (int i = 0; i < Groups; ++i) {
            words[i]  = 0;
            scales[i] = 0;
        }
    }
};

template <typename Shape_,
          typename Element_,
          typename Layout_,
          int AdvanceRank,
          typename ThreadMap_,
          int  Alignment,
          bool MaskRows,
          bool Warp8>
class NativeIterator {
  public:
    using Shape     = Shape_;
    using Element   = Element_;
    using Layout    = Layout_;
    using ThreadMap = ThreadMap_;

    using Pointer     = Element *;
    using TensorCoord = typename Layout::TensorCoord;
    using TensorRef   = cutlass::TensorRef<Element, Layout>;

    static_assert(Alignment == 8);
    static_assert(ThreadMap::kElementsPerAccess == 8);

    using AccessType = cutlass::AlignedArray<Element, 8, 4>;

    static_assert(sizeof(AccessType) == 4);

    using AccessIterator = cutlass::transform::threadblock::
        PredicatedTileAccessIterator<Shape, Element, Layout, AdvanceRank, ThreadMap, AccessType>;

    using Params = typename AccessIterator::Params;
    using Mask   = typename AccessIterator::Mask;

    using Fragment = RawFragment<ThreadMap::Iterations::kCount * ThreadMap::kElementsPerAccess>;



  private:
    const uint8_t * data_;
    const uint8_t * scale_;

    uint32_t data_step_;
    uint32_t scale_step_;
    uint32_t data_kstep_;
    uint32_t scale_kstep_;

    bool     enabled_;
    unsigned row_mask_;

    static constexpr int KTile = AdvanceRank == 1 ? Shape::kColumn : Shape::kRow;

    static_assert(KTile % 16 == 0);
    static_assert(ThreadMap::Delta::kContiguous % 16 == 0);

  public:
    CUTLASS_DEVICE
    NativeIterator(const Params &      params,
                   Pointer             ptr,
                   TensorCoord         extent,
                   int                 tid,
                   const TensorCoord & offset,
                   const int *         indices = nullptr) {
        auto t = ThreadMap::initial_offset(tid);

        const int K = AdvanceRank == 1 ? extent.column() : extent.row();

        const int rows = AdvanceRank == 1 ? extent.row() : extent.column();

        static constexpr int RowsTile = AdvanceRank == 1 ? Shape::kRow : Shape::kColumn;

        const uint64_t physical_rows = MaskRows ? rows : ((uint64_t(rows) + RowsTile - 1) / RowsTile) * RowsTile;

        const int row = (AdvanceRank == 1 ? offset.row() : offset.column()) + t.strided();

        const int k = (AdvanceRank == 1 ? offset.column() : offset.row()) + t.contiguous();

        auto base = reinterpret_cast<const uint8_t *>(ptr);

        if constexpr (Warp8) {
            data_ = base + uint64_t(row / 8) * (K / 2) * 8 + (k / 8) * 32 + (row % 8) * 4;

            scale_ = base + physical_rows * (K / 2) + uint64_t(row / 8) * (K / 16) * 8 + (k / 16) * 8 + row % 8;

            data_step_ = (K / 2) * ThreadMap::Delta::kStrided;

            scale_step_ = (K / 16) * ThreadMap::Delta::kStrided;

            data_kstep_  = 32;
            scale_kstep_ = 8;

        } else {
            data_ = base + (uint64_t(k / 8) * physical_rows + row) * 4;

            scale_ = base + uint64_t(physical_rows) * (K / 2) + uint64_t(k / 16) * physical_rows + row;

            data_step_ = 4 * ThreadMap::Delta::kStrided;

            scale_step_ = ThreadMap::Delta::kStrided;

            data_kstep_  = physical_rows * 4;
            scale_kstep_ = physical_rows;
        }

        if constexpr (MaskRows) {
            row_mask_ = 0;

#pragma unroll
            for (int i = 0; i < 4; ++i) {
                int r = row + i * ThreadMap::Delta::kStrided;

                row_mask_ |= unsigned(r < rows) << i;
            }
        }

        enabled_ = true;
    }

    CUTLASS_DEVICE
    NativeIterator & operator++() {
        data_ += (KTile / 8) * data_kstep_;
        scale_ += (KTile / 16) * scale_kstep_;
        return *this;
    }

    CUTLASS_DEVICE
    void clear_mask(bool enable = true) { enabled_ = enabled_ && !enable; }

    CUTLASS_DEVICE
    void enable_mask() { enabled_ = true; }

    CUTLASS_DEVICE
    void load(Fragment & frag) {
        static_assert(Fragment::Groups == 4);
        static_assert(ThreadMap::Iterations::kContiguous == 1);
        static_assert(ThreadMap::Iterations::kStrided == 4);

        if (!enabled_) {
            frag.clear();
            return;
        }

        if constexpr (!MaskRows) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                frag.words[i] = *reinterpret_cast<const uint32_t *>(data_ + i * data_step_);

                frag.scales[i] = *(scale_ + i * scale_step_);
            }

        } else {
            asm volatile(
                "{\n"
                ".reg .pred p<4>;\n"
                ".reg .b32 t<4>;\n"
                ".reg .b32 w<4>;\n"
                ".reg .b32 s<4>;\n"
                "mov.b32 w0, 0;\n"
                "mov.b32 s0, 0;\n"
                "mov.b32 w1, 0;\n"
                "mov.b32 s1, 0;\n"
                "mov.b32 w2, 0;\n"
                "mov.b32 s2, 0;\n"
                "mov.b32 w3, 0;\n"
                "mov.b32 s3, 0;\n"
                "and.b32 t0, %16, 1;\n"
                "and.b32 t1, %16, 2;\n"
                "and.b32 t2, %16, 4;\n"
                "and.b32 t3, %16, 8;\n"
                "setp.ne.b32 p0, t0, 0;\n"
                "setp.ne.b32 p1, t1, 0;\n"
                "setp.ne.b32 p2, t2, 0;\n"
                "setp.ne.b32 p3, t3, 0;\n"
                "@p0 ld.global.u32 w0, [%8];\n"
                "@p0 ld.global.u8 s0, [%12];\n"
                "@p1 ld.global.u32 w1, [%9];\n"
                "@p1 ld.global.u8 s1, [%13];\n"
                "@p2 ld.global.u32 w2, [%10];\n"
                "@p2 ld.global.u8 s2, [%14];\n"
                "@p3 ld.global.u32 w3, [%11];\n"
                "@p3 ld.global.u8 s3, [%15];\n"
                "mov.b32 %0, w0;\n"
                "mov.b32 %4, s0;\n"
                "mov.b32 %1, w1;\n"
                "mov.b32 %5, s1;\n"
                "mov.b32 %2, w2;\n"
                "mov.b32 %6, s2;\n"
                "mov.b32 %3, w3;\n"
                "mov.b32 %7, s3;\n"
                "}\n"

                : "=r"(frag.words[0]), "=r"(frag.words[1]), "=r"(frag.words[2]), "=r"(frag.words[3]),
                  "=r"(frag.scales[0]), "=r"(frag.scales[1]), "=r"(frag.scales[2]), "=r"(frag.scales[3])

                : "l"(data_), "l"(data_ + data_step_), "l"(data_ + 2 * data_step_), "l"(data_ + 3 * data_step_),

                  "l"(scale_), "l"(scale_ + scale_step_), "l"(scale_ + 2 * scale_step_), "l"(scale_ + 3 * scale_step_),

                  "r"(row_mask_)

                : "memory");
        }
    }
};

// Read MXFP4 blocks in place; no full weight conversion or staging buffer.
template<typename Shape, typename Element, typename Layout, int AdvanceRank, typename ThreadMap, int Alignment>
class MXIterator {
  public:
    using Native = NativeIterator<Shape, Element, Layout, AdvanceRank, ThreadMap, Alignment, true, false>;
    using Params = typename Native::Params;
    using TensorRef = typename Native::TensorRef;
    using TensorCoord = typename Native::TensorCoord;
    using Pointer = Element *;
    using Fragment = RawFragment<ThreadMap::Iterations::kCount*ThreadMap::kElementsPerAccess>;

  private:
    const uint8_t * data_;
    int row_, k_, rows_, width_;
    bool enabled_ = true;

  public:
    CUTLASS_DEVICE
    MXIterator(const Params &, Pointer ptr, TensorCoord extent, int tid, const TensorCoord & offset, const int * = nullptr) {
        const auto t = ThreadMap::initial_offset(tid);
        data_ = reinterpret_cast<const uint8_t *>(ptr);
        rows_ = AdvanceRank == 1 ? extent.row() : extent.column();
        width_ = AdvanceRank == 1 ? extent.column() : extent.row();
        row_ = (AdvanceRank == 1 ? offset.row() : offset.column()) + t.strided();
        k_ = (AdvanceRank == 1 ? offset.column() : offset.row()) + t.contiguous();
    }

    CUTLASS_DEVICE
    MXIterator & operator++() {
        k_ += AdvanceRank == 1 ? Shape::kColumn : Shape::kRow;
        return *this;
    }

    CUTLASS_DEVICE
    void clear_mask(bool enable = true) { if (enable) enabled_ = false; }

    CUTLASS_DEVICE
    void load(Fragment & frag) {
        frag.clear();
        if (!enabled_) return;
        #pragma unroll
        for (int i = 0; i < Fragment::Groups; ++i) {
            const int row = row_ + i*ThreadMap::Delta::kStrided;
            if (row < rows_ && k_ < width_) {
                const uint8_t * block = data_ + (size_t(row)*(width_/32) + k_/32)*17;
                frag.scales[i] = block[0];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int index = k_%32 + j;
                    const unsigned code = (block[1 + index%16] >> (4*(index/16))) & 15;
                    frag.words[i] |= code << (4*j);
                }
            }
        }
    }
};

template<int N>
struct MXFragment {
    CUTLASS_DEVICE
    cutlass::Array<cutlass::half_t, N> operator()(const RawFragment<N> & src) const {
        cutlass::Array<cutlass::half_t, N> dst;
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            dst[i] = cutlass::half_t(decode_mx((src.words[i/8] >> (4*(i%8))) & 15, src.scales[i/8]));
        }
        return dst;
    }
};

template <int N> struct FoldFragment {
    using Input  = RawFragment<N>;
    using Output = cutlass::Array<cutlass::half_t, N>;

    CUTLASS_DEVICE
    Output operator()(const Input & src) const {
        Output dst;

#pragma unroll
        for (int g = 0; g < N / 8; ++g) {
            uint32_t x = src.words[g];
            uint32_t s = fold_scale(src.scales[g]);

            constexpr uint32_t mask = 0x8e008e00u;

            uint32_t rev = __brev(x);

            uint32_t r[4] = { x & mask, __byte_perm(x, 0u, 0x2404) & mask, rev & mask,
                              __byte_perm(rev, 0u, 0x2404) & mask };

#pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t h = mul2(r[j], s);

                dst[g * 8 + j * 2] = cutlass::half_t::bitcast(uint16_t(h));

                dst[g * 8 + j * 2 + 1] = cutlass::half_t::bitcast(uint16_t(h >> 16));
            }
        }

        return dst;
    }
};

}  // namespace volta_fp4
