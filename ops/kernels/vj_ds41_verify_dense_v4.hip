// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_ds41_verify_dense_v4.hpp"
#define VJ_DENSE_HELPERS_ONLY
#include "vj_ds41_verify_dense_v3.hip"
#undef VJ_DENSE_HELPERS_ONLY

namespace vjdensev4 {
using namespace vjdensev3;
struct Part {
    Args args;
    uint32_t row;
};
VJ_TB_DEV Part select_side(const DualArgs& a, uint32_t wg, uint32_t nt) {
    const auto split = groups(a.rows_a, nt);
    const bool b = wg >= split;
    return {{b ? a.w_b : a.w_a, b ? a.ws_b : a.ws_a, a.x, a.xs, b ? a.y_b : a.y_a, b ? a.rows_b : a.rows_a, a.cols,
             a.format, a.flags, a.M, a.x_tok_bytes, a.xs_tok_bytes, b ? a.y_b_tok_bytes : a.y_a_tok_bytes},
            (b ? wg - split : wg) * (nt / 8)};
}
// Each of the first M octets owns one token. Form the token displacement
// with shifts/adds: ABI strides can be wider than 24 bits.
VJ_TB_DEV uint32_t token_offset(uint32_t token, uint32_t stride) {
    return ((token & 1) ? stride : 0) + ((token & 2) ? stride << 1 : 0) + ((token & 4) ? stride << 2 : 0);
}
template <uint32_t MaxM, uint32_t Fmt>
VJ_TB_DEV void prequant(const Args& a, Stage<MaxM, Fmt>& s, TrunkSrd x, TrunkSrd xs, uint32_t tid, uint32_t base,
                        uint32_t count) {
    const uint32_t m = tid / 8, lane = tid % 8;
    if (m >= a.M) return;
    constexpr uint32_t span = kBlocks<Fmt> / 8;
    const auto xo = token_offset(m, a.x_tok_bytes), so = token_offset(m, a.xs_tok_bytes);
    uint4 v[4]{};
    uint32_t scales[span]{};
#if !VJ_TB_CPU
#pragma unroll
#endif
    for (uint32_t i = 0; i < span; ++i) {
        const uint32_t b = lane + 8 * i;
        if (b < count) {
            if constexpr (Fmt == kW4A4) {
                v[i] = tb_ld128_cached(x, xo + (base + b) * 16);
                scales[i] = tb_ld32_cached(xs, so + (base + b) * 8);
            } else {
                v[2 * i] = tb_ld128_cached(x, xo + (base + b) * 32);
                v[2 * i + 1] = tb_ld128_cached(x, xo + (base + b) * 32 + 16);
                scales[i] = tb_ld32_cached(xs, so + (base + b) * 4);
            }
        }
    }
#if !VJ_TB_CPU
    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
#endif
    for (uint32_t i = 0; i < span; ++i) {
        const uint32_t b = lane + 8 * i;
        s.sc[m][b] = tb_u2f(scales[i]);
        if constexpr (Fmt == kW4A4)
            s.lo[m][b] = v[i];
        else {
            s.lo[m][b] = Fmt == kQ8 ? v[2 * i] : tb_perm_x16_for_w4(v[2 * i]);
            s.hi[m][b] = Fmt == kQ8 ? v[2 * i + 1] : tb_perm_x16_for_w4(v[2 * i + 1]);
        }
    }
}
#if !VJ_TB_CPU
template <uint32_t MaxM, uint32_t Fmt>
VJ_TB_DEV void run(const Args& a, uint32_t row0, uint32_t nt, Stage<MaxM, Fmt>& s) {
    // Host validates the complete pointer/extent contract before promotion.
    if (a.format != Fmt || a.M < (MaxM == 4 ? 2 : 5) || a.M > MaxM || !a.cols || a.cols > kMaxCols || (a.cols & 31u) ||
        (a.flags & ~kFuseQ))
        return;
    const uint32_t nb = a.cols >> 5;
    const uint32_t row = row0 + threadIdx.x / 8, sub = threadIdx.x % 8;
    const uint32_t roff = row * (Fmt == kQ8 ? a.cols : a.cols / 2u);
    const auto w = tb_make_srd(a.w), ws = tb_make_srd(a.ws);
    const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    constexpr uint32_t blocks = kBlocks<Fmt>;
    float acc[MaxM] = {};
#pragma unroll 1
    for (uint32_t base = 0; base < nb; base += blocks) {
        const uint32_t count = nb - base < blocks ? nb - base : blocks;
        if (base) __syncthreads(); // do not overwrite the previous shared stage early
        uint32_t tid = threadIdx.x;
        // Keep staging-only lane addresses out of the weight burst's live set.
        asm volatile("" : "+v"(tid));
        if (a.flags & kFuseQ) {
            // A subwave owns the same block for each token. W4A4 uses
            // bursts of at most four tokens to bound register pressure.
#pragma unroll 1
            for (uint32_t b = tid / 8; b < count; b += nt / 8) {
                const uint32_t off = (base + b) * 128 + (tid % 8) * 16;
                // Raw MUBUF dwordx4 requires dword alignment, not an aligned
                // C++ uint4 pointer. The host checks both base and stride.
                constexpr uint32_t burst = Fmt == kW4A4 ? 4 : MaxM;
#pragma unroll
                for (uint32_t first = 0; first < MaxM; first += burst) {
                    uint4 v[burst]{};
#pragma unroll
                    for (uint32_t i = 0; i < burst; ++i)
                        if (first + i < a.M) v[i] = tb_ld128_cached(x, off + (first + i) * a.x_tok_bytes);
                    __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                    for (uint32_t i = 0; i < burst; ++i) {
                        if (first + i < a.M) quantize_stage<MaxM, Fmt>(s, v[i], first + i, b, tid % 8);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                }
            }
        } else {
            prequant<MaxM, Fmt>(a, s, x, xs, tid, base, count);
        }
        // Fixed-size unrolled token loop: zero the inactive images, also for
        // prequant inputs whose memory only contains the active images.
        for (uint32_t j = tid + a.M * blocks; j < MaxM * blocks; j += nt) {
            const uint32_t b = j % blocks, m = j / blocks;
            s.lo[m][b] = make_uint4(0, 0, 0, 0);
            s.sc[m][b] = 0.0f;
            if constexpr (Fmt != kW4A4) s.hi[m][b] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        if (row < a.rows) lane_tile<MaxM, Fmt>(w, ws, roff, roff >> (Fmt == kQ8 ? 4u : 3u), sub, base, count, s, acc);
    }
    // Do not keep output lane predicates live across the weight bursts.
    uint32_t out = threadIdx.x;
    asm volatile("" : "+v"(out));
    const uint32_t dst = row0 + out / 8;
    if (dst < a.rows) {
#pragma unroll
        for (uint32_t m = 0; m < MaxM; ++m) {
            float y = acc[m];
            y += tb_swz32<0x101F>(y);
            y += tb_swz32<0x081F>(y);
            y += tb_swz32<0x041F>(y);
            if (!(out % 8) && m < a.M) tb_store_f32(a.y, m * (a.y_tok_bytes / 4) + dst, y);
        }
    }
}

template <uint32_t MaxM, uint32_t Fmt> VJ_TB_DEV void single(const Args& a) {
    __shared__ Stage<MaxM, Fmt> s;
    const uint32_t nt = threads(a.rows);
    if (!a.rows || gridDim.x != grid(a.rows)) return;
    run<MaxM, Fmt>(a, blockIdx.x * (nt / 8), nt, s);
}
#define VJ_DENSE_V4_ENTRY(NAME, MAXM, FMT, WAVES)                                                                      \
    extern "C" __global__ __launch_bounds__(256, WAVES) void NAME(const Args a) {                                      \
        single<MAXM, FMT>(a);                                                                                          \
        __builtin_amdgcn_s_waitcnt(0);                                                                                 \
    }
VJ_DENSE_V4_ENTRY(vj_verify_dense_v4_m4_w4a4, 4, kW4A4, 6)
VJ_DENSE_V4_ENTRY(vj_verify_dense_v4_m4_q8, 4, kQ8, 6)
VJ_DENSE_V4_ENTRY(vj_verify_dense_v4_m4_w4a8, 4, kW4A8, 6)
// Six FP32 accumulators: target five waves/SIMD without spills.
VJ_DENSE_V4_ENTRY(vj_verify_dense_v4_m6_w4a4, 6, kW4A4, 5)
VJ_DENSE_V4_ENTRY(vj_verify_dense_v4_m6_q8, 6, kQ8, 5)
VJ_DENSE_V4_ENTRY(vj_verify_dense_v4_m6_w4a8, 6, kW4A8, 5)
#undef VJ_DENSE_V4_ENTRY

template <uint32_t MaxM> VJ_TB_DEV void run_dual_fmt(const DualArgs& a) {
    // The two uniform format branches use the same LDS layout.
    __shared__ Stage<MaxM, kQ8> s;
    const uint32_t nt = threads(a.rows_a + a.rows_b);
    if (!a.rows_a || !a.rows_b || gridDim.x != dual_grid(a.rows_a, a.rows_b)) return;
    const auto part = select_side(a, blockIdx.x, nt);
    if (a.format == kQ8)
        run<MaxM, kQ8>(part.args, part.row, nt, s);
    else if (a.format == kW4A8)
        run<MaxM, kW4A8>(part.args, part.row, nt, s);
}
#define VJ_DENSE_V4_DUAL_ENTRY(NAME, MAXM, WAVES)                                                                      \
    extern "C" __global__ __launch_bounds__(256, WAVES) void NAME(const DualArgs a) {                                  \
        run_dual_fmt<MAXM>(a);                                                                                         \
        __builtin_amdgcn_s_waitcnt(0);                                                                                 \
    }
VJ_DENSE_V4_DUAL_ENTRY(vj_verify_dense_v4_m4_dual, 4, 6)
VJ_DENSE_V4_DUAL_ENTRY(vj_verify_dense_v4_m6_dual, 6, 5)
#undef VJ_DENSE_V4_DUAL_ENTRY
#endif
} // namespace vjdensev4
