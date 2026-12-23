// SPDX-License-Identifier: AGPL-3.0-only
// Batched trunk GEMV: keep the scalar half-wave row and block/FMA order. Each
// lane streams one uint4 (W4) or two (Q8) plus FP16 scale per block, shared by
// all M accumulators. The W4A4 hot path keeps two blocks in flight. No cross-WG reduction.
#include "vj_ds41_verify_dense_v2.hpp"
#ifndef VJ_DS41_TRUNK_GEMV_B_CPU_EMU
#define VJ_DS41_ATTN_CHAIN_ONLY
#include "vj_ds41_trunk_gemv_b.hip"  // only the primitives, no scalar kernel exports
#undef VJ_DS41_ATTN_CHAIN_ONLY
#else
#include "vj_ds41_trunk_gemv_b.hip"
#endif

namespace vjdensev2 {
using namespace vjds41trunk_b;
static_assert(kW4A4 == unsigned(vjds41trunk_b::kW4A4) && kQ8 == unsigned(vjds41trunk_b::kQ8) &&
              kW4A8 == unsigned(vjds41trunk_b::kW4A8) && kFuseQ == kFlagFuseQ);

template <uint32_t Fmt>
inline constexpr uint32_t kStageBlocks = Fmt == kW4A4 ? kChunkBlocks : kLanesPerRow;

template <uint32_t MaxM, uint32_t Fmt>
struct Stage {
    static constexpr uint32_t kBlocks = kStageBlocks<Fmt>;
    uint4 lo[MaxM][kBlocks];
    uint4 hi[Fmt == kW4A4 ? 1u : MaxM][Fmt == kW4A4 ? 1u : kBlocks];
    float sc[MaxM][kBlocks];
    int32_t sum8[Fmt == kW4A8 ? MaxM : 1u][Fmt == kW4A8 ? kBlocks : 1u];
};
static_assert(sizeof(Stage<4, kW4A4>) <= 12288 && sizeof(Stage<4, kQ8>) <= 12288 &&
              sizeof(Stage<4, kW4A8>) <= 12288 && sizeof(Stage<6, kW4A4>) < 16100 &&
              sizeof(Stage<6, kQ8>) < 16100 && sizeof(Stage<6, kW4A8>) < 16100);

template <uint32_t MaxM, uint32_t Fmt>
VJ_TB_DEV void stage_quantized(Stage<MaxM, Fmt>& s, TrunkSrd x, TrunkSrd xs,
                              uint32_t xo, uint32_t so, uint32_t m, uint32_t b, uint32_t gb) {
    if constexpr (Fmt == kW4A4) {
        s.lo[m][b] = tb_ld128_cached(x, xo + gb * 16);
        s.sc[m][b] = tb_u2f(tb_ld32_cached(xs, so + gb * 8));
    } else {
        const uint4 lo = tb_ld128_cached(x, xo + gb * 32);
        const uint4 hi = tb_ld128_cached(x, xo + gb * 32 + 16);
        s.sc[m][b] = tb_u2f(tb_ld32_cached(xs, so + gb * 4));
        if constexpr (Fmt == kW4A8) {
            s.lo[m][b] = tb_perm_x16_for_w4(lo);
            s.hi[m][b] = tb_perm_x16_for_w4(hi);
            constexpr uint32_t one = 0x01010101u;
            int32_t sm = tb_dot4(one, lo.x, 0);
            sm = tb_dot4(one, lo.y, sm); sm = tb_dot4(one, lo.z, sm); sm = tb_dot4(one, lo.w, sm);
            sm = tb_dot4(one, hi.x, sm); sm = tb_dot4(one, hi.y, sm); sm = tb_dot4(one, hi.z, sm);
            s.sum8[m][b] = 8 * tb_dot4(one, hi.w, sm);
        } else {
            s.lo[m][b] = lo;
            s.hi[m][b] = hi;
        }
    }
}

template <uint32_t MaxM, uint32_t Fmt>
VJ_TB_DEV void consume(TrunkBlock w, const Stage<MaxM, Fmt>& s, uint32_t b, float (&acc)[MaxM]) {
#if !VJ_TB_CPU
#pragma unroll
#endif
    for (uint32_t m = 0; m < MaxM; ++m) {
        const uint4* hi = Fmt == kW4A4 ? nullptr : s.hi[m];
        const int32_t* sum = Fmt == kW4A8 ? s.sum8[m] : nullptr;
        acc[m] = tb_accumulate<Fmt>(w, s.lo[m], hi, s.sc[m], sum, b, acc[m]);
#if !VJ_TB_CPU
        // Don't hoist several tokens' LDS operands into VGPRs at once. This
        // is a compiler scheduling boundary, not a wave/WG synchronization.
        __builtin_amdgcn_sched_barrier(0);
#endif
    }
}

template <uint32_t MaxM, uint32_t Fmt>
VJ_TB_DEV void lane_chunk(TrunkSrd w, TrunkSrd ws, uint32_t roff, uint32_t soff,
                          uint32_t b, uint32_t base, uint32_t count,
                          const Stage<MaxM, Fmt>& s, float (&acc)[MaxM]) {
    if constexpr (Fmt == kW4A4) {
        if (b >= count) return;
        const TrunkBlock first = tb_fetch<Fmt>(w, ws, roff, soff, base + b);
        if (b + kLanesPerRow < count) {
            const TrunkBlock second = tb_fetch<Fmt>(w, ws, roff, soff, base + b + kLanesPerRow);
#if !VJ_TB_CPU
            __builtin_amdgcn_sched_barrier(0); // issue both weight blocks before LDS reads and dots
#endif
            consume(first, s, b, acc);
            consume(second, s, b + kLanesPerRow, acc);
        } else {
            consume(first, s, b, acc);
        }
    } else if (b < count) {
        // Q8 has 8 weight dwords; W4A8 expands nibbles into two DP4A
        // operands per word. Keep one block per lane live for these codecs.
        consume(tb_fetch<Fmt>(w, ws, roff, soff, base + b), s, b, acc);
    }
}

#if !VJ_TB_CPU
template <uint32_t MaxM, uint32_t Fmt>
VJ_TB_DEV void stage_fused(Stage<MaxM, Fmt>& s, TrunkSrd x, uint32_t tid, uint32_t stride,
                          uint32_t M, uint32_t base, uint32_t count) {
    constexpr uint32_t blocks = kStageBlocks<Fmt>;
    const uint32_t sub = tid & 31u;
#pragma unroll 1
    for (uint32_t j = tid >> 5; j < M * blocks; j += kRowsPerWg) {
        const uint32_t b = j % blocks, m = j / blocks;
        if (b >= count) continue;
        const float v = tb_u2f(tb_ld32_cached(x, m * stride + ((base + b) * 32 + sub) * 4));
        const float mx = tb_max32(tb_absf(v));
        constexpr int qmax = Fmt == kW4A4 ? 7 : 127;
        const float d = Fmt == kW4A4 ? mx * (1.0f / 7.0f) : mx / 127.0f;
        const float id = mx > 0.0f ? float(qmax) / mx : 0.0f;
        int32_t c = tb_rne(v * id);
        if constexpr (Fmt == kW4A4) {
            c = c > 7 ? 7 : (c < -8 ? -8 : c);
            const uint32_t nib = uint32_t(c) & 15;
            const uint32_t odd = __shfl_down(nib, 1, 32);
            if (!(sub & 1u)) reinterpret_cast<uint8_t*>(&s.lo[m][b])[sub >> 1] = uint8_t(nib | (odd << 4));
        } else {
            c = c > 127 ? 127 : (c < -127 ? -127 : c);
            const uint32_t jj = sub & 15u;
            const uint32_t p = Fmt == kQ8 ? jj : (jj & 8u) + 4u * (jj & 1u) + ((jj >> 1) & 3u);
            if (sub < 16) reinterpret_cast<uint8_t*>(&s.lo[m][b])[p] = uint8_t(c);
            else reinterpret_cast<uint8_t*>(&s.hi[m][b])[p] = uint8_t(c);
            if constexpr (Fmt == kW4A8) {
                const int32_t sm = tb_sum32_i32(c);
                if (!sub) s.sum8[m][b] = 8 * sm;
            }
        }
        if (!sub) s.sc[m][b] = d;
    }
}

template <uint32_t MaxM, uint32_t Fmt>
VJ_TB_DEV void run(const Args& a) {
    __shared__ Stage<MaxM, Fmt> s;
    // Host validates the complete pointer/extent contract before promotion.
    if (a.format != Fmt || a.M < (MaxM == 4 ? 2 : 5) || a.M > MaxM ||
        !a.cols || a.cols > kMaxCols || (a.cols & 31u) || (a.flags & ~kFuseQ)) return;
    const uint32_t tid = threadIdx.x, sub = tid & 31u;
    const uint32_t row = blockIdx.x * kRowsPerWg + (tid >> 5);
    const uint32_t nb = a.cols >> 5;
    const uint32_t roff = row * (Fmt == kQ8 ? a.cols : a.cols / 2u), soff = row * nb * 2u;
    const auto w = tb_make_srd(a.w), ws = tb_make_srd(a.ws);
    const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    constexpr uint32_t blocks = kStageBlocks<Fmt>;
    float acc[MaxM] = {};
#pragma unroll 1
    for (uint32_t base = 0; base < nb; base += blocks) {
        const uint32_t count = nb - base < blocks ? nb - base : blocks;
        if (base) __syncthreads();  // do not overwrite the previous shared stage early
        if (a.flags & kFuseQ) {
            stage_fused(s, x, tid, a.x_tok_bytes, a.M, base, count);
        } else {
#pragma unroll 1
            for (uint32_t j = tid; j < a.M * blocks; j += kThreads) {
                const uint32_t b = j % blocks, m = j / blocks;
                if (b < count) stage_quantized(s, x, xs, m * a.x_tok_bytes, m * a.xs_tok_bytes, m, b, base + b);
            }
        }
        // The unrolled consume path always reads MaxM slots; initialize the inactive ones too.
        for (uint32_t j = tid + a.M * blocks; j < MaxM * blocks; j += kThreads) {
            const uint32_t b = j % blocks, m = j / blocks;
            s.lo[m][b] = make_uint4(0, 0, 0, 0);
            s.sc[m][b] = 0.0f;
            if constexpr (Fmt != kW4A4) s.hi[m][b] = make_uint4(0, 0, 0, 0);
            if constexpr (Fmt == kW4A8) s.sum8[m][b] = 0;
        }
        __syncthreads();
        if (row < a.rows) lane_chunk(w, ws, roff, soff, sub, base, count, s, acc);
    }
    if (row < a.rows) {
#pragma unroll
        for (uint32_t m = 0; m < MaxM; ++m) {
            const float y = tb_half_sum(acc[m]);
            if (!sub && m < a.M) tb_store_f32(a.y, m * (a.y_tok_bytes / 4) + row, y);
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}

#define VJ_DENSE_V2_ENTRY(NAME, MAXM, FMT, WAVES) \
    extern "C" __global__ __launch_bounds__(kThreads, WAVES) void NAME(const Args a) { run<MAXM, FMT>(a); }
VJ_DENSE_V2_ENTRY(vj_verify_dense_v2_m4_w4a4, 4, kW4A4, 6)
VJ_DENSE_V2_ENTRY(vj_verify_dense_v2_m4_q8,   4, kQ8,   6)
VJ_DENSE_V2_ENTRY(vj_verify_dense_v2_m4_w4a8, 4, kW4A8, 6)
VJ_DENSE_V2_ENTRY(vj_verify_dense_v2_m6_w4a4, 6, kW4A4, 5)
VJ_DENSE_V2_ENTRY(vj_verify_dense_v2_m6_q8,   6, kQ8,   5)
VJ_DENSE_V2_ENTRY(vj_verify_dense_v2_m6_w4a8, 6, kW4A8, 5)
#undef VJ_DENSE_V2_ENTRY
#else
// Replay the same tile geometry, weight load order, M-wide FMA and
// half-wave sum order. CPU staging is sequential, not a simulator of LDS timing.
template <uint32_t MaxM, uint32_t Fmt>
void replay(const Args& a) {
    const uint32_t nb = a.cols / 32u;
    const auto w = tb_make_srd(a.w), ws = tb_make_srd(a.ws);
    const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    constexpr uint32_t blocks = kStageBlocks<Fmt>;
    Stage<MaxM, Fmt> stages[kMaxBlocks / blocks]{};
    for (uint32_t base = 0; base < nb; base += blocks) {
        auto& s = stages[base / blocks];
        const uint32_t count = nb - base < blocks ? nb - base : blocks;
        for (uint32_t m = 0; m < a.M; ++m) {
            if (a.flags & kFuseQ) {
                uint4 hi[blocks];
                int32_t sum[blocks];
                TrunkGemvBArgs input{};
                input.x = a.x + m * a.x_tok_bytes + base * 128u;
                tb_stage_fused_cpu(input, s.lo[m], Fmt == kW4A4 ? hi : s.hi[m], s.sc[m],
                                   Fmt == kW4A8 ? s.sum8[m] : sum, count * 32u, Fmt);
            } else {
                for (uint32_t b = 0; b < count; ++b)
                    stage_quantized(s, x, xs, m * a.x_tok_bytes, m * a.xs_tok_bytes, m, b, base + b);
            }
        }
    }
    for (uint32_t wg = 0; wg < grid(a.rows); ++wg) {
        for (uint32_t r = 0; r < kRowsPerWg; ++r) {
            const uint32_t row = wg * kRowsPerWg + r;
            if (row >= a.rows) break;
            float acc[kLanesPerRow][MaxM] = {};
            const uint32_t roff = row * (Fmt == kQ8 ? a.cols : a.cols / 2u), soff = row * nb * 2u;
            for (uint32_t b = 0; b < kLanesPerRow; ++b) {
                for (uint32_t base = 0; base < nb; base += blocks)
                    lane_chunk(w, ws, roff, soff, b, base, nb - base < blocks ? nb - base : blocks,
                               stages[base / blocks], acc[b]);
            }
            for (uint32_t m = 0; m < a.M; ++m) {
                // Only the lane-zero tree is needed; identical operand order to XOR 16/8/4/2/1.
                for (uint32_t d = 16; d; d >>= 1)
                    for (uint32_t b = 0; b < d; ++b) acc[b][m] += acc[b + d][m];
                tb_store_f32(a.y, m * (a.y_tok_bytes / 4) + row, acc[0][m]);
            }
        }
    }
}
#endif
}  // namespace vjdensev2
