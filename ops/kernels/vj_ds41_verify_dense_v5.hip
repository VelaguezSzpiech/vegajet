// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_ds41_verify_sol_v2.hpp"
#define VJ_DENSE_HELPERS_ONLY
#include "vj_ds41_verify_dense_v3.hip"
#undef VJ_DENSE_HELPERS_ONLY

namespace vjsol {
using namespace vjdensev3;
// One fixed 24-row by M output tile, octets in K. W4A8 stages one 56-block
// (1792-column) slice per barrier: 6 tokens x 56 x 36 B = 12,096 B. The
// pre-barrier slice replaces v5's 32-block two-bank stage, cuts barriers
// 5->2 per slice (9->5 for K=5120) and lets each lane keep the next weight
// block in flight while the current block's six token dots run.
template <unsigned F>
constexpr unsigned span = F == vjdensev3::kQ8 ? 16 : F == vjdensev3::kW4A8 ? 56 : 32;
template <unsigned M, unsigned F> struct Tile {
    Stage<M, F> bank[span<F> / kBlocks<F>];
};
template <unsigned M> struct Tile<M, vjdensev3::kW4A8> {
    uint4 lo[M][span<vjdensev3::kW4A8>];
    uint4 hi[M][span<vjdensev3::kW4A8>];
    float sc[M][span<vjdensev3::kW4A8>];
};
static_assert(sizeof(Tile<6, vjdensev3::kW4A8>) <= 12288 && sizeof(Tile<4, vjdensev3::kW4A8>) <= 12288,
              "W4A8 slice fits the 12 KiB LDS gate");

template <unsigned M, unsigned F>
VJ_TB_DEV void stage(Tile<M, F>& tile, const DualArgs& a, unsigned tid, unsigned base) {
    constexpr bool four = F == vjdensev3::kW4A4;
    if constexpr (F == vjdensev3::kW4A8) {
        // 32 threads per token cover the slice in at most two rounds.
        const unsigned m = tid / 32u, lane = tid % 32u, blocks = a.cols / 32u;
        if (m >= M) return;
        const unsigned left = blocks - base;
        const unsigned count = left < span<F> ? left : span<F>;
        // Replicate token zero into dead token images: unrolled consumers
        // never read uninitialized LDS and only active images need exist.
        const unsigned src = m < a.M ? m : 0;
        const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
        const unsigned xbase = src * a.x_tok_bytes + (base + lane) * 32u;
        const unsigned sbase = src * a.xs_tok_bytes + (base + lane) * 4u;
        // Up to two blocks per thread: issue both blocks' loads before any
        // LDS write so their L2 latency overlaps.
        const bool has1 = lane + 32u < count;
        uint4 lo0{}, hi0{}, lo1{}, hi1{};
        uint32_t sc0 = 0, sc1 = 0;
        if (lane < count) {
            lo0 = tb_ld128_cached(x, xbase);
            hi0 = tb_ld128_cached(x, xbase + 16u);
            sc0 = tb_ld32_cached(xs, sbase);
        }
        if (has1) {
            lo1 = tb_ld128_cached(x, xbase + 1024u);
            hi1 = tb_ld128_cached(x, xbase + 1040u);
            sc1 = tb_ld32_cached(xs, sbase + 128u);
        }
        if (lane < count) {
            tile.lo[m][lane] = tb_perm_x16_for_w4(lo0);
            tile.hi[m][lane] = tb_perm_x16_for_w4(hi0);
            tile.sc[m][lane] = tb_u2f(sc0);
        }
        if (has1) {
            tile.lo[m][lane + 32u] = tb_perm_x16_for_w4(lo1);
            tile.hi[m][lane + 32u] = tb_perm_x16_for_w4(hi1);
            tile.sc[m][lane + 32u] = tb_u2f(sc1);
        }
    } else {
        const unsigned m = tid / span<F>, lane = tid % span<F>, b = base + lane;
        if (m >= M || (four && b >= a.cols / 32)) return;
        // Replicate token zero into dead columns: unrolled consumers never read
        // uninitialized LDS, and only the active token images need exist.
        unsigned src = m < a.M ? m : 0;
        const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
        const unsigned off = src * a.x_tok_bytes + b * (four ? 16 : 32);
        uint4 lo = tb_ld128_cached(x, off), hi{};
        if constexpr (!four) hi = tb_ld128_cached(x, off + 16);
        const unsigned scale = tb_ld32_cached(xs, src * a.xs_tok_bytes + b * (four ? 8 : 4));
        auto& s = tile.bank[lane / kBlocks<F>];
        const unsigned k = lane % kBlocks<F>;
        s.sc[m][k] = tb_u2f(scale);
        s.lo[m][k] = lo;
        if constexpr (!four) s.hi[m][k] = hi;
    }
}

#if !VJ_TB_CPU
// Fused activation quantisation for the opt-in VJ_DS41_VERIFY_DENSE_TILE_FUSE=1
// kernels: raw FP32 activation blocks are quantised directly into the staging tile
// with the standalone dense_v5_quant math/order (identical max swizzle, pack_codes,
// per-codec storage layout and scale expression), once per work-group slice. No
// cross-work-group communication or barrier is involved.
template <unsigned M, unsigned F>
VJ_TB_DEV void stage_fused_quant(Tile<M, F>& tile, const DualArgs& a, unsigned tid, unsigned base) {
    const unsigned blocks = a.cols / 32u;
    const unsigned left = blocks - base;
    const unsigned count = left < span<F> ? left : span<F>;
    const unsigned sub = tid & 7u, g = tid >> 3u;  // 24 eight-lane octets
    const auto x = tb_make_srd(a.x);
#pragma unroll 1
    for (unsigned m = 0; m < a.M; ++m) {
        const unsigned xbase = m * a.x_tok_bytes + base * 128u;
#pragma unroll 1
        for (unsigned b = g; b < count; b += 24u) {
            const uint4 v = tb_ld128_cached(x, xbase + b * 128u + sub * 16u);
            float mx = max_abs4(v);
            mx = fmaxf(mx, tb_swz32<0x101F>(mx));
            mx = fmaxf(mx, tb_swz32<0x081F>(mx));
            mx = fmaxf(mx, tb_swz32<0x041F>(mx));
            const unsigned q = pack_codes<F>(v, mx);
            const unsigned next = F == vjdensev3::kW4A8 ? __builtin_amdgcn_ds_swizzle(q, 0x041F) : 0u;
            if constexpr (F == vjdensev3::kW4A8)
                store_codes<M, F>(tile, m, b, sub, q, next, mx);
            else
                store_codes<M, F>(tile.bank[0], m, b, sub, q, next, mx);
        }
    }
    // Consumers unroll over the template M; zero any inactive token image.
#pragma unroll 1
    for (unsigned m = a.M; m < M; ++m) {
#pragma unroll 1
        for (unsigned b = g; b < count; b += 24u) {
            if constexpr (F == vjdensev3::kW4A8) {
                tile.lo[m][b] = make_uint4(0, 0, 0, 0);
                tile.hi[m][b] = make_uint4(0, 0, 0, 0);
                tile.sc[m][b] = 0.0f;
            } else {
                auto& s = tile.bank[0];
                s.lo[m][b] = make_uint4(0, 0, 0, 0);
                if constexpr (F != vjdensev3::kW4A4) s.hi[m][b] = make_uint4(0, 0, 0, 0);
                s.sc[m][b] = 0.0f;
            }
        }
    }
}

#endif
// One W4A8 weight block (16 B XOR-8 nibble codes) plus its FP16 scale.
struct W4A8Block {
    uint4 lo;
    uint32_t scale;
};
VJ_TB_DEV W4A8Block fetch_a8(TrunkSrd w, TrunkSrd ws, unsigned block) {
    W4A8Block b;
    b.lo = tb_ld128_stream(w, block * 16u);
    b.scale = tb_ld16_stream(ws, block * 2u);
    return b;
}

// Same integer dot and fmaf as vjdensev3::consume<M, kW4A8>. Two exact int32
// chains short the eight-DOT dependency path; integer sums are associative
// and cannot overflow here (|d| <= 32 * 8 * 127).
template <unsigned M>
VJ_TB_DEV void consume_a8(const W4A8Block& wb, const Tile<M, vjdensev3::kW4A8>& tile, unsigned b, float (&acc)[M]) {
    const float wscale = tb_f16(wb.scale);
    const uint4 even = make_uint4(unpack4<0>(wb.lo.x), unpack4<0>(wb.lo.y), unpack4<0>(wb.lo.z), unpack4<0>(wb.lo.w));
    const uint4 odd = make_uint4(unpack4<4>(wb.lo.x), unpack4<4>(wb.lo.y), unpack4<4>(wb.lo.z), unpack4<4>(wb.lo.w));
#if !VJ_TB_CPU
#pragma unroll
#endif
    for (unsigned m = 0; m < M; ++m) {
        const uint4 x = tile.lo[m][b];
        const uint4 y = tile.hi[m][b];
        int32_t d0 = tb_dot4(even.x, x.x, 0);
        int32_t d1 = tb_dot4(odd.x, x.y, 0);
        d0 = tb_dot4(even.y, x.z, d0);
        d1 = tb_dot4(odd.y, x.w, d1);
        d0 = tb_dot4(even.z, y.x, d0);
        d1 = tb_dot4(odd.z, y.y, d1);
        d0 = tb_dot4(even.w, y.z, d0);
        d1 = tb_dot4(odd.w, y.w, d1);
        acc[m] = fmaf(static_cast<float>(d0 + d1), wscale * tile.sc[m][b], acc[m]);
#if !VJ_TB_CPU
        __builtin_amdgcn_sched_barrier(0);
#endif
    }
}

template <unsigned M>
VJ_TB_DEV void product_a8(const Tile<M, vjdensev3::kW4A8>& tile, TrunkSrd w, TrunkSrd ws, unsigned block, unsigned lane,
                          float (&acc)[M], unsigned remaining, const W4A8Block& pre, bool preloaded) {
    // block is the row's first block in this slice (base + lane); the lane's
    // next block is +8. remaining = blocks - base, so the slice count is
    // min(span, remaining) and is a multiple of eight.
    const unsigned left = remaining < span<vjdensev3::kW4A8> ? remaining : span<vjdensev3::kW4A8>;
    const unsigned cnt = left >> 3;
    if (!cnt) return;
    W4A8Block cur = preloaded ? pre : fetch_a8(w, ws, block);
    unsigned b = lane;
#pragma nounroll
    for (unsigned j = 1; j < cnt; ++j) {
        const W4A8Block nxt = fetch_a8(w, ws, block + 8u * j);
        consume_a8<M>(cur, tile, b, acc);
        cur = nxt;
        b += 8u;
    }
    consume_a8<M>(cur, tile, b, acc);
}

template <unsigned M, unsigned F, bool LowReg = false>
VJ_TB_DEV void product(const Tile<M, F>& tile, TrunkSrd w, TrunkSrd ws, unsigned block, unsigned lane, float (&acc)[M],
                       unsigned remaining) {
    if constexpr (F == vjdensev3::kW4A8) {
        product_a8<M>(tile, w, ws, block, lane, acc, remaining, W4A8Block{}, false);
    } else if (LowReg && F == vjdensev3::kW4A4) {
        // Mixed-format pair kernels keep the four deep-burst W4A4 register set out
        // of the combined frame; the per-block FMA sequence is unchanged.
#pragma nounroll
        for (unsigned i = 0; i < 4u && i * 8u < remaining; ++i) {
            const TrunkBlock weight = tb_fetch<F>(w, ws, block * 16u, block * 2u, i * 8u);
            consume<M, F>(weight, tile.bank[0], lane + i * 8, acc);
        }
    } else {
        constexpr unsigned depth = span<F> / 8;
        TrunkBlock weight[depth]{};
#pragma unroll
        for (unsigned i = 0; i < depth; ++i) {
            if constexpr (F == vjdensev3::kW4A4) {
                if (i && remaining <= i * 8) continue;
            }
            weight[i] = tb_fetch<F>(w, ws, block * (F == vjdensev3::kQ8 ? 32 : 16), block * 2, i * 8);
        }
#if !VJ_TB_CPU
        __builtin_amdgcn_sched_barrier(0);
        weight_ready<F>(weight[0], weight[1]);
        if constexpr (depth == 4) weight_ready<F>(weight[2], weight[3]);
#endif
        // Rotate a fixed-register burst rather than dynamically indexing it.
        // One DOT body per width keeps the entire seven-entry module in 16 KiB.
#pragma nounroll
        for (unsigned i = 0; i < depth && i * 8 < remaining; ++i) {
            consume<M, F>(weight[0], tile.bank[0], lane + i * 8, acc);
#pragma unroll
            for (unsigned j = 1; j < depth; ++j) weight[j - 1] = weight[j];
        }
    }
}

#if !VJ_TB_CPU
// Shared tile body for the standalone v5 entries and the opt-in fused-quant /
// two-tile launches. AllowFQ compiles the raw-FP32 staging prologue; the old
// entries instantiate AllowFQ=false so their code and flags contract are unchanged.
template <unsigned M, unsigned F, bool AllowFQ, bool LowReg = false>
VJ_TB_DEV void run_tile(const DualArgs& a, unsigned bx, Tile<M, F>& tile) {
    const unsigned split = (a.rows_a + rows - 1) / rows;
    const bool second = bx >= split;
    const unsigned row0 = (second ? bx - split : bx) * rows;
    const unsigned n = second ? a.rows_b : a.rows_a, blocks = a.cols / 32;
    const bool fq = AllowFQ && ((a.flags & vjdensev3::kFuseQ) != 0u);
    if (a.format != F || (blocks & (F == vjdensev3::kQ8 ? 15u : 7u)) ||
        (AllowFQ ? (a.flags & ~vjdensev3::kFuseQ) : a.flags) || a.M > M)
        return;
    const auto w = tb_make_srd(second ? a.w_b : a.w_a), ws = tb_make_srd(second ? a.ws_b : a.ws_a);
    float acc[M]{};
#pragma nounroll
    for (unsigned base = 0; base < blocks; base += span<F>) {
        if (base) __syncthreads();
        unsigned t = threadIdx.x;
        asm volatile("" : "+v"(t));
        if constexpr (AllowFQ) {
            if (fq) stage_fused_quant<M, F>(tile, a, t, base);
            else stage(tile, a, t, base);
        } else {
            stage(tile, a, t, base);
        }
        if constexpr (F == vjdensev3::kW4A8) {
            // Issue the slice's first weight block before the staging barrier:
            // the barrier's vmcnt waits for it together with the activation
            // loads, so consume starts with block zero ready.
            const unsigned row = row0 + threadIdx.x / 8, lane = threadIdx.x % 8;
            W4A8Block pre{};
            const bool preloaded = row < n;
            if (preloaded) pre = fetch_a8(w, ws, row * blocks + base + lane);
            __syncthreads();
            if (row < n) product_a8<M>(tile, w, ws, row * blocks + base + lane, lane, acc, blocks - base, pre, true);
        } else {
            __syncthreads();
            const unsigned row = row0 + threadIdx.x / 8, lane = threadIdx.x % 8;
            if (row < n) product<M, F, LowReg>(tile, w, ws, row * blocks + base + lane, lane, acc, blocks - base);
        }
    }
    unsigned t = threadIdx.x;
    asm volatile("" : "+v"(t));
    const unsigned row = row0 + t / 8;
    if (row < n) {
#pragma unroll
        for (unsigned m = 0; m < M; ++m) {
            float y = acc[m];
            y += tb_swz32<0x101F>(y);
            y += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(y), 0x4e, 15, 15, false));
            y += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(y), 0xb1, 15, 15, false));
            if (!(t % 8) && m < a.M)
                tb_store_f32(second ? a.y_b : a.y_a, row + m * ((second ? a.y_b_tok_bytes : a.y_a_tok_bytes) / 4), y);
        }
    }
}

template <unsigned M, unsigned F> VJ_TB_DEV unsigned grid_wgs(const DualArgs& a) {
    return (a.rows_a + rows - 1u) / rows + (a.rows_b + rows - 1u) / rows;
}

// bx / nblocks are the dense tile index and tile count (blockIdx.x / gridDim.x for the
// standalone entries; the fused launch passes its dense-phase coordinates).
template <unsigned M, unsigned F> VJ_TB_DEV void run_at(const DualArgs& a, unsigned bx, unsigned nblocks) {
    __shared__ Tile<M, F> tile;
    if (nblocks != grid_wgs<M, F>(a) || !nblocks) return;
    run_tile<M, F, false>(a, bx, tile);
}
template <unsigned M, unsigned F> VJ_TB_DEV void run(const DualArgs& a) { run_at<M, F>(a, blockIdx.x, gridDim.x); }

// Opt-in fused-quant entry: a.flags == kFuseQ, a.x is raw FP32 and a.x_tok_bytes
// is its token byte stride. Grid equals the plain v5 grid.
template <unsigned M, unsigned F> VJ_TB_DEV void run_fq(const DualArgs& a) {
    __shared__ Tile<M, F> tile;
    if (gridDim.x != grid_wgs<M, F>(a) || !gridDim.x ||
        (a.flags != vjdensev3::kFuseQ) || a.M < 2u || a.M > M || a.format != F ||
        ((a.cols / 32u) & (F == vjdensev3::kQ8 ? 15u : 7u)))
        return;
    run_tile<M, F, true>(a, blockIdx.x, tile);
}

template <unsigned M, unsigned F0, unsigned F1> union PairTile {
    Tile<M, F0> a;
    Tile<M, F1> b;
};
static_assert(sizeof(PairTile<6, vjdensev3::kW4A8, vjdensev3::kW4A8>) <= 12288 &&
              sizeof(PairTile<4, vjdensev3::kW4A8, vjdensev3::kW4A8>) <= 12288,
              "two-tile dense fusion stays in the 12 KiB LDS gate");

// Two independent dense tiles (possibly different codecs / prequant flags) in one
// launch. blockIdx.x < grid(a) runs tile a (fixed format F0); the remainder runs
// tile b (fixed format F1). No cross-WG dependency or synchronisation exists.
template <unsigned M, unsigned F0, unsigned F1>
VJ_TB_DEV void run_pair(const Fuse2Args& f) {
    __shared__ PairTile<M, F0, F1> ft;
    const unsigned ga = grid_wgs<M, F0>(f.a);
    if (gridDim.x != ga + grid_wgs<M, F1>(f.b)) return;
    const bool side_b = blockIdx.x >= ga;
    const DualArgs& a = side_b ? f.b : f.a;
    const unsigned bx = side_b ? blockIdx.x - ga : blockIdx.x;
    if (!side_b) run_tile<M, F0, true, true>(a, bx, ft.a);
    else run_tile<M, F1, true, true>(a, bx, ft.b);
}
#ifndef VJ_DENSE_V5_BODY_ONLY
#define ENTRY(M, NAME, F)                                                                                              \
    extern "C" __global__ __launch_bounds__(threads, 6)                                                                \
        __attribute__((amdgpu_num_vgpr(40))) void vj_verify_dense_v5_m##M##_##NAME(DualArgs a) {                       \
        run<M, vjdensev3::F>(a);                                                                                       \
        __builtin_amdgcn_s_waitcnt(0);                                                                                 \
    }
ENTRY(4, w4a4, kW4A4)
ENTRY(4, q8, kQ8)
ENTRY(4, w4a8, kW4A8)
ENTRY(6, w4a4, kW4A4)
ENTRY(6, q8, kQ8)
ENTRY(6, w4a8, kW4A8)
#undef ENTRY
#define FQ_ENTRY(M, NAME, F)                                                                                           \
    extern "C" __global__ __launch_bounds__(threads, 6)                                                                \
        __attribute__((amdgpu_num_vgpr(40))) void vj_verify_dense_v5_m##M##_##NAME##_fq(DualArgs a) {                  \
        run_fq<M, vjdensev3::F>(a);                                                                                    \
        __builtin_amdgcn_s_waitcnt(0);                                                                                 \
    }
FQ_ENTRY(4, w4a4, kW4A4)
FQ_ENTRY(4, q8, kQ8)
FQ_ENTRY(4, w4a8, kW4A8)
FQ_ENTRY(6, w4a4, kW4A4)
FQ_ENTRY(6, q8, kQ8)
FQ_ENTRY(6, w4a8, kW4A8)
#undef FQ_ENTRY
#define PAIR_ENTRY(M, TAG, F0, F1)                                                                                     \
    extern "C" __global__ __launch_bounds__(threads, 6)                                                                \
        __attribute__((amdgpu_num_vgpr(40))) void vj_verify_dense_v5_m##M##_pair_##TAG(Fuse2Args f) {                  \
        run_pair<M, vjdensev3::F0, vjdensev3::F1>(f);                                                                  \
        __builtin_amdgcn_s_waitcnt(0);                                                                                 \
    }
#define PAIR_ENTRIES(M)                                                                                                \
    PAIR_ENTRY(M, w4a4_q8, kW4A4, kQ8)                                                                                \
    PAIR_ENTRY(M, w4a4_w4a8, kW4A4, kW4A8)                                                                            \
    PAIR_ENTRY(M, q8_w4a8, kQ8, kW4A8)
PAIR_ENTRIES(4)
PAIR_ENTRIES(6)
#undef PAIR_ENTRIES
#undef PAIR_ENTRY
#endif

// One 32-lane quant block: token m, column block bx, lane tid (< 32 active). The 32-lane
// swizzles never cross a half-wave, so six blocks can share a 192-thread work-group.
// Virtual=false is the standalone kernel, expression for expression.
template <bool Four, bool Virtual = false>
VJ_TB_DEV void quant(Quant a, unsigned vbx = 0u, unsigned vm = 0u, unsigned vtid = 0u) {
    using U = unsigned __attribute__((address_space(1)))*;
    const unsigned m = Virtual ? vm : blockIdx.y, tid = Virtual ? vtid : threadIdx.x, sub = tid % 8;
    if (tid >= 32) return;
    const unsigned b = (Virtual ? vbx : blockIdx.x) * (quant_cols / 32) + tid / 8;
    const auto x = tb_make_srd(a.src);
#pragma nounroll
    for (unsigned i = 0; i < 8; i += 4) {
        const uint4 v = tb_ld128_cached(x, m * a.stride + (b + i) * 128 + sub * 16);
        float mx = max_abs4(v);
        mx = fmaxf(mx, tb_swz32<0x101F>(mx));
        mx = fmaxf(mx, tb_swz32<0x081F>(mx));
        mx = fmaxf(mx, tb_swz32<0x041F>(mx));
        constexpr auto format = Four ? vjdensev3::kW4A4 : vjdensev3::kQ8;
        unsigned q = pack_codes<format>(v, mx);
        const unsigned block = m * (a.cols / 32) + b + i;
        if constexpr (Four) {
            unsigned next = __builtin_amdgcn_ds_swizzle(q, 0x041F);
            if (!(sub & 1)) reinterpret_cast<U>(a.q)[block * 4 + sub / 2] = q | (next << 16);
        } else
            reinterpret_cast<U>(a.q)[block * 8 + sub] = q;
        if (!sub) tb_store_f32(a.scale, block * (Four ? 2 : 1), Four ? mx * (1.f / 7.f) : mx / 127.f);
        __builtin_amdgcn_sched_barrier(0);
    }
}
template <bool Four> VJ_TB_DEV void quant_block(const Quant& a, unsigned bx, unsigned m, unsigned tid) {
    quant<Four, true>(a, bx, m, tid);
}
#ifndef VJ_DENSE_V5_BODY_ONLY
extern "C" __global__ __launch_bounds__(quant_threads, 6) void vj_verify_dense_v5_quant(Quant a) {
    // One Y workgroup per token. Reject an incomplete token grid.
    if (gridDim.x == a.cols / quant_cols && gridDim.y == a.M) {
        if (a.format == vjdensev3::kW4A4)
            quant<true>(a);
        else
            quant<false>(a);
    }
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
#endif
} // namespace vjsol
