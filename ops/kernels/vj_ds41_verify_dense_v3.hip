// SPDX-License-Identifier: AGPL-3.0-only
// One Wave64 / eight rows. Eight lanes per row let even a 32-block K
// dimension put four W4A4 blocks per lane in flight, then reduce in three
// shuffles. The packed W4A4 path uses native DOT8 (no nibble expansion).
#include "vj_ds41_verify_dense_v3.hpp"
#ifndef VJ_DS41_TRUNK_GEMV_B_CPU_EMU
#define VJ_DS41_ATTN_CHAIN_ONLY
#include "vj_ds41_trunk_gemv_b.hip"
#undef VJ_DS41_ATTN_CHAIN_ONLY
#else
#include "vj_ds41_trunk_gemv_b.hip"
#endif

namespace vjdensev3 {
using namespace vjds41trunk_b;
static_assert(kW4A4 == unsigned(vjds41trunk_b::kW4A4) && kQ8 == unsigned(vjds41trunk_b::kQ8) &&
              kW4A8 == unsigned(vjds41trunk_b::kW4A8) && kFuseQ == kFlagFuseQ);

template <uint32_t Fmt>
inline constexpr uint32_t kBlocks = Fmt == kW4A4 ? 32u : 16u;

template <uint32_t MaxM, uint32_t Blocks>
struct StageStorage {
    uint4 lo[MaxM][Blocks];
    uint4 hi[Blocks == kBlocks<kW4A4> ? 1u : MaxM][Blocks == kBlocks<kW4A4> ? 1u : Blocks];
    float sc[MaxM][Blocks];
};
template <uint32_t MaxM, uint32_t Fmt>
using Stage = StageStorage<MaxM, kBlocks<Fmt>>;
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
        } else {
            s.lo[m][b] = lo;
            s.hi[m][b] = hi;
        }
    }
}

template <int Shift>
VJ_TB_DEV uint32_t unpack4(uint32_t w) {
    const uint32_t n = (w >> Shift) & 0x0f0f0f0fu;
    // Bias each byte across bit 7 exactly when its nibble is negative,
    // then XOR off the bias. 0x78 + 0xf <= 0xff, so no inter-byte carry.
    return (n + 0x78787878u) ^ 0x78787878u;
}

template <uint32_t MaxM, uint32_t Fmt, class Tile>
VJ_TB_DEV void consume(TrunkBlock w, const Tile& s, uint32_t b, float (&acc)[MaxM], uint32_t cap = MaxM) {
    const float scale = tb_f16(w.scale);
    uint4 even = w.lo, odd = w.hi;
    if constexpr (Fmt == kW4A8) {
        even = make_uint4(unpack4<0>(w.lo.x), unpack4<0>(w.lo.y), unpack4<0>(w.lo.z), unpack4<0>(w.lo.w));
        odd = make_uint4(unpack4<4>(w.lo.x), unpack4<4>(w.lo.y), unpack4<4>(w.lo.z), unpack4<4>(w.lo.w));
    }
#if !VJ_TB_CPU
#pragma unroll
#endif
    for (uint32_t m = 0; m < MaxM; ++m) {
        if (m == cap) break;
        const uint4 x = s.lo[m][b];
        int32_t d;
        if constexpr (Fmt == kW4A4) {
            d = tb_dot8(even.x, x.x, 0);
            d = tb_dot8(even.y, x.y, d);
            d = tb_dot8(even.z, x.z, d);
            d = tb_dot8(even.w, x.w, d);
        } else {
            const uint4 y = s.hi[m][b];
            if constexpr (Fmt == kW4A8) {
                d = tb_dot4(even.x, x.x, 0);
                d = tb_dot4(odd.x, x.y, d);
                d = tb_dot4(even.y, x.z, d);
                d = tb_dot4(odd.y, x.w, d);
                d = tb_dot4(even.z, y.x, d);
                d = tb_dot4(odd.z, y.y, d);
                d = tb_dot4(even.w, y.z, d);
                d = tb_dot4(odd.w, y.w, d);
            } else {
                d = tb_dot4(even.x, x.x, 0);
                d = tb_dot4(even.y, x.y, d);
                d = tb_dot4(even.z, x.z, d);
                d = tb_dot4(even.w, x.w, d);
                d = tb_dot4(odd.x, y.x, d);
                d = tb_dot4(odd.y, y.y, d);
                d = tb_dot4(odd.z, y.z, d);
                d = tb_dot4(odd.w, y.w, d);
            }
        }
        acc[m] = fmaf(float(d), scale * s.sc[m][b], acc[m]);
#if !VJ_TB_CPU
        // Let packed DOT8 overlap the next token's LDS reads, but bound
        // the wider DOT4 codecs to one token's activation VGPRs at a time.
        if (Fmt != kW4A4 || (m & 1u)) __builtin_amdgcn_sched_barrier(0);
#endif
    }
}

#if !VJ_TB_CPU
using Reg4 = uint32_t __attribute__((ext_vector_type(4)));
// Give LLVM a common first-use point, so it emits the whole weight burst
// before it inserts a dependency wait. No instruction in the asm template.
template <uint32_t Fmt>
VJ_TB_DEV void weight_ready(TrunkBlock& first, TrunkBlock& second) {
    const Reg4 a = __builtin_bit_cast(Reg4, first.lo), b = __builtin_bit_cast(Reg4, second.lo);
    if constexpr (Fmt == kQ8) {
        asm volatile("" : "+v"(first.scale), "+v"(second.scale)
            : "v"(a), "v"(b), "v"(__builtin_bit_cast(Reg4, first.hi)), "v"(__builtin_bit_cast(Reg4, second.hi)));
    } else {
        asm volatile("" : "+v"(first.scale), "+v"(second.scale) : "v"(a), "v"(b));
    }
}
#endif

template <uint32_t MaxM, uint32_t Fmt>
VJ_TB_DEV void lane_tile(TrunkSrd w, TrunkSrd ws, uint32_t roff, uint32_t soff,
                        uint32_t sub, uint32_t base, uint32_t count,
                        const Stage<MaxM, Fmt>& s, float (&acc)[MaxM]) {
    constexpr uint32_t depth = kBlocks<Fmt> / kLanesPerRow;
    // Put the common block offset in the vector address once; subsequent
    // block displacements are MUBUF immediates, not separate live VGPRs.
    roff += (base + sub) * (Fmt == kQ8 ? 32u : 16u);
    soff += (base + sub) * 2u;
    if constexpr (depth == 2) {
        // Share the two DOT4 consumers between full and ragged tiles, but
        // only the full tile can issue a uniform two-block burst.
        TrunkBlock first{}, second{};
        if (count == kBlocks<Fmt>) {
            first = tb_fetch<Fmt>(w, ws, roff, soff, 0);
            second = tb_fetch<Fmt>(w, ws, roff, soff, kLanesPerRow);
        } else {
            if (sub < count) first = tb_fetch<Fmt>(w, ws, roff, soff, 0);
            if (sub + kLanesPerRow < count) second = tb_fetch<Fmt>(w, ws, roff, soff, kLanesPerRow);
        }
#if !VJ_TB_CPU
        weight_ready<Fmt>(first, second);
#endif
        if (sub < count) consume<MaxM, Fmt>(first, s, sub, acc);
        if (sub + kLanesPerRow < count) consume<MaxM, Fmt>(second, s, sub + kLanesPerRow, acc);
    } else if (count == kBlocks<Fmt>) {
        TrunkBlock weight[depth];
#if !VJ_TB_CPU
#pragma unroll
#endif
        for (uint32_t i = 0; i < depth; ++i) {
#if !VJ_TB_CPU
            // Issue both pairs in order, then let LLVM wait on the first
            // pair independently of the second pair's outstanding loads.
            if (i == 2) __builtin_amdgcn_sched_barrier(0);
#endif
            weight[i] = tb_fetch<Fmt>(w, ws, roff, soff, i * kLanesPerRow);
        }
#if !VJ_TB_CPU
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
#endif
        for (uint32_t i = 0; i < depth; i += 2) {
#if !VJ_TB_CPU
            weight_ready<Fmt>(weight[i], weight[i + 1]);
#endif
            consume<MaxM, Fmt>(weight[i], s, sub + i * kLanesPerRow, acc);
            consume<MaxM, Fmt>(weight[i + 1], s, sub + (i + 1) * kLanesPerRow, acc);
        }
    } else {
        // Only the final ragged K tile uses this path. Never read a partial
        // row's next row (or beyond the weight image) for lookahead.
#if !VJ_TB_CPU
#pragma unroll 1
#endif
        for (uint32_t b = sub; b < count; b += kLanesPerRow)
            consume<MaxM, Fmt>(tb_fetch<Fmt>(w, ws, roff, soff, b - sub), s, b, acc);
    }
}

template <uint32_t Fmt>
VJ_TB_DEV uint32_t quant_code(float v, float inv) {
    constexpr int qmax = Fmt == kW4A4 ? 7 : 127, qmin = Fmt == kW4A4 ? -8 : -127;
    const int c = tb_rne(v * inv);
    return uint32_t(c > qmax ? qmax : (c < qmin ? qmin : c)) & (Fmt == kW4A4 ? 15u : 255u);
}

VJ_TB_DEV uint4 load_fp32x4(TrunkSrd x, uint32_t off, bool aligned) {
    if (aligned) return tb_ld128_cached(x, off);
    return make_uint4(tb_ld32_cached(x, off), tb_ld32_cached(x, off + 4),
                      tb_ld32_cached(x, off + 8), tb_ld32_cached(x, off + 12));
}

VJ_TB_DEV float max_abs4(uint4 v) {
    return fmaxf(fmaxf(tb_absf(tb_u2f(v.x)), tb_absf(tb_u2f(v.y))),
                 fmaxf(tb_absf(tb_u2f(v.z)), tb_absf(tb_u2f(v.w))));
}

template <uint32_t Fmt>
VJ_TB_DEV uint32_t pack_codes(uint4 v, float mx) {
    constexpr int qmax = Fmt == kW4A4 ? 7 : 127;
    constexpr uint32_t bits = Fmt == kW4A4 ? 4u : 8u;
    const float inv = mx > 0.0f ? float(qmax) / mx : 0.0f;
    return quant_code<Fmt>(tb_u2f(v.x), inv) | (quant_code<Fmt>(tb_u2f(v.y), inv) << bits) |
           (quant_code<Fmt>(tb_u2f(v.z), inv) << (2 * bits)) | (quant_code<Fmt>(tb_u2f(v.w), inv) << (3 * bits));
}

template <uint32_t MaxM, uint32_t Fmt, class Tile>
VJ_TB_DEV void store_codes(Tile& s, uint32_t m, uint32_t b, uint32_t sub,
                            uint32_t q, uint32_t next, float mx) {
    if constexpr (Fmt == kW4A4) {
        const uint16_t packed = uint16_t(q);
        __builtin_memcpy(reinterpret_cast<uint8_t*>(&s.lo[m][b]) + sub * 2u, &packed, sizeof packed);
    } else if constexpr (Fmt == kQ8) {
        auto* dst = sub < 4u ? &s.lo[m][b] : &s.hi[m][b];
        __builtin_memcpy(reinterpret_cast<uint8_t*>(dst) + (sub & 3u) * 4u, &q, sizeof q);
    } else if (!(sub & 1u)) {
        // Pair adjacent lanes, then apply the same even/odd permutation
        // as prequant staging (one pair holds eight consecutive codes).
        const uint32_t perm[2] = {tb_perm_b32(next, q, 0x06040200u), tb_perm_b32(next, q, 0x07050301u)};
        auto* dst = sub < 4u ? &s.lo[m][b] : &s.hi[m][b];
        __builtin_memcpy(reinterpret_cast<uint8_t*>(dst) + (sub & 2u) * 4u, perm, sizeof perm);
    }
    if (!sub) s.sc[m][b] = Fmt == kW4A4 ? mx * (1.0f / 7.0f) : mx / 127.0f;
}

#if !VJ_TB_CPU
template <uint32_t MaxM, uint32_t Fmt, class Tile>
VJ_TB_DEV void quantize_stage(Tile& s, uint4 v, uint32_t m, uint32_t b, uint32_t sub) {
    float mx = max_abs4(v);
    mx = fmaxf(mx, tb_swz32<0x101F>(mx));
    mx = fmaxf(mx, tb_swz32<0x081F>(mx));
    mx = fmaxf(mx, tb_swz32<0x041F>(mx));
    const uint32_t q = pack_codes<Fmt>(v, mx);
    const uint32_t next = Fmt == kW4A8 ? __builtin_amdgcn_ds_swizzle(q, 0x041F) : 0u;
    store_codes<MaxM, Fmt>(s, m, b, sub, q, next, mx);
}

#ifndef VJ_DENSE_HELPERS_ONLY
template <uint32_t MaxM, uint32_t Fmt>
VJ_TB_DEV void stage_fused(Stage<MaxM, Fmt>& s, TrunkSrd x, uint32_t tid, uint32_t stride,
                          uint32_t M, uint32_t base, uint32_t count, bool aligned) {
    constexpr uint32_t blocks = kBlocks<Fmt>, wave_blocks = kThreads / 8u;
    constexpr uint32_t burst = Fmt == kQ8 ? 1u : blocks / wave_blocks;
    // Eight lanes per 32-element activation block, four adjacent floats
    // per lane. Fetch the W4 vectors for a token before quantizing them.
    const uint32_t sub = tid & 7u;
#pragma unroll 1
    for (uint32_t j = tid >> 3; j < M * blocks; j += burst * wave_blocks) {
        const uint32_t b = j % blocks, m = j / blocks;
        if (b >= count) continue;
        // Each wave stages eight blocks, so every active lane has the same token.
        const uint32_t off = __builtin_amdgcn_readfirstlane(m) * stride + (base + b) * 128u + sub * 16u;
        uint4 v[burst];
#pragma unroll
        for (uint32_t i = 0; i < burst; ++i)
            if (!i || b + i * wave_blocks < count) v[i] = load_fp32x4(x, off + i * wave_blocks * 128u, aligned);
#pragma unroll
        for (uint32_t i = 0; i < burst; ++i)
            if (!i || b + i * wave_blocks < count) quantize_stage<MaxM, Fmt>(s, v[i], m, b + i * wave_blocks, sub);
    }
}

template <uint32_t MaxM, uint32_t Fmt>
VJ_TB_DEV void run(const Args& a) {
    __shared__ Stage<MaxM, Fmt> s;
    // Host validates the complete pointer/extent contract before promotion.
    if (a.format != Fmt || a.M < (MaxM == 4 ? 2 : 5) || a.M > MaxM ||
        !a.cols || a.cols > kMaxCols || (a.cols & 31u) || (a.flags & ~kFuseQ)) return;
    const uint32_t nb = a.cols >> 5;
    const uint32_t row0 = blockIdx.x * kRowsPerWg;
    const auto w = tb_make_srd(a.w), ws = tb_make_srd(a.ws);
    const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    constexpr uint32_t blocks = kBlocks<Fmt>;
    float acc[MaxM] = {};
#pragma unroll 1
    for (uint32_t base = 0; base < nb; base += blocks) {
        const uint32_t count = nb - base < blocks ? nb - base : blocks;
        if (base) __syncthreads();  // do not overwrite the previous shared stage early
        uint32_t tid = threadIdx.x;
        // Keep staging-only lane addresses out of the weight burst's live set.
        asm volatile("" : "+v"(tid));
        if (a.flags & kFuseQ) {
            stage_fused<MaxM, Fmt>(s, x, tid, a.x_tok_bytes, a.M, base, count, ((a.x | a.x_tok_bytes) & 15u) == 0);
        } else {
#pragma unroll 1
            for (uint32_t j = tid; j < a.M * blocks; j += kThreads) {
                const uint32_t b = j % blocks, m = j / blocks;
                if (b < count) stage_quantized<MaxM, Fmt>(s, x, xs, m * a.x_tok_bytes, m * a.xs_tok_bytes, m, b, base + b);
            }
        }
        // Fixed-size unrolled token loop: zero the inactive images, also for
        // prequant inputs whose memory only contains the active images.
        for (uint32_t j = tid + a.M * blocks; j < MaxM * blocks; j += kThreads) {
            const uint32_t b = j % blocks, m = j / blocks;
            s.lo[m][b] = make_uint4(0, 0, 0, 0);
            s.sc[m][b] = 0.0f;
            if constexpr (Fmt != kW4A4) s.hi[m][b] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        uint32_t lane = threadIdx.x;
        asm volatile("" : "+v"(lane));
        const uint32_t row = row0 + lane / kLanesPerRow;
        if (row < a.rows) {
            const uint32_t roff = row * (Fmt == kQ8 ? a.cols : a.cols / 2u);
            lane_tile<MaxM, Fmt>(w, ws, roff, roff >> (Fmt == kQ8 ? 4u : 3u), lane % kLanesPerRow, base, count, s, acc);
        }
    }
    const uint32_t row = row0 + threadIdx.x / kLanesPerRow, sub = threadIdx.x % kLanesPerRow;
    if (row < a.rows) {
#pragma unroll
        for (uint32_t m = 0; m < MaxM; ++m) {
            float y = acc[m];
            y += tb_swz32<0x101F>(y);
            y += tb_swz32<0x081F>(y);
            y += tb_swz32<0x041F>(y);
            if (!sub && m < a.M) tb_store_f32(a.y, m * (a.y_tok_bytes / 4) + row, y);
        }
    }
}

template <uint32_t MaxM, uint32_t Fmt>
VJ_TB_DEV void run_dual(const DualArgs& a, Stage<MaxM, Fmt>& s) {
    if (a.format != Fmt || a.M < (MaxM == 4 ? 2 : 5) || a.M > MaxM || !a.rows_a || !a.rows_b ||
        !a.cols || a.cols > kMaxCols || (a.cols & 31u) || (a.flags & ~kFuseQ)) return;
    const uint32_t wg_a = grid(a.rows_a), wg_b = grid(a.rows_b);
    if (blockIdx.x >= wg_a + wg_b) return;
    const bool side_b = blockIdx.x >= wg_a;
    const uint32_t local_wg = side_b ? blockIdx.x - wg_a : blockIdx.x;
    const uint32_t rows = side_b ? a.rows_b : a.rows_a;
    const uint32_t nb = a.cols >> 5;
    const uint32_t row0 = local_wg * kRowsPerWg;
    const auto w = tb_make_srd(side_b ? a.w_b : a.w_a);
    const auto ws = tb_make_srd(side_b ? a.ws_b : a.ws_a);
    const uint64_t y_va = side_b ? a.y_b : a.y_a;
    const uint32_t y_tok = side_b ? a.y_b_tok_bytes : a.y_a_tok_bytes;
    const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    constexpr uint32_t blocks = kBlocks<Fmt>;
    float acc[MaxM] = {};
#pragma unroll 1
    for (uint32_t base = 0; base < nb; base += blocks) {
        const uint32_t count = nb - base < blocks ? nb - base : blocks;
        if (base) __syncthreads();
        uint32_t tid = threadIdx.x;
        asm volatile("" : "+v"(tid));
        if (a.flags & kFuseQ) {
            stage_fused<MaxM, Fmt>(s, x, tid, a.x_tok_bytes, a.M, base, count, ((a.x | a.x_tok_bytes) & 15u) == 0);
        } else {
#pragma unroll 1
            for (uint32_t j = tid; j < a.M * blocks; j += kThreads) {
                const uint32_t b = j % blocks, m = j / blocks;
                if (b < count) stage_quantized<MaxM, Fmt>(s, x, xs, m * a.x_tok_bytes, m * a.xs_tok_bytes, m, b, base + b);
            }
        }
        for (uint32_t j = tid + a.M * blocks; j < MaxM * blocks; j += kThreads) {
            const uint32_t b = j % blocks, m = j / blocks;
            s.lo[m][b] = make_uint4(0, 0, 0, 0);
            s.sc[m][b] = 0.0f;
            if constexpr (Fmt != kW4A4) s.hi[m][b] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        uint32_t lane = threadIdx.x;
        asm volatile("" : "+v"(lane));
        const uint32_t row = row0 + lane / kLanesPerRow;
        if (row < rows) {
            const uint32_t roff = row * (Fmt == kQ8 ? a.cols : a.cols / 2u);
            lane_tile<MaxM, Fmt>(w, ws, roff, roff >> (Fmt == kQ8 ? 4u : 3u), lane % kLanesPerRow, base, count, s, acc);
        }
    }
    const uint32_t row = row0 + threadIdx.x / kLanesPerRow, sub = threadIdx.x % kLanesPerRow;
    if (row < rows) {
#pragma unroll
        for (uint32_t m = 0; m < MaxM; ++m) {
            float y = acc[m];
            y += tb_swz32<0x101F>(y);
            y += tb_swz32<0x081F>(y);
            y += tb_swz32<0x041F>(y);
            if (!sub && m < a.M) tb_store_f32(y_va, m * (y_tok / 4) + row, y);
        }
    }
}

// Drain after reconvergence, including the dual format branches.
VJ_TB_DEV void drain() { asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0) expcnt(0)" ::: "memory"); }

#define VJ_DENSE_V3_ENTRY(NAME, MAXM, FMT, WAVES) \
    extern "C" __global__ __launch_bounds__(kThreads, WAVES) void NAME(const Args a) { run<MAXM, FMT>(a); drain(); }
VJ_DENSE_V3_ENTRY(vj_verify_dense_v3_m4_w4a4, 4, kW4A4, 6)
VJ_DENSE_V3_ENTRY(vj_verify_dense_v3_m4_q8,   4, kQ8,   6)
VJ_DENSE_V3_ENTRY(vj_verify_dense_v3_m4_w4a8, 4, kW4A8, 6)
// The larger Stage can limit residency before the 40-VGPR cap.
VJ_DENSE_V3_ENTRY(vj_verify_dense_v3_m6_w4a4, 6, kW4A4, 4)
VJ_DENSE_V3_ENTRY(vj_verify_dense_v3_m6_q8,   6, kQ8,   5)
VJ_DENSE_V3_ENTRY(vj_verify_dense_v3_m6_w4a8, 6, kW4A8, 5)
#undef VJ_DENSE_V3_ENTRY

template <uint32_t MaxM>
VJ_TB_DEV void run_dual_fmt(const DualArgs& a) {
    // The two uniform format branches use the same LDS layout.
    __shared__ Stage<MaxM, kQ8> s;
    if (a.format == kQ8) run_dual<MaxM, kQ8>(a, s);
    else if (a.format == kW4A8) run_dual<MaxM, kW4A8>(a, s);
}
#define VJ_DENSE_V3_DUAL_ENTRY(NAME, MAXM, WAVES) \
    extern "C" __global__ __launch_bounds__(kThreads, WAVES) void NAME(const DualArgs a) { run_dual_fmt<MAXM>(a); drain(); }
VJ_DENSE_V3_DUAL_ENTRY(vj_verify_dense_v3_m4_dual, 4, 6)
VJ_DENSE_V3_DUAL_ENTRY(vj_verify_dense_v3_m6_dual, 6, 5)
#undef VJ_DENSE_V3_DUAL_ENTRY
#endif // VJ_DENSE_HELPERS_ONLY
#else
// Replay the same staging layout, K-to-lane mapping, burst consumption
// and XOR 4/2/1 reduction. This is not a simulator of LDS/VMEM timing.
template <uint32_t MaxM, uint32_t Fmt>
void replay(const Args& a) {
    const uint32_t nb = a.cols / 32u;
    const auto w = tb_make_srd(a.w), ws = tb_make_srd(a.ws);
    const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    constexpr uint32_t blocks = kBlocks<Fmt>;
    Stage<MaxM, Fmt> stages[kMaxBlocks / blocks]{};
    for (uint32_t base = 0; base < nb; base += blocks) {
        auto& s = stages[base / blocks];
        const uint32_t count = nb - base < blocks ? nb - base : blocks;
        for (uint32_t m = 0; m < a.M; ++m) {
            for (uint32_t b = 0; b < count; ++b) {
                if (a.flags & kFuseQ) {
                    const bool aligned = ((a.x | a.x_tok_bytes) & 15u) == 0;
                    uint4 v[8];
                    float mx = 0.0f;
                    for (uint32_t sub = 0; sub < 8; ++sub) {
                        v[sub] = load_fp32x4(x, m * a.x_tok_bytes + (base + b) * 128u + sub * 16u, aligned);
                        mx = fmaxf(mx, max_abs4(v[sub]));
                    }
                    uint32_t q[8];
                    for (uint32_t sub = 0; sub < 8; ++sub) q[sub] = pack_codes<Fmt>(v[sub], mx);
                    for (uint32_t sub = 0; sub < 8; ++sub) store_codes<MaxM, Fmt>(s, m, b, sub, q[sub], q[sub ^ 1u], mx);
                } else {
                    stage_quantized<MaxM, Fmt>(s, x, xs, m * a.x_tok_bytes, m * a.xs_tok_bytes, m, b, base + b);
                }
            }
        }
    }
    for (uint32_t row = 0; row < a.rows; ++row) {
        float acc[kLanesPerRow][MaxM] = {};
        const uint32_t roff = row * (Fmt == kQ8 ? a.cols : a.cols / 2u), soff = row * nb * 2u;
        for (uint32_t b = 0; b < kLanesPerRow; ++b) {
            for (uint32_t base = 0; base < nb; base += blocks)
                lane_tile<MaxM, Fmt>(w, ws, roff, soff, b, base, nb - base < blocks ? nb - base : blocks,
                          stages[base / blocks], acc[b]);
        }
        for (uint32_t m = 0; m < a.M; ++m) {
            for (uint32_t d = kLanesPerRow / 2; d; d >>= 1)
                for (uint32_t b = 0; b < d; ++b) acc[b][m] += acc[b + d][m];
            tb_store_f32(a.y, m * (a.y_tok_bytes / 4) + row, acc[0][m]);
        }
    }
}

template <uint32_t MaxM>
void replay_dual(const DualArgs& a) {
    if (!dual_compatible(a)) return;
    const Args aa{a.w_a, a.ws_a, a.x, a.xs, a.y_a, a.rows_a, a.cols, a.format, a.flags, a.M,
                  a.x_tok_bytes, a.xs_tok_bytes, a.y_a_tok_bytes};
    const Args bb{a.w_b, a.ws_b, a.x, a.xs, a.y_b, a.rows_b, a.cols, a.format, a.flags, a.M,
                  a.x_tok_bytes, a.xs_tok_bytes, a.y_b_tok_bytes};
    if (a.format == kQ8) {
        replay<MaxM, kQ8>(aa);
        replay<MaxM, kQ8>(bb);
    } else {
        replay<MaxM, kW4A8>(aa);
        replay<MaxM, kW4A8>(bb);
    }
}
#endif
} // namespace vjdensev3
