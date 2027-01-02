// SPDX-License-Identifier: AGPL-3.0-only
// k = 1..4 activation vectors through one pass over the weights (gfx906, -ffp-contract=off). A weight is read and converted once; a further
// row adds one fused multiply-add per weight. Order of all additions: that of the one-row kernels (vj_hy41_rows_abi.hpp).
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "ops/kernels/hy41/vj_hy41_rows_abi.hpp"
#include "core/hy41_layout.hpp"

namespace {
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;
#define UN _Pragma("unroll")

// d[r] += four weights times x[r][0..3], byte 0 first. S: activations in scalar registers, else one per lane.
#ifdef HY41_EMU
template <bool S, uint32_t K> inline void dot4k(uint32_t w, const float (&x)[K][4], float (&d)[K]) {
    for (int i = 0; i < 4; ++i) for (uint32_t r = 0; r < K; ++r) d[r] = fmaf(float(int8_t(w >> (8 * i))), x[r][i], d[r]);
}
#else
#define CV(b) "v_cvt_f32_i32_sdwa %[t], sext(%[w]) src0_sel:BYTE_" #b "\n\t"
#define F1(b) CV(b) "v_fmac_f32_e32 %[d0], %[a" #b "], %[t]\n\t"
#define F2(b) F1(b) "v_fmac_f32_e32 %[d1], %[b" #b "], %[t]\n\t"
#define F3(b) F2(b) "v_fmac_f32_e32 %[d2], %[c" #b "], %[t]\n\t"
#define F4(b) F3(b) "v_fmac_f32_e32 %[d3], %[e" #b "], %[t]\n\t"
#define IN(n, r, c) [n##0] c(x[r][0]), [n##1] c(x[r][1]), [n##2] c(x[r][2]), [n##3] c(x[r][3])
#define DOTK(con) \
    if constexpr (K == 1u) asm(F1(0) F1(1) F1(2) F1(3) : [d0] "+&v"(d[0]), [t] "=&v"(t) : [w] "v"(w), IN(a, 0, con)); \
    if constexpr (K == 2u) asm(F2(0) F2(1) F2(2) F2(3) : [d0] "+&v"(d[0]), [d1] "+&v"(d[1]), [t] "=&v"(t) : [w] "v"(w), IN(a, 0, con), IN(b, 1, con)); \
    if constexpr (K == 3u) asm(F3(0) F3(1) F3(2) F3(3) : [d0] "+&v"(d[0]), [d1] "+&v"(d[1]), [d2] "+&v"(d[2]), [t] "=&v"(t) \
        : [w] "v"(w), IN(a, 0, con), IN(b, 1, con), IN(c, 2, con)); \
    if constexpr (K == 4u) asm(F4(0) F4(1) F4(2) F4(3) : [d0] "+&v"(d[0]), [d1] "+&v"(d[1]), [d2] "+&v"(d[2]), [d3] "+&v"(d[3]), [t] "=&v"(t) \
        : [w] "v"(w), IN(a, 0, con), IN(b, 1, con), IN(c, 2, con), IN(e, 3, con));
template <bool S, uint32_t K> __device__ __forceinline__ void dot4k(uint32_t w, const float (&x)[K][4], float (&d)[K]) {
    float t;
    if constexpr (S) { DOTK("s") } else { DOTK("v") }
}
#endif

// ---------------------------------------------------------------- 1. q8s layout: a lane is a matrix row, activations in scalar registers
// Two buffers of C columns for all rows. The one in use has arrived; the other one is asked for before the products start, so that they cover its trip.
#ifdef HY41_EMU
template <uint32_t C> struct XV { float f[C]; float operator[](uint32_t i) const { return f[i]; } };
template <uint32_t K, class T> inline void settle(T (&)[K]) {}
#else
template <uint32_t C> using XV = float __attribute__((ext_vector_type(C), aligned(4)));
// The wait for the activations of all rows stands here, before the next ones are asked for: scalar loads can only be waited for all together.
template <uint32_t K, class T> __device__ __forceinline__ void settle(T (&v)[K]) {
    if constexpr (K == 1u) asm volatile("" : "+s"(v[0]));
    if constexpr (K == 2u) asm volatile("" : "+s"(v[0]), "+s"(v[1]));
    if constexpr (K == 3u) asm volatile("" : "+s"(v[0]), "+s"(v[1]), "+s"(v[2]));
    if constexpr (K == 4u) asm volatile("" : "+s"(v[0]), "+s"(v[1]), "+s"(v[2]), "+s"(v[3]));
    __builtin_amdgcn_sched_barrier(0);
}
#endif
template <uint32_t K, uint32_t C> struct Buf { XV<C> r[K]; };
template <uint32_t C> __device__ __forceinline__ XV<C> ask1(q8s::C<float> p) {
#ifdef HY41_EMU
    XV<C> v; memcpy(&v, p, sizeof v); return v;
#else
    return *reinterpret_cast<const volatile __attribute__((address_space(4))) XV<C>*>(p);   // volatile: stays where it stands, else it sinks to its first use
#endif
}
template <uint32_t K, uint32_t C, uint32_t STEP> __device__ __forceinline__ Buf<K, C> ask(q8s::C<float> x) {
    Buf<K, C> b;
    UN for (uint32_t r = 0; r < K; ++r) b.r[r] = ask1<C>(x + r * STEP);
    return b;
}
__device__ __forceinline__ float half_of(uint32_t s, uint32_t h) {
#ifdef HY41_EMU
    return simd::half(h ? s >> 16 : s & 0xffffu);
#else
    float v;
    if (h == 0u) asm("v_cvt_f32_f16_e32 %0, %1" : "=v"(v) : "v"(s));
    else asm("v_cvt_f32_f16_sdwa %0, %1 dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:WORD_1" : "=v"(v) : "v"(s));
    return v;
#endif
}
template <uint32_t K, uint32_t C> struct Two { Buf<K, C> b[2]; };
template <uint32_t K, uint32_t C, uint32_t STEP, class F>
__device__ __forceinline__ void record(const q8s::Rec& rec, Two<K, C>& x, q8s::C<float> xp, bool more, float (&v)[K], F next) {
    constexpr uint32_t N = 64u / C;
    const uint4 q[4] = {rec.q[0], rec.q[1], rec.q[2], rec.q[3]};
    const uint32_t s = rec.s;
    float d[K];
    UN for (uint32_t c = 0; c < N; ++c) {
        const uint32_t col = c * C, p = col / 16u;
        auto& cur = x.b[c & 1u];
        settle(cur.r);
        const Buf<K, C> use = cur;
        x.b[(c & 1u) ^ 1u] = ask<K, C, STEP>(c + 1u < N || more ? xp + col + C : xp);   // after the last record: a repeat, a hit in the scalar cache
        __builtin_amdgcn_sched_barrier(0);
        if (col % 32u == 0u) UN for (uint32_t r = 0; r < K; ++r) d[r] = 0.f;
        UN for (uint32_t i = 0; i < C; i += 4u) {
            const uint32_t w[4] = {q[p].x, q[p].y, q[p].z, q[p].w};
            float a[K][4];
            UN for (uint32_t r = 0; r < K; ++r) UN for (uint32_t j = 0; j < 4u; ++j) a[r][j] = use.r[r][i + j];
            dot4k<true, K>(w[(col + i) % 16u / 4u], a, d);
        }
        const uint32_t end = col + C;
        if (end % 32u == 0u) {
            const float sc = half_of(s, end / 32u - 1u);
            UN for (uint32_t r = 0; r < K; ++r) v[r] = fmaf(d[r], sc, v[r]);
        }
        __builtin_amdgcn_sched_barrier(0);
        if (end % 16u == 0u) next(end / 16u - 1u);
        if (end == 64u) next(4u);
        __builtin_amdgcn_sched_barrier(0);
    }
}
template <uint32_t K, uint32_t STEP, bool DEEP> __device__ __forceinline__ void rows64k(uint64_t w, uint64_t x, uint32_t n, float (&v)[K]) {
    constexpr uint32_t C = K <= 2u ? 16u : 8u;
    UN for (uint32_t r = 0; r < K; ++r) v[r] = 0.f;
    if (n == 0u) return;
    auto xp = q8s::cp(x);
    Two<K, C> xs;
    xs.b[0] = ask<K, C, STEP>(xp);
    __builtin_amdgcn_sched_barrier(0);
    q8s::Rec a = q8s::load_rec(w);
    if constexpr (!DEEP) {
        // One record in registers: step p of the next one is asked for as soon as step p has been used, and the other three steps cover the trip.
#pragma nounroll
        for (; n > 1u; --n) {
            record<K, C, STEP>(a, xs, xp, true, v, [&](uint32_t p) { q8s::refill(a, w + kQ8sRec, p); });
            w += kQ8sRec;
            xp += 64;
        }
        record<K, C, STEP>(a, xs, xp, false, v, [](uint32_t) {});
        return;
    }
    if (n == 1u) { record<K, C, STEP>(a, xs, xp, false, v, [](uint32_t) {}); return; }
    q8s::Rec b = q8s::load_rec(w + kQ8sRec);
    __builtin_amdgcn_sched_barrier(0);
#pragma nounroll
    for (; n >= 4u; n -= 2u) {
        record<K, C, STEP>(a, xs, xp, true, v, [&](uint32_t p) { q8s::refill(a, w + 2u * kQ8sRec, p); });
        record<K, C, STEP>(b, xs, xp + 64, true, v, [&](uint32_t p) { q8s::refill(b, w + 3u * kQ8sRec, p); });
        w += 2u * kQ8sRec;
        xp += 128;
    }
    if (n == 3u) {
        record<K, C, STEP>(a, xs, xp, true, v, [&](uint32_t p) { q8s::refill(a, w + 2u * kQ8sRec, p); });
        record<K, C, STEP>(b, xs, xp + 64, true, v, [](uint32_t) {});
        record<K, C, STEP>(a, xs, xp + 128, false, v, [](uint32_t) {});
        return;
    }
    record<K, C, STEP>(a, xs, xp, true, v, [](uint32_t) {});
    record<K, C, STEP>(b, xs, xp + 64, false, v, [](uint32_t) {});
}
template <uint32_t K, uint32_t W, uint32_t STEP, bool DEEP = K == 1u> __device__ __forceinline__ void rows_q8s(const RowsQ8sKA& a) {
    __shared__ float part[W * 64u * K];
    const uint32_t g = q8s::uniform(blockIdx.x);
    const uint32_t seg = (g >= a.wg_end[0] ? 1u : 0u) + (g >= a.wg_end[1] ? 1u : 0u) + (g >= a.wg_end[2] ? 1u : 0u);
    if (a.x_step != STEP || seg >= a.nseg || g >= a.wg_end[seg]) return;
    const uint32_t t = g - (seg == 0u ? 0u : a.wg_end[seg - 1u]), lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6);
    const uint32_t first = q8s_first(wave, a.q, a.rem);
    float v[K];
    rows64k<K, STEP, DEEP>(a.w[seg] + (uint64_t(t) * a.recs + first) * kQ8sRec, a.x + uint64_t(first * 64u) * 4u, q8s_count(wave, a.q, a.rem), v);
    UN for (uint32_t r = 0; r < K; ++r) part[(r * W + wave) * 64u + lane] = v[r];
    __syncthreads();
    static_assert(W >= K);
    if (wave >= K) return;                                             // wave r adds the parts of row r, wave 0 first
    const uint32_t at = wave * W * 64u + lane;
    float s = part[at];
    UN for (uint32_t j = 1u; j < W; ++j) s += part[at + j * 64u];
    gp<float>(a.y[seg])[wave * a.y_step[seg] + t * 64u + lane] = s;
}

__device__ __forceinline__ uint4 load16(G<const uint8_t> w, uint32_t o) { uint4 q; __builtin_memcpy(&q, w + o, 16); return q; }
// ---------------------------------------------------------------- 2. layout of q8_row1, here too a lane is a matrix row (split of DeepSeek's six-row down, 9b735d23)
// A group owns 64 rows, wave b the 256 columns of block b. Every activation serves 64 rows from a scalar register, and the sum over 16 lanes of the
// one-row kernel becomes a sum inside the lane: chain l there is step l here, and the tree over l is folded as the chains come in.
VJ_HY_FN constexpr uint32_t lane_x(uint32_t fmt, uint32_t i) { return fmt == kFmtQ8 ? i * 8u : (i >> 1) * 8u + (i & 1u) * 128u; }   // half chain i = 0..31
template <uint32_t K> __device__ __forceinline__ void fold(uint32_t l, const float (&d)[K], float (&acc)[4][K], float (&v)[K]) {   // l is a constant after unrolling
    UN for (uint32_t r = 0; r < K; ++r) {
        float s = d[r];
        if ((l & 1u) == 0u) { acc[0][r] = s; continue; }
        s += acc[0][r];
        if ((l & 2u) == 0u) { acc[1][r] = s; continue; }
        s += acc[1][r];
        if ((l & 4u) == 0u) { acc[2][r] = s; continue; }
        s += acc[2][r];
        if ((l & 8u) == 0u) { acc[3][r] = s; continue; }
        v[r] = s + acc[3][r];
    }
}
// TILE: rows of a group lie block by block, [64 rows][block][row], every block 272 bytes (Q8: values | 8 scales) or 512 (BF16). In the row order a wave reads
// 64 places 3264 or 6144 bytes apart, more 4 KB pages than the page cache of a unit holds (MEASURED 59 us instead of 20).
struct NoTouch { __device__ __forceinline__ void operator()(uint32_t) const {} };
// touch(l): before the weights of the chains l + 5 .. l + 8 are asked for, l = 3 and 7, and touch(16) before the first ones.
template <uint32_t K, uint32_t STEP, uint32_t FMT, uint32_t NB, bool TILE, class T = NoTouch>
__device__ __forceinline__ void lane_block(uint64_t wa, uint32_t blk, uint32_t lane, q8s::C<float> xp, float (&v)[K], T touch = T()) {
    constexpr uint32_t one = FMT == kFmtQ8 ? 272u : 512u;
    const auto w = gp<const uint8_t>(wa + blk * (TILE ? 64u * one : FMT == kFmtQ8 ? 256u : 512u));
    const uint32_t at = lane * (TILE ? one : dense_unit_bytes(NB, FMT));
    Buf<K, 8u> xs[2];
    touch(16u);
    xs[0] = ask<K, 8u, STEP>(xp);
    __builtin_amdgcn_sched_barrier(0);
    // Q8: two cache lines of four chains each; a line is asked for in one go. BF16: four chains, two halves of 16 bytes each.
    uint4 q[8];
    uint4 sc = {0u, 0u, 0u, 0u};
    const auto get = [&](uint32_t i) { q[i & 7u] = load16(w, at + (FMT == kFmtQ8 ? i * 16u : (i >> 1) * 16u + (i & 1u) * 256u)); };
    if constexpr (FMT == kFmtQ8) sc = load16(TILE ? w + 256 : gp<const uint8_t>(wa + NB * 256u + blk * 16u), at);
    UN for (uint32_t i = 0; i < 8u; ++i) get(i);
    __builtin_amdgcn_sched_barrier(0);
    float acc[4][K], d[K];
    UN for (uint32_t i = 0; i < 32u; ++i) {
        const uint32_t l = i >> 1, h = i & 1u;
        auto& cur = xs[h];
        settle(cur.r);
        const Buf<K, 8u> use = cur;
        xs[h ^ 1u] = ask<K, 8u, STEP>(xp + (i + 1u < 32u ? lane_x(FMT, i + 1u) : 0u));
        __builtin_amdgcn_sched_barrier(0);
        if (h == 0u) UN for (uint32_t r = 0; r < K; ++r) d[r] = 0.f;
        const uint4 c = q[(FMT == kFmtQ8 ? l : i) & 7u];
        const uint32_t cw[4] = {c.x, c.y, c.z, c.w};
        if constexpr (FMT == kFmtQ8) {
            UN for (uint32_t j = 0; j < 2u; ++j) {
                float a[K][4];
                UN for (uint32_t r = 0; r < K; ++r) UN for (uint32_t m = 0; m < 4u; ++m) a[r][m] = use.r[r][j * 4u + m];
                dot4k<true, K>(cw[h * 2u + j], a, d);
            }
        } else {
            UN for (uint32_t j = 0; j < 4u; ++j) {
                const float lo = flt(cw[j] << 16), hi = flt(cw[j] & 0xffff0000u);
                UN for (uint32_t r = 0; r < K; ++r) d[r] = fmaf(lo, use.r[r][2u * j], d[r]);
                UN for (uint32_t r = 0; r < K; ++r) d[r] = fmaf(hi, use.r[r][2u * j + 1u], d[r]);
            }
        }
        __builtin_amdgcn_sched_barrier(0);
        if (h == 1u) {
            if constexpr (FMT == kFmtQ8) {
                const uint32_t sw[4] = {sc.x, sc.y, sc.z, sc.w};
                const float f = half_of(sw[l >> 2], (l >> 1) & 1u);
                UN for (uint32_t r = 0; r < K; ++r) d[r] *= f;
            }
#ifndef HY41_EMU
            UN for (uint32_t r = 0; r < K; ++r) asm volatile("" : "+v"(d[r]));
#endif
            fold<K>(l, d, acc, v);
        }
        __builtin_amdgcn_sched_barrier(0);
        if constexpr (FMT == kFmtQ8) { if (h == 1u && (l & 3u) == 3u) touch(l); if (h == 1u && (l & 3u) == 3u && l + 5u < 16u) UN for (uint32_t m = 5u; m < 9u; ++m) get(l + m); }
        else if (i + 8u < 32u) get(i + 8u);
        __builtin_amdgcn_sched_barrier(0);
    }
}
// Arguments are read where they are used: kept over the products they cost scalar registers that the activations need.
#ifdef HY41_EMU
#define VJ_HY_LATE(a) const RowsLaneKA* ka = &(a)
#else
#define VJ_HY_LATE(a) const auto* ka = (const volatile __attribute__((address_space(4))) RowsLaneKA*)__builtin_amdgcn_kernarg_segment_ptr()
#endif
template <uint32_t K, uint32_t NB, uint32_t STEP, bool TILE = false> __device__ __forceinline__ void rows_lane(const RowsLaneKA& a) {
    static_assert(NB >= K);
    __shared__ float part[K * NB * 64u];
    VJ_HY_LATE(a);
    const uint32_t g = q8s::uniform(blockIdx.x), lane = threadIdx.x & 63u, blk = q8s::uniform(threadIdx.x >> 6);
    const uint32_t e0 = ka->wg_end[0], e1 = ka->wg_end[1], si = (g >= e0 ? 1u : 0u) + (g >= e1 ? 1u : 0u);
    if (ka->x_step != STEP || si >= ka->nseg || g >= ka->wg_end[si]) return;
    const uint32_t t = g - (si == 0u ? 0u : si == 1u ? e0 : e1), fmt = ka->fmt[si];
    if (fmt > kFmtBf16 || (NB != 12u && fmt != kFmtQ8)) return;
    float v[K];
    {
        const auto xp = q8s::cp(ka->x + uint64_t(blk) * 1024u);
        const uint64_t w = ka->w[si] + uint64_t(t * 64u) * dense_unit_bytes(NB, fmt);
        if (NB != 12u || fmt == kFmtQ8) lane_block<K, STEP, kFmtQ8, NB, TILE>(w, blk, lane, xp, v);
        else if constexpr (NB == 12u) {
            auto xb = xp;
#ifndef HY41_EMU
            asm("" : "+s"(xb));                                        // else the first loads of both branches are merged and their values kept twice
#endif
            lane_block<K, STEP, kFmtBf16, NB, TILE>(w, blk, lane, xb, v);
        }
    }
    UN for (uint32_t r = 0; r < K; ++r) part[(r * NB + blk) * 64u + lane] = v[r];
    __syncthreads();
    if (blk >= K) return;                                              // wave r finishes row r
    const uint64_t yv = ka->y[si]; const uint32_t ys = ka->y_step[si], mode = ka->mode[si];
    const bool glu = mode == kQ8SwiGlu;
    if (glu && lane >= 32u) return;
    const float* p = part + blk * NB * 64u + (glu ? 2u * lane : lane);
    float s = 0.f;
    UN for (uint32_t b = 0; b < NB; ++b) s += p[b * 64u];
    if (glu) {
        float up = 0.f;
        UN for (uint32_t b = 0; b < NB; ++b) up += p[b * 64u + 1u];
        s = s / (1.f + expf1(-s)) * up;
    }
    gp<float>(yv)[blk * ys + t * (glu ? 32u : 64u) + lane] = s;
}
// ---------------------------------------------------------------- 3. the live layout and the live walk: a lane keeps its 16 columns and goes down the matrix rows
// lane12 reads 64 places 3264 or 6144 bytes apart at once (59 us on the card), tiles need another order of the weights. Here three waves read one matrix row,
// neighbouring bytes, as the plain kernel does. A wave carries two activation vectors (32 registers); for k = 3 and 4 three more waves of the
// group carry the others and read the same cache lines at nearly the same time.
#ifndef VJ_HY_PARTS_ONLY         // vj_hy41_split_first_walk.hip takes the products and has its own walk
struct WRow { uint4 q; uint16_t s; };
__device__ __forceinline__ WRow wfetch(G<const uint8_t> w, uint32_t qo, uint32_t so) { WRow r; __builtin_memcpy(&r.q, w + qo, 16); __builtin_memcpy(&r.s, w + so, 2); return r; }
constexpr uint32_t kWalkPart = 1024u;
static_assert(65u * 12u <= kWalkPart);
template <uint32_t N> __device__ __forceinline__ void walk_rows(uint64_t xa, uint32_t x_step, G<const uint8_t> w, uint32_t units, uint32_t fmt, uint32_t blk, uint32_t l, float* part) {
    const uint32_t ub = dense_unit_bytes(12u, fmt);
    float x[N][4][4], prev[N];
    UN for (uint32_t r = 0; r < N; ++r) { prev[r] = 0.f; UN for (uint32_t c = 0; c < 4u; ++c) __builtin_memcpy(x[r][c], gp<const float>(xa) + r * x_step + blk * 256u + dense_x_chunk(l, c, fmt), 16); }
    uint32_t slot = blk;
    const auto put = [&] {                                                // the sums of the row before; the first call writes the unused row 0
        UN for (uint32_t r = 0; r < N; ++r) { const float v = sum16(prev[r]); if (l == 15u) part[r * kWalkPart + slot] = v; }
        slot += 12u;
    };
    uint32_t left = units - 1u;
    if (fmt == kFmtQ8) {
        uint32_t qo = q8_off(blk, l), so = q8_scale_off(12u, blk, l);
        WRow r[2];
        const auto next = [&](uint32_t p) { r[p] = wfetch(w, qo, so); const uint32_t st = left ? ub : 0u; left -= left ? 1u : 0u; qo += st, so += st; };
        next(0u);
        __builtin_amdgcn_sched_barrier(0);
#pragma nounroll
        for (uint32_t todo = units;;) {
            bool done = false;
            UN for (uint32_t p = 0; p < 2u; ++p) {
                next(p ^ 1u);
                __builtin_amdgcn_sched_barrier(0);
                float d[N];
                UN for (uint32_t j = 0; j < N; ++j) d[j] = 0.f;
                const uint32_t q[4] = {r[p].q.x, r[p].q.y, r[p].q.z, r[p].q.w};
                UN for (uint32_t c = 0; c < 4u; ++c) { float a[N][4]; UN for (uint32_t j = 0; j < N; ++j) UN for (uint32_t m = 0; m < 4u; ++m) a[j][m] = x[j][c][m]; dot4k<false, N>(q[c], a, d); }
                const float f = half(r[p].s);
                UN for (uint32_t j = 0; j < N; ++j) d[j] *= f;
                put();
                UN for (uint32_t j = 0; j < N; ++j) prev[j] = d[j];
                if (--todo == 0u) { done = true; break; }
            }
            if (done) break;
        }
    } else {
        uint32_t qo = dense_off(blk, l, 0u, kFmtBf16);
        const auto get = [&](uint32_t o) { return load16(w, qo + o); };
        uint4 a = get(0u), b;
        __builtin_amdgcn_sched_barrier(0);
#pragma nounroll
        for (uint32_t todo = units; todo != 0u; --todo) {
            float d[N];
            UN for (uint32_t j = 0; j < N; ++j) d[j] = 0.f;
            b = get(256u);
            __builtin_amdgcn_sched_barrier(0);
            const auto half_row = [&](const uint4& q, uint32_t c0) {
                const uint32_t v[4] = {q.x, q.y, q.z, q.w};
                UN for (uint32_t i = 0; i < 4u; ++i) {
                    const float lo = flt(v[i] << 16), hi = flt(v[i] & 0xffff0000u);
                    UN for (uint32_t j = 0; j < N; ++j) d[j] = fmaf(lo, x[j][c0 + (i >> 1)][(2u * i) & 3u], d[j]);
                    UN for (uint32_t j = 0; j < N; ++j) d[j] = fmaf(hi, x[j][c0 + (i >> 1)][(2u * i + 1u) & 3u], d[j]);
                }
            };
            half_row(a, 0u);
            qo += left ? ub : 0u, left -= left ? 1u : 0u;
            a = get(0u);
            __builtin_amdgcn_sched_barrier(0);
            half_row(b, 2u);
            put();
            UN for (uint32_t j = 0; j < N; ++j) prev[j] = d[j];
        }
    }
    put();
}
template <uint32_t K> __device__ __forceinline__ void rows_walk(const RowsWalkKA& a) {
    __shared__ float part[K * kWalkPart];
    const uint32_t g = q8s::uniform(blockIdx.x), tid = threadIdx.x, wave = q8s::uniform(tid >> 6), p = q8s::uniform(wave / 3u), blk = (tid - p * 192u) >> 4, l = tid & 15u;
    if (a.q.abi != kQ8Abi || a.q.nseg == 0u || a.q.nseg > 3u) return;
    uint32_t si = 0u;
    if (g >= a.q.s[0].wg_end) si = 1u;
    if (g >= a.q.s[1].wg_end && a.q.nseg == 3u) si = 2u;
    si = q8s::uniform(si);
    if (si >= a.q.nseg) return;
    const Q8Seg& s = a.q.s[si];
    if (g >= s.wg_end) return;
    const uint32_t mode = (s.shape >> 16) & 255u, fmt = s.shape >> 24, x_step = a.x_step;
    const Q8Span u = q8_units(g - (si ? a.q.s[si - 1u].wg_end : 0u), s.q, s.rem, mode);
    // one number, one scalar compare: an || chain in front of the barrier becomes a branch on vcc
    uint32_t bad = ((s.shape & 0xffffu) ^ (12u | 1u << 8)) | (u.n - 1u) >> 6 | fmt >> 1;       // 1 to 64 rows of the group; 65 x 12 sums fit into kWalkPart
#ifndef HY41_EMU
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(bad) : "v"(bad));
#endif
    if (bad != 0u) return;
    const auto w = gp<const uint8_t>(s.w + uint64_t(u.first) * dense_unit_bytes(12u, fmt));
    if constexpr (K == 1u) walk_rows<1u>(s.x, x_step, w, u.n, fmt, blk, l, part);
    if constexpr (K == 2u || K == 4u) walk_rows<2u>(s.x + uint64_t(p * 2u * x_step) * 4u, x_step, w, u.n, fmt, blk, l, part + p * 2u * kWalkPart);
    if constexpr (K == 3u) {
        if (p == 0u) walk_rows<2u>(s.x, x_step, w, u.n, fmt, blk, l, part);
        else walk_rows<1u>(s.x + uint64_t(2u * x_step) * 4u, x_step, w, u.n, fmt, blk, l, part + 2u * kWalkPart);
    }
    __syncthreads();
    if (wave >= K) return;                                             // wave r finishes row r
    const bool glu = mode == kQ8SwiGlu;
    const uint32_t lane = tid & 63u, outs = glu ? u.n >> 1 : u.n, row0 = glu ? u.first >> 1 : u.first;
    if (lane >= outs || row0 + lane >= s.rows) return;
    const float* q = part + wave * kWalkPart + 12u + lane * (glu ? 24u : 12u);
    float v = 0.f;
    UN for (uint32_t b = 0; b < 12u; ++b) v += q[b];
    if (glu) {
        float up = 0.f;
        UN for (uint32_t b = 0; b < 12u; ++b) up += q[12u + b];
        v = v / (1.f + expf1(-v)) * up;
    }
    gp<float>(s.y)[wave * a.y_step + row0 + lane] = v;
}
#endif
}  // namespace

#ifndef VJ_HY_PARTS_ONLY
#ifndef VJ_HY_K
#error "one object per k: -DVJ_HY_K=1..4"
#endif
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
#define KERNEL(name, threads, vgpr, args, call) \
    extern "C" __global__ __launch_bounds__(threads, 1) __attribute__((amdgpu_num_vgpr(vgpr))) void CAT(name, VJ_HY_K)(args a) { call; }
// The distance between two activation vectors is fixed, so that a scalar load finds every row by its immediate offset.
KERNEL(vj_hy41_rows_q8s16_k, 1024, 64, RowsQ8sKA, (rows_q8s<VJ_HY_K, 16u, kMaxValueCols>(a)))
KERNEL(vj_hy41_rows_q8s8_k, 512, 64, RowsQ8sKA, (rows_q8s<VJ_HY_K, 8u, kMaxValueCols>(a)))
KERNEL(vj_hy41_rows_q8s4_k, 256, 64, RowsQ8sKA, (rows_q8s<VJ_HY_K, 4u, kDim>(a)))
KERNEL(vj_hy41_rows_q8s8a_k, 512, 64, RowsQ8sKA, (rows_q8s<VJ_HY_K, 8u, kDim>(a)))   // attention input, order of q8s_in8 / q8s_in_sub8
KERNEL(vj_hy41_rows_lane12_k, 768, 64, RowsLaneKA, (rows_lane<VJ_HY_K, 12u, kDim>(a)))     // ffn_in
KERNEL(vj_hy41_rows_lane8_k, 512, 64, RowsLaneKA, (rows_lane<VJ_HY_K, 8u, 2048u>(a)))      // ffn_out
KERNEL(vj_hy41_rows_tile12_k, 768, 64, RowsLaneKA, (rows_lane<VJ_HY_K, 12u, kDim, true>(a)))      // ffn_in, rows of a tile block by block
KERNEL(vj_hy41_rows_walk12_k, (VJ_HY_K > 2 ? 384 : 192), 64, RowsWalkKA, (rows_walk<VJ_HY_K>(a)))      // ffn_in, layout and walk of the live kernel
#endif
