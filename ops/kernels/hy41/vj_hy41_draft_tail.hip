// SPDX-License-Identifier: AGPL-3.0-only
// DFly2.1 draft tail: SwiGLU of two halves, int8 screen for three rows, upper values with the logit correction, exact rows. See core/hy41_draft_tail.hpp.
#include "ops/kernels/hy41/vj_hy41_draft_common.hiph"
#include "core/hy41_draft.hpp"
#include "core/hy41_draft_tail.hpp"
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "ops/kernels/hy41/vj_hy41_head_abi.hpp"
using namespace vegajet::hy41;
using namespace vegajet::hy41::draft;
namespace tail {
typedef uint32_t U4 __attribute__((vector_size(16)));
typedef float F4 __attribute__((vector_size(16)));
#ifdef HY41_EMU
inline uint64_t some(bool b) { uint64_t m = 0; const uint64_t* e = ::emu::wave_exchange(b); for (int i = 0; i < 64; ++i) m |= e[i] << i; return m; }
struct X8 { float f[8]; float operator[](uint32_t i) const { return f[i]; } };
inline X8 ask(q8s::C<float> p) { X8 v; memcpy(&v, p, sizeof v); return v; }
inline void settle(X8 (&)[3]) {}
inline void dot4(uint32_t w, const X8 (&x)[3], uint32_t i, float (&d)[3]) {
    for (uint32_t j = 0; j < 4; ++j) for (uint32_t r = 0; r < 3; ++r) d[r] = fmaf(float(int8_t(w >> (8 * j))), x[r][i + j], d[r]);
}
#define TAIL_BAR
#else
__device__ __forceinline__ uint64_t some(bool b) { return __builtin_amdgcn_ballot_w64(b); }
typedef float X8 __attribute__((ext_vector_type(8), aligned(4)));
__device__ __forceinline__ X8 ask(q8s::C<float> p) { return *reinterpret_cast<const volatile __attribute__((address_space(4))) X8*>(p); }
__device__ __forceinline__ void settle(X8 (&v)[3]) { asm volatile("" : "+s"(v[0]), "+s"(v[1]), "+s"(v[2])); __builtin_amdgcn_sched_barrier(0); }
#define TC(b) "v_cvt_f32_i32_sdwa %[t], sext(%[w]) src0_sel:BYTE_" #b "\n\tv_fmac_f32_e32 %[d0], %[a" #b "], %[t]\n\tv_fmac_f32_e32 %[d1], %[b" #b "], %[t]\n\tv_fmac_f32_e32 %[d2], %[c" #b "], %[t]\n\t"
#define TI(n, r) [n##0] "s"(float(x[r][i])), [n##1] "s"(float(x[r][i + 1])), [n##2] "s"(float(x[r][i + 2])), [n##3] "s"(float(x[r][i + 3]))
__device__ __forceinline__ void dot4(uint32_t w, const X8 (&x)[3], uint32_t i, float (&d)[3]) {
    float t;
    asm(TC(0) TC(1) TC(2) TC(3) : [d0] "+&v"(d[0]), [d1] "+&v"(d[1]), [d2] "+&v"(d[2]), [t] "=&v"(t) : [w] "v"(w), TI(a, 0), TI(b, 1), TI(c, 2));
}
#define TAIL_BAR __builtin_amdgcn_sched_barrier(0)
#endif
__device__ __forceinline__ U4 step(uint64_t w, uint32_t p, uint32_t lane) { return gp<const U4>(w)[p * 64u + lane]; }
__device__ __forceinline__ float unbf(uint32_t q, bool up) { return __uint_as_float(up ? q & 0xffff0000u : q << 16); }
}   // namespace tail

extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_siluh(SiluHalfKA a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i >= a.n) return;
    const float g = gp<const float>(a.gh)[i] + gp<const float>(a.ge)[i], u = gp<const float>(a.uh)[i] + gp<const float>(a.ue)[i];
    gp<float>(a.a)[i] = g / (1.0f + __expf(-g)) * u;
}

// One group per tile of 64 rows, eight waves with six records each. The activations of all three rows lie in scalar registers, 8 columns at a time;
// the next 8 are asked for before the products of the current ones start.
extern "C" __global__ void __launch_bounds__(512, 1) vj_hy41_draft_screen_r3(ScreenKA a) {
    constexpr uint32_t W = 8u, N = kHeadRecs / W, K = 3u;
    __shared__ float part[W * 64u * K];
    if (a.M != K || a.x_stride != kHeadCols) return;
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), t = blockIdx.x;
    if (t >= a.tiles) return;
    const uint64_t tile = a.q + uint64_t(t) * kHeadTile;
    uint64_t w = tile + wave * (N * kHeadRec);
    q8s::C<float> xp = q8s::cp(a.x + wave * (N * 256u));
    tail::X8 xs[2][K];
    UNROLL for (uint32_t r = 0; r < K; ++r) xs[0][r] = tail::ask(xp + r * kHeadCols);
    tail::U4 q[4];
    UNROLL for (uint32_t p = 0; p < 4u; ++p) q[p] = tail::step(w, p, lane);
    TAIL_BAR;
    float v[K];
    UNROLL for (uint32_t r = 0; r < K; ++r) v[r] = 0.f;
#pragma nounroll
    for (uint32_t n = N; n; --n) {
        const bool more = n > 1u;
        UNROLL for (uint32_t c = 0; c < 8u; ++c) {
            auto& cur = xs[c & 1u];
            tail::settle(cur);
            tail::X8 use[K];
            UNROLL for (uint32_t r = 0; r < K; ++r) use[r] = cur[r];
            const q8s::C<float> nx = c < 7u || more ? xp + (c + 1u) * 8u : xp;
            UNROLL for (uint32_t r = 0; r < K; ++r) xs[(c & 1u) ^ 1u][r] = tail::ask(nx + r * kHeadCols);
            TAIL_BAR;
            const uint32_t p = c >> 1, k = (c & 1u) * 2u;
            tail::dot4(q[p][k], use, 0u, v);
            tail::dot4(q[p][k + 1u], use, 4u, v);
            TAIL_BAR;
            if (c & 1u) q[p] = tail::step(more ? w + kHeadRec : w, p, lane);   // the last record repeats itself: inside the tile
            TAIL_BAR;
        }
        w += kHeadRec;
        xp += 64;
    }
    UNROLL for (uint32_t r = 0; r < K; ++r) part[(r * W + wave) * 64u + lane] = v[r];
    __syncthreads();
    if (wave >= K) return;
    float s = part[wave * W * 64u + lane];
    UNROLL for (uint32_t j = 1u; j < W; ++j) s += part[(wave * W + j) * 64u + lane];
    gp<float>(a.y)[uint64_t(wave) * a.y_stride + t * 64u + lane] = s * gp<const float>(tile + kHeadRecs * kHeadRec)[lane];
    if (t) return;
    float n = 0.f;
    UNROLL for (uint32_t j = 0; j < kHeadCols / 256u; ++j) {
        const tail::F4 c = gp<const tail::F4>(a.x)[wave * (kHeadCols / 4u) + j * 64u + lane];
        n = fmaf(c[0], c[0], n), n = fmaf(c[1], c[1], n), n = fmaf(c[2], c[2], n), n = fmaf(c[3], c[3], n);
    }
    UNROLL for (uint32_t d = 1u; d < 64u; d <<= 1) n += __shfl_xor(n, d);
    if (!lane) gp<float>(a.nrm)[wave] = sqrtf(n) * kHeadNormUp;
}

// The walk of vj_hy41_draft_headp over the correction matrix; here with the screened base value and its bound.
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_headup(HeadUpKA a) {
    __shared__ float red[4];
    const uint32_t lane = threadIdx.x & 63u, wave = threadIdx.x >> 6, grp = lane >> 4, seg = lane & 15u;
    float l[8];
    UNROLL for (uint32_t k = 0; k < 8u; ++k) l[k] = gp<const float>(a.low)[seg * 8u + k];
    const G<const float> e = gp<const float>(a.q + uint64_t(blockIdx.x * 4u + wave) * kHeadTile + kHeadRecs * kHeadRec) + 64;
    const float nrm = gp<const float>(a.nrm)[0];
    float lo = -INFINITY;
    for (uint32_t j = 0; j < 16u; ++j) {
        const uint32_t r = j * 4u + grp, v = blockIdx.x * 256u + wave * 64u + r;
        float s = 0.f;
        if (v < a.nvocab) {
            const tail::U4 q = gp<const tail::U4>(a.out)[uint64_t(v) * 16u + seg];
            UNROLL for (uint32_t k = 0; k < 4u; ++k) s = fmaf(tail::unbf(q[k], false), l[2u * k], s), s = fmaf(tail::unbf(q[k], true), l[2u * k + 1u], s);
        }
        UNROLL for (uint32_t d = 1u; d < 16u; d <<= 1) s += __shfl_xor(s, d);
        if (!seg && v < a.nvocab) {
            const float m = gp<const float>(a.base)[v] + s, b = e[r] * nrm;
            gp<float>(a.hi)[v] = m + b;
            lo = fmaxf(lo, m - b);
        }
    }
    UNROLL for (uint32_t d = 1u; d < 64u; d <<= 1) lo = fmaxf(lo, __shfl_xor(lo, d));
    if (!lane) red[wave] = lo;
    __syncthreads();
    if (threadIdx.x == 0u) gp<float>(a.thr)[blockIdx.x] = fmaxf(fmaxf(red[0], red[1]), fmaxf(red[2], red[3]));
}

// Up to four rows at a time, 16 lanes a row: base in the order of shlds2, correction in the order of headp.
extern "C" __global__ void __launch_bounds__(64, 1) vj_hy41_draft_exact(HeadExactKA a) {
    const uint32_t lane = threadIdx.x, grp = lane >> 4, seg = lane & 15u;
    float thr = -INFINITY;
    for (uint32_t t = lane; t < a.thrs; t += 64u) thr = fmaxf(thr, gp<const float>(a.thr)[t]);
    UNROLL for (uint32_t d = 1u; d < 64u; d <<= 1) thr = fmaxf(thr, __shfl_xor(thr, d));
    float bv = -INFINITY;
    uint32_t bi = 0xffffffffu;
    const uint32_t tiles = (a.nvocab + 63u) / 64u;
    for (uint32_t t = blockIdx.x; t < tiles; t += a.groups) {      // neighbours in the vocabulary go to different groups
        const uint32_t mine = t * 64u + lane;
        uint64_t m = tail::some(mine < a.nvocab && !(gp<const float>(a.hi)[mine] < thr));   // keeps a NaN
        while (m) {
            uint32_t row = 0xffffffffu;
            UNROLL for (uint32_t g = 0; g < 4u; ++g) if (m) {
                const uint32_t r = t * 64u + uint32_t(__builtin_ctzll(m));
                m &= m - 1u;
                if (g == grp) row = r;
            }
            float b = 0.f, s = 0.f;
            if (row != 0xffffffffu) {
                const G<const tail::U4> w = gp<const tail::U4>(a.w + uint64_t(row) * (kDim * 2u));
                const G<const tail::F4> x = gp<const tail::F4>(a.x);
#pragma clang loop unroll_count(4)
                for (uint32_t c = 0; c < kDim / 128u; ++c) {
                    const tail::U4 q = w[c * 16u + seg];
                    const tail::F4 x0 = x[c * 32u + seg * 2u], x1 = x[c * 32u + seg * 2u + 1u];
                    b = fmaf(tail::unbf(q[0], false), x0[0], b), b = fmaf(tail::unbf(q[0], true), x0[1], b);
                    b = fmaf(tail::unbf(q[1], false), x0[2], b), b = fmaf(tail::unbf(q[1], true), x0[3], b);
                    b = fmaf(tail::unbf(q[2], false), x1[0], b), b = fmaf(tail::unbf(q[2], true), x1[1], b);
                    b = fmaf(tail::unbf(q[3], false), x1[2], b), b = fmaf(tail::unbf(q[3], true), x1[3], b);
                }
                const tail::U4 q = gp<const tail::U4>(a.out)[uint64_t(row) * 16u + seg];
                const G<const float> l = gp<const float>(a.low) + seg * 8u;
                UNROLL for (uint32_t k = 0; k < 4u; ++k) s = fmaf(tail::unbf(q[k], false), l[2u * k], s), s = fmaf(tail::unbf(q[k], true), l[2u * k + 1u], s);
            }
            UNROLL for (uint32_t d = 1u; d < 16u; d <<= 1) b += __shfl_xor(b, d), s += __shfl_xor(s, d);
            const float val = b + s;
            if (row != 0xffffffffu && (val > bv || (val == bv && row < bi))) bv = val, bi = row;
        }
    }
    UNROLL for (uint32_t d = 16u; d < 64u; d <<= 1) {
        const float ov = __shfl_xor(bv, d);
        const uint32_t oi = __shfl_xor(bi, d);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
    }
    if (!lane) { Best r; r.value = bv; r.id = bi == 0xffffffffu ? bi : bi + a.first; gp<Best>(a.part)[blockIdx.x] = r; }
}
