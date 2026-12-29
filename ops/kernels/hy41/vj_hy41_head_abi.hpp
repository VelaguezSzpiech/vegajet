// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash: best token without reading the whole output matrix ("head screen"): layout, arguments, bounds, CPU reference.
//
// L[r] = the FP32 sum of w[r] (BF16) and x in the order of head_logit(). Wanted: the largest L, ties to the lower row. Every row has an
// int8 copy q[r] with one scale s[r]. For every r, with n = 3072 and |.| the Euclidean norm:
//   |L[r] - A[r]| <= (|w - s q| + g (|w| + |s q|)) |x| =: E[r] |x|,   A[r] = FP32 sum of q and x, times s; g covers the rounding of both
// (Cauchy-Schwarz; g = 4 n 2^-24 is more than twice the worst case of n + 12 roundings, the rest pays for the FP32 steps of the bound).
// T = max (A - E |x|) is a lower bound of the best L, so a row with A + E |x| < T cannot be the best one, nor tie with it. The rows that
// are left are computed from their BF16 weights with the same arithmetic, so token and logit are bit for bit those of the full pass.
//
// Screen layout, tiles of 64 rows, kHeadTile bytes: int8 q[48 records][4 steps][64 lanes][16], then f32 s[64], f32 E[64].
#pragma once
#include <stdint.h>
#if defined(__HIP__) || defined(__CUDACC__)
#define VJ_HEAD_FN __host__ __device__ __forceinline__
#else
#define VJ_HEAD_FN inline
#endif

namespace vegajet::hy41 {
constexpr uint32_t kHeadAbi = 0x48533132u, kHeadCols = 3072u, kHeadRecs = 48u, kHeadRec = 4096u;
constexpr uint32_t kHeadTile = kHeadRecs * kHeadRec + 512u;
// thr: one float maximum lower bound per tile. hi becomes the masked logits in place.
// k outside 1..64 or sampling beyond raw top-k: dispatch the ordinary BF16 head instead.
struct alignas(8) HeadArgs {
    uint64_t q, w, x, hi, thr;  // screen, BF16 rows as in the file, f32 x[3072], f32 hi[rows up to a multiple of 64]
    uint32_t rows, first;             // rows of this card and their first token
    uint32_t k, abi;
    uint32_t groups, pad;             // groups of the second launch
};
static_assert(sizeof(HeadArgs) == 64);
VJ_HEAD_FN uint32_t head_tiles(uint32_t rows) { return (rows + 63u) / 64u; }
// Order-preserving key of a float (unsigned compare).
VJ_HEAD_FN uint32_t head_key(uint32_t f) { return f >> 31 ? ~f : f | 0x80000000u; }
VJ_HEAD_FN uint32_t head_unkey(uint32_t k) { return k >> 31 ? k & 0x7fffffffu : ~k; }
constexpr float kHeadNormUp = 1.0005f;  // FP32 |x| is rounded up by this
}  // namespace vegajet::hy41

#if !defined(__HIP__)
#include <algorithm>
#include <cmath>
#include <cstring>
namespace vegajet::hy41 {
inline float bf16_f(uint16_t b) { const uint32_t u = uint32_t(b) << 16; float f; std::memcpy(&f, &u, 4); return f; }
// One tile from up to 64 BF16 rows; missing rows get E = -inf, so that they are never chosen and never raise the threshold.
inline bool head_pack_tile(uint8_t* dst, const uint16_t* w, uint32_t rows) {
    std::memset(dst, 0, kHeadTile);
    float* s = reinterpret_cast<float*>(dst + kHeadRecs * kHeadRec);
    for (uint32_t r = 0; r < 64u; ++r) {
        s[64u + r] = -INFINITY;
        if (r >= rows) { s[r] = 0.f; continue; }
        const uint16_t* a = w + size_t(r) * kHeadCols;
        float m = 0.f;
        for (uint32_t c = 0; c < kHeadCols; ++c) {
            const float v = bf16_f(a[c]);
            if (!std::isfinite(v) || std::fabs(v) > 1024.f || (v && std::fabs(v) < 1.e-15f)) return false;
            m = std::max(m, std::fabs(v));
        }
        const float sc = m > 0.f ? m / 127.f : 1.f;
        double e = 0, n = 0, k = 0;
        for (uint32_t c = 0; c < kHeadCols; ++c) {
            const float v = bf16_f(a[c]);
            const int q = std::clamp(int(std::lrint(v / sc)), -127, 127);
            dst[c / 64u * kHeadRec + (c % 64u / 16u) * 1024u + r * 16u + c % 16u] = uint8_t(q);
            const double d = double(v) - double(sc) * q;
            e += d * d, n += double(v) * v, k += double(sc) * q * double(sc) * q;
        }
        const double g = 4. * kHeadCols * std::ldexp(1., -24);
        s[r] = sc;
        s[64u + r] = std::nextafter(float((std::sqrt(e) + g * (std::sqrt(n) + std::sqrt(k))) * 1.0001), INFINITY);
    }
    return true;
}
// Reference of h1: 12 sequential chunks, each reduced like simd::sum16.
inline float head_logit(const uint16_t* w, const float* x) {
    float out = 0;
    for (unsigned b = 0; b < kHeadCols; b += 256) {
        float v[16]{};
        for (unsigned l = 0; l < 16; ++l)
            for (unsigned p : {0u, 128u})
                for (unsigned c = b + p + l*8; c < b + p + l*8 + 8; ++c)
                    v[l] = std::fmaf(bf16_f(w[c]), x[c], v[l]);
        for (unsigned d = 1; d < 16; d *= 2)
            for (unsigned l = 0; l < 16; l += 2*d) v[l] += v[l+d];
        out += v[0];
    }
    return out;
}
// Every address of both launches: screen, rows, hi. Sizes in bytes.
inline bool head_prove(const HeadArgs& a, uint64_t qb, uint64_t wb, uint64_t hb, uint64_t tb, uint64_t xb) {
    const uint64_t t = head_tiles(a.rows);
    return a.abi == kHeadAbi && a.rows && a.rows <= 120832 && a.groups && a.groups <= t &&
           a.k && a.k <= 64 && tb >= 4*t && xb >= kHeadCols*4 && a.q && a.w && a.x && a.hi && a.thr && t * kHeadTile <= qb && uint64_t(a.rows) * kHeadCols * 2u <= wb && t * 256u <= hb &&
           !(a.q & 255u) && !(a.w & 15u) && !(a.x & 63u) && !(a.hi & 63u) && !(a.thr & 3u);
}
}  // namespace vegajet::hy41
#endif
