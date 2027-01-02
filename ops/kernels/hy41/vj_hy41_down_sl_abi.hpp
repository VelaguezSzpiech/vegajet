// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, lane decode3 (Race B): scalar-loaded pre-halved activations (gu_s64_sl -> down_sl).
// Bit-for-bit equal to vj_hy41_gu_s64 + vj_hy41_exp_row1 (VJ_HY_DOWN) and vj_hy41_down_x64.
// Weight layout is identical to pack_down_x64_expert (64-row coalesced tiles, zero extra weight bytes).
// Pre-halved activation buffer qa: 16 experts x 4 quarters x 576 B = 36,864 B (36 KB, 64B-aligned per quarter):
//   [+0..+255]   u32 xh[64]      (64 pairs = 128 cols, high FP16 pair)
//   [+256..+511] u32 xr[64]      (64 pairs = 128 cols, residual FP16 pair * 1024)
//   [+512..+543] f32 restore[8]  (8 terms of 16 cols: 1/65536 or 1.0)
//   [+544..+575] pad (32 B to 64B alignment)
// Per-tile sync counters padded to 64 B each (24 * 64 = 1536 B) to eliminate L2 atomic cache-line contention.
#pragma once
#include "ops/kernels/hy41/vj_hy41_gu_lut_abi.hpp"

namespace vegajet::hy41 {

constexpr uint32_t kGuLutSlAbi       = 0x4755534cu;        // "GUSL"
constexpr uint32_t kDownSlAbi        = 0x534c3634u;        // "SL64"
constexpr uint32_t kDownSlTiles      = 24u;
constexpr uint32_t kDownSlGroups     = 768u;
constexpr uint32_t kDownSlThreads    = 128u;
constexpr uint32_t kDownSlGroups384  = 384u;
constexpr uint32_t kDownSlThreads384 = 256u;
constexpr uint32_t kDownSlQuarterBytes = 576u;
constexpr uint32_t kDownSlQaBytes    = 16u * 4u * kDownSlQuarterBytes;   // 36,864 B (36 KB)
constexpr uint32_t kDownSlPartBytes  = kDownSlTiles * 32u * 64u * 4u;    // 196,608 B (192 KB)
constexpr uint32_t kDownSlSyncStride = 64u;                              // 1 cache line per tile
constexpr uint32_t kDownSlSyncBytes  = kDownSlTiles * kDownSlSyncStride; // 1,536 B (zero before step, zero after launch)

struct alignas(8) GuLutSlArgs {
    uint64_t w;       // packed Gate+Up expert weights, expert e at e * stride
    uint64_t ids;     // u32[16]
    uint64_t u;       // f32[1536]
    uint64_t part;    // f32[chunks][16][1024]
    uint64_t a;       // unused when VJ_GU_SL=1 (kept for layout compatibility with GuLutArgs)
    uint64_t sync;    // u32[128]
    uint32_t stride;
    float clamp;
    uint32_t experts_per_wg;
    uint32_t epoch;
    uint32_t abi;     // kGuLutSlAbi
    uint32_t pad;
    uint64_t wt;      // f32[16] routing weights
    uint64_t qa;      // pre-halved activation buffer (kDownSlQaBytes = 36,864 B)
};
static_assert(sizeof(GuLutSlArgs) == 88);

struct alignas(8) DownSlArgs {
    uint64_t w;       // packed experts at e * stride (pack_down_sl_expert)
    uint64_t ids;     // u32[16]
    uint64_t wt;      // unused by down_sl (already folded into qa by gu_s64_sl)
    uint64_t qa;      // pre-halved activations (kDownSlQaBytes = 36,864 B)
    uint64_t part;    // partial sums (kDownSlPartBytes = 196,608 B)
    uint64_t sync;    // 64B-padded per-tile counters (kDownSlSyncBytes = 1,536 B)
    uint64_t out;     // f32[1536]
    uint32_t stride;  // down_sl_stride(fmt)
    uint32_t abi;     // kDownSlAbi
};
static_assert(sizeof(DownSlArgs) == 64);

constexpr uint32_t down_sl_tile(uint32_t fmt) { return 64u * gu_lut_bb(fmt); }
constexpr uint32_t down_sl_stride(uint32_t fmt) { return 2u * kDownSlTiles * down_sl_tile(fmt); }

inline const char* down_sl_kernel(uint32_t fmt, bool g384 = false) {
    if (g384) return fmt == 23u ? "vj_hy41_down_sl384_23" : fmt == 21u ? "vj_hy41_down_sl384_21" : fmt == 18u ? "vj_hy41_down_sl384_18" : nullptr;
    return fmt == 23u ? "vj_hy41_down_sl_23" : fmt == 21u ? "vj_hy41_down_sl_21" : fmt == 18u ? "vj_hy41_down_sl_18" : nullptr;
}

inline const char* gu_s64_sl_kernel(uint32_t gf, uint32_t uf) {
    if (gf == 23u && uf == 23u) return "vj_hy41_gu_s64_sl_23";
    if (gf == 21u && uf == 21u) return "vj_hy41_gu_s64_sl_21";
    if (gf == 22u && uf == 22u) return "vj_hy41_gu_s64_sl_22";
    if (gf == 16u && uf == 16u) return "vj_hy41_gu_s64_sl_16";
    if (gf == 18u && uf == 18u) return "vj_hy41_gu_s64_sl_18";
    if (gf == 22u && uf == 18u) return "vj_hy41_gu_s64_sl_22_18";
    return nullptr;
}

#if !defined(__HIP__)
// Identical byte layout to pack_down_x64_expert (zero extra weight bytes).
inline void pack_down_sl_tile(uint8_t* dst, const uint8_t* raw, uint32_t row_stride, uint32_t fmt) {
    pack_gu_row64_tile(dst, raw, row_stride, fmt);
    if (fmt != 23u) return;
    for (uint32_t r = 0; r < 64u; ++r) for (uint32_t g = 0; g < 8u; ++g) for (uint32_t j = 0; j < 16u; ++j) {
        const uint8_t* p = raw + size_t(r) * row_stride + 8u + g * 16u + 2u * (j & 7u);
        const uint32_t s = j & 8u ? 4u : 0u;
        dst[512u + g * 1024u + (j >> 2) * 256u + r * 4u + (j & 3u)] = uint8_t(((p[0] >> s) & 15u) | ((p[1] >> s) & 15u) << 4);
    }
}

inline void pack_down_sl_expert(uint8_t* dst, const uint8_t* raw, uint32_t fmt) {
    const uint32_t bb = gu_lut_bb(fmt), tb = down_sl_tile(fmt);
    for (uint32_t b = 0; b < 2u; ++b) for (uint32_t t = 0; t < kDownSlTiles; ++t)
        pack_down_sl_tile(dst + size_t(b * kDownSlTiles + t) * tb, raw + (size_t(t) * 64u * 2u + b) * bb, 2u * bb, fmt);
}

template <class Need>
inline bool down_sl_spans(const DownSlArgs& a, uint32_t fmt, uint32_t experts, uint32_t gx, uint32_t block, bool g384, Need need) {
    const uint32_t want_gx = g384 ? kDownSlGroups384 : kDownSlGroups;
    const uint32_t want_bk = g384 ? kDownSlThreads384 : kDownSlThreads;
    return a.abi == kDownSlAbi && down_sl_kernel(fmt, g384) && a.stride == down_sl_stride(fmt) &&
           gx == want_gx && block == want_bk && !(a.sync % 64u) && !(a.qa % 64u) &&
           need(a.w, uint64_t(experts) * a.stride, "down_sl weights") &&
           need(a.ids, 64ull, "down_sl ids") &&
           need(a.qa, uint64_t(kDownSlQaBytes), "down_sl qa") &&
           need(a.part, uint64_t(kDownSlPartBytes), "down_sl part") &&
           need(a.sync, uint64_t(kDownSlSyncBytes), "down_sl sync") &&
           need(a.out, 1536ull * 4u, "down_sl out");
}

template <class Need>
inline bool gu_s64_sl_spans(const GuLutSlArgs& a, uint32_t gf, uint32_t uf, uint32_t experts, uint32_t gx, uint32_t block, Need need) {
    return a.abi == kGuLutSlAbi && gu_s64_sl_kernel(gf, uf) && a.stride == gu_lut_expert_stride(gf, uf) &&
           gx == 768u && block == 128u && !(a.qa % 64u) &&
           need(a.w, uint64_t(experts) * a.stride, "gu_s64_sl weights") &&
           need(a.ids, 64ull, "gu_s64_sl ids") &&
           need(a.u, 1536ull * 4u, "gu_s64_sl u") &&
           need(a.part, uint64_t(6u * 16u * 1024u * 4u), "gu_s64_sl part") &&
           need(a.sync, uint64_t(kGuLutSyncBytes), "gu_s64_sl sync") &&
           need(a.wt, 64ull, "gu_s64_sl wt") &&
           need(a.qa, uint64_t(kDownSlQaBytes), "gu_s64_sl qa");
}
#endif
}  // namespace vegajet::hy41
