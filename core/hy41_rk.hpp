// SPDX-License-Identifier: AGPL-3.0-only
// k token rows in one launch ("rk"): the small launches of a pass for several rows. The bodies are those of the one-row kernels, included, not copied; grid: x = rows,
// y = the groups of the one-row launch. Arguments: those of row 0 and, for each address that a token row has for itself, the bytes from one row to the next.
// Why: launches do not overlap on our queue, so k launches of one group cost k times one, k groups in one launch cost one.
// Only the screen of the head is a kernel of its own: it reads the int8 weights once for all rows (grid as in the one-row launch).
#pragma once
#include <stdint.h>
#include <type_traits>
#include "core/hy41_ffn_abi.hpp"
#include "core/hy41_step_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_head_abi.hpp"
namespace vegajet::hy41 {
// Bit w: the 64-bit word w is an address that differs between rows. Everything else is equal in all rows, or the launch is not merged.
constexpr uint64_t rk_bit(size_t byte) { return 1ull << (byte / 8u); }
template <class KA> constexpr uint64_t kRkMoves = 0;
template <> inline constexpr uint64_t kRkMoves<HcSiteKA> = rk_bit(0) | rk_bit(8) | rk_bit(16) | rk_bit(24) | rk_bit(32) | rk_bit(40) | rk_bit(offsetof(HcSiteKA, partial)) | rk_bit(offsetof(HcSiteKA, streams)) |
    rk_bit(offsetof(HcSiteKA, post)) | rk_bit(offsetof(HcSiteKA, out));
template <> inline constexpr uint64_t kRkMoves<SiteKA> = kRkMoves<HcSiteKA> | rk_bit(offsetof(SiteKA, sync));
template <> inline constexpr uint64_t kRkMoves<EngramKA> = rk_bit(offsetof(EngramKA, rows)) | rk_bit(offsetof(EngramKA, rn)) | rk_bit(offsetof(EngramKA, kv)) | rk_bit(offsetof(EngramKA, streams));
template <> inline constexpr uint64_t kRkMoves<ActKA> = 7u;
template <> inline constexpr uint64_t kRkMoves<BeginKA> = 3u;
template <> inline constexpr uint64_t kRkMoves<ArgmaxKA> = 3u;
template <> inline constexpr uint64_t kRkMoves<CopyKA> = 3u;
template <> inline constexpr uint64_t kRkMoves<HeadArgs> = rk_bit(offsetof(HeadArgs, x)) | rk_bit(offsetof(HeadArgs, hi)) | rk_bit(offsetof(HeadArgs, thr));
constexpr uint32_t kRkHeadX = 0u, kRkHeadHi = 1u, kRkHeadThr = 2u;           // their places in step
constexpr uint32_t rk_count(uint64_t m) { uint32_t n = 0; for (; m; m &= m - 1u) ++n; return n; }
template <class KA> struct RkKA { KA a; uint32_t step[rk_count(kRkMoves<KA>)]; uint32_t rows; };
static_assert(sizeof(RkKA<SiteKA>) <= 256);
template <class KA> HY41_HD inline KA rk_row(const RkKA<KA>& k, uint32_t r) {
    static_assert(sizeof(KA) % 8u == 0u && alignof(KA) == 8u);
    KA a = k.a;
    uint64_t* w = reinterpret_cast<uint64_t*>(&a);
    uint32_t s = 0;
#ifdef __clang__
#pragma unroll
#endif
    for (uint32_t i = 0; i < sizeof(KA) / 8u; ++i) if (kRkMoves<KA> >> i & 1u) w[i] += uint64_t(k.step[s++]) * r;
    return a;
}
// From the arguments of rows 0 and 1. False: a distance that does not fit. The caller compares rk_row with every row.
template <class KA> inline bool rk_make(const KA& a, const KA& b, RkKA<KA>& r) {
    const uint64_t *x = reinterpret_cast<const uint64_t*>(&a), *y = reinterpret_cast<const uint64_t*>(&b);
    uint32_t s = 0;
    r.a = a;
    for (uint32_t i = 0; i < sizeof(KA) / 8u; ++i) if (kRkMoves<KA> >> i & 1u) {
        if (y[i] - x[i] > UINT32_MAX) return false;
        r.step[s++] = uint32_t(y[i] - x[i]);
    }
    return true;
}
}  // namespace vegajet::hy41
