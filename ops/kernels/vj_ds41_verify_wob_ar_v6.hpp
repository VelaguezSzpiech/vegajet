// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ_DS41_VERIFY_AR_V6=1 (opt-in, default OFF): verify wo_b + attention BAR0 AllReduce in ONE dispatch.
//
// Replaces the adjacent pair
//     vj_verify_dense_v5_m{4,6,12}_w4a4   (192 threads, 24 rows / WG, 214 WGs, writes FP32 partial [M][D])
//     vj_ds41_verify_ar_post_v5[_opt]  (40 tiles x 256 threads: partial -> FP16 wire -> publish/wait -> HC)
// by vj_ds41_verify_wob_ar_v6_m{4,6,12}: 40 WGs x 1024 threads, one WG per 128-column BAR0 tile.
//
//   * Dense phase: the v5 W4A4 arithmetic (vjsol::stage / vjdensev3::consume / octet DPP
//     reduction). A row's FP32 value depends only on (row, lane, slice), never on which WG owns the
//     row, so 128 rows x 8 lanes per WG reproduce the 24-row v5 tiles bit-for-bit.
//   * Push phase: the WG owns its whole AR tile, so each token row leaves as 16 lanes x uint4
//     (256 B contiguous FP16 burst) straight from LDS to all three peers' COH-WC receive banks.
//     Wire layout and FP16 rounding are v5::push()'s ([bank][source][token][column]).
//   * AR + HC epilogue: v5_publish_wait (leader-only vmcnt(0) + system fence, wrap-safe epoch,
//     fail-closed timeout, buffer_wbinvl1_vol acquire) and v5::finish_opt_t with the fused WG stride.
//   * The FP32 partial is still written (same stores as dense_v5) so the memory image is identical.
// Still exactly 40 BAR0 tiles and one flag publish per tile; no atomics, no cross-WG wait.
#include "ops/kernels/vj_ds41_verify_ar_post_v5.hpp"
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include <cstddef>

namespace vjwar6 {
namespace sp = vjds41split;
namespace b = vjds41batch;
namespace v5 = sp::v5;
inline constexpr uint32_t kRows = b::kTile, kTiles = b::kTiles, kThreads = 8u * kRows, kMaxM = 12u;
inline constexpr const char* kObject = "vj_ds41_verify_wob_ar_v6.hsaco";
inline constexpr const char* kSymbols[] = {"vj_ds41_verify_wob_ar_v6_m4", "vj_ds41_verify_wob_ar_v6_m6",
                                          "vj_ds41_verify_wob_ar_v6_m12"};
namespace narrow {
inline constexpr uint32_t kMaxM = 6u;
inline constexpr const char* symbol(uint32_t M) {
    return M >= 2u && M <= 4u ? kSymbols[0] : M > 4u && M <= kMaxM ? kSymbols[1] : nullptr;
}
} // namespace narrow
inline constexpr const char* kM1Object = "vj_ds41_verify_wob_ar_v6_m1.hsaco";
inline constexpr const char* kM1Symbol = "vj_ds41_verify_wob_ar_v6_m1";
inline constexpr const char* symbol(uint32_t M) {
    if (M == 1) return kM1Symbol;
    if (M <= narrow::kMaxM) return narrow::symbol(M);
    return M <= kMaxM ? kSymbols[2] : nullptr;
}
inline constexpr uint32_t kW4A4 = vjdensev3::kW4A4;
// The dense phase runs only whole 32-block (1024-column) v5 W4A4 slices (wo_b K = 3072 / 2048 per rank);
// any other K is declined on the host and keeps the unchanged dense_v5 + ar_post_v5 pair.
inline constexpr uint32_t kSliceBlocks = 32u;
static_assert(kRows == 128u && kTiles == 40u && kThreads == 1024u && kTiles * kRows == b::kDim);
// One pass of push and HC tasks; the last wave stages the mix.
static_assert(kMaxM <= sp::kArV5MaxM && kMaxM * v5::pushes <= kThreads &&
              kMaxM * v5::quads <= kThreads && kMaxM * 4 <= 64);

// ArArgs first: the template-cache Bar0 epoch patch (offsetof(ArArgs, epoch) == 120) stays valid.
struct Args {
    sp::ArArgs ar;
    vjsol::DualArgs d;
};
inline constexpr uint32_t kKernargBytes = 232;
static_assert(sizeof(Args) == kKernargBytes && alignof(Args) == 8 && offsetof(Args, ar) == 0 &&
              offsetof(Args, d) == sizeof(sp::ArArgs) && offsetof(sp::ArArgs, epoch) == 120);

// Uniform (kernarg-only) launch predicate, shared by the host fusion pass and the device entry.
VJ_FHD bool supported(const Args& a, uint32_t max_m, bool raw = false) {
    const auto& r = a.ar;
    const auto& d = a.d;
    if (max_m > narrow::kMaxM && r.M <= narrow::kMaxM) return false;
    const uint32_t blocks = d.cols / 32u;
    return r.M >= (max_m == 1u ? 1u : 2u) && r.M <= max_m && max_m <= kMaxM && d.M == r.M && !r.write_out &&
           d.format == kW4A4 && d.rows_a == b::kDim && d.rows_b == 0u &&
           d.cols && d.cols <= vjdensev3::kMaxCols && (d.cols & 31u) == 0u && blocks % kSliceBlocks == 0u && d.w_a && d.ws_a && d.x &&
           (raw ? (d.M == max_m && max_m <= 3 && d.flags == vjdensev3::kFuseQ && !d.xs &&
                   !((d.x | d.x_tok_bytes) & 15u) && d.x_tok_bytes >= 4u * d.cols && d.x_tok_bytes <= 0x40000000u)
                : (!d.flags && d.xs)) &&
           d.y_a == r.partial && d.y_a_tok_bytes == b::kDim * 4u && r.partial && r.rx &&
           ((r.partial | r.rx | r.hc) & 15u) == 0u && r.peer_rx[0] && r.peer_rx[1] && r.peer_rx[2] &&
           ((r.peer_rx[0] | r.peer_rx[1] | r.peer_rx[2]) & 15u) == 0u;
}

// Push lane `task` (< M * 16) of `tile`: token m = task / 16, columns [8 * (task % 16), +8) of the tile,
// read from the WG's FP32 tile image y[m * kRows + col]. Byte-identical to v5::push() reading the same
// values from the FP32 partial (same element<8> offset, pack() rounding and wire index).
VJ_FHD void push_rows(const sp::ArArgs& a, uint32_t tile, uint32_t task, const float* y) {
    const uint32_t elem = v5::element<8>(tile, task);
    const uint32_t m = task / v5::pushes, c = (task % v5::pushes) * 8u;
    const float* src = y + m * kRows + c;
    const v5::F4 lo{src[0], src[1], src[2], src[3]};
    const v5::F4 hi{src[4], src[5], src[6], src[7]};
    const v5::U4 payload = v5::pack(lo, hi);
    const uint32_t index = v5::wire(a.M, a.epoch, a.me, elem) / 8u;
#if defined(__HIPCC__)
    #pragma unroll
#endif
    for (uint32_t r = 0; r < b::kTp; ++r) {
        auto dst = vjg<v5::U4>(a.peer_rx[r]) + index;
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_nontemporal_store(payload, dst);
#else
        memcpy(dst, &payload, sizeof payload);
#endif
    }
}
} // namespace vjwar6
