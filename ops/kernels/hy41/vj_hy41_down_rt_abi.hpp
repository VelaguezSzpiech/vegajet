// SPDX-License-Identifier: AGPL-3.0-only
// Expert down for k = 1..4 rows with the weights in tiles of 64 output rows (order of downsl: pack_down_sl_expert), switch @downrt. Same inputs, outputs and bits as
// vj_hy41_down_rows_*. Arguments: DownRowsKA with abi = kDownRtAbi and
//   part  f32[24 tiles][64 row * 16 + slot][2 blocks][64], scratch (half of kDrPart)
//   done  u32, one a tile, 64 bytes apart, 64-byte aligned; zero before the first launch, every launch leaves zeros. Nobody waits for them.
#pragma once
#include "ops/kernels/hy41/vj_hy41_down_rows_abi.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kDownRtAbi = 0x44525431u, kDownRtGroups = 60u, kDownRtWaves = 12u, kDownRtTiles = 24u, kDownRtThreads = 64u * kDownRtWaves;     // "DRT1"
constexpr uint64_t kDownRtPart = uint64_t(kDownRtTiles) * 64u * 2u * 256u, kDownRtDone = kDownRtTiles * 64u;
constexpr uint32_t down_rt_tile(uint32_t fmt) { return 64u * (fmt == 23u ? 136u : fmt == 21u ? 110u : fmt == 18u ? 98u : 0u); }
constexpr uint32_t down_rt_stride(uint32_t fmt) { return 2u * kDownRtTiles * down_rt_tile(fmt); }
inline const char* down_rt_kernel(uint32_t fmt) { return fmt == 23u ? "vj_hy41_down_rt_23" : fmt == 21u ? "vj_hy41_down_rt_21" : fmt == 18u ? "vj_hy41_down_rt_18" : nullptr; }
#if !defined(__HIP__)
template <class Need> inline bool down_rt_spans(const DownRowsKA& a, uint32_t fmt, uint32_t experts, uint32_t gx, uint32_t block, Need need) {
    return a.abi == kDownRtAbi && down_rt_kernel(fmt) && a.stride == down_rt_stride(fmt) && gx == kDownRtGroups && block == kDownRtThreads && a.rows && a.rows <= kDrMaxRows &&
           a.y_step >= kDownUnits && !(a.done % 64u) && need(a.w, uint64_t(experts) * a.stride) && need(a.list, sizeof(DownList)) && need(a.x, kDrX) && need(a.boost, kDrBoost) &&
           need(a.part, kDownRtPart) && need(a.done, kDownRtDone) && need(a.out, (uint64_t(a.rows - 1u) * a.y_step + kDownUnits) * 4u);
}
#endif
}  // namespace vegajet::hy41
