// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ_DS41_VERIFY_FLAT_FUSE=1 (opt-in, default 0): high-occupancy flat replacements for the
// M-independent verify kernels (pmc pre6/hc6, macro chain, micro RMS). Symbol names, kernarg
// ABIs and bit-exact reduction orders are unchanged; only work-group geometry / prefetch
// scheduling changes. Host-only header (safe to include from device TUs, where the env helper
// is simply never called).
#include <cstdlib>
#include <cstring>
#include <stdint.h>

namespace vjflat {
inline constexpr const char* objects[] = {"vj_ds41_verify_flat_hc.hsaco", "vj_ds41_verify_flat_chain.hsaco",
                                          "vj_ds41_verify_flat_rms.hsaco"};
inline constexpr const char* pre6 = "vj_verify_pmc_pre6_flat";
inline constexpr const char* hc6 = "vj_verify_pmc_hc6_flat";
inline constexpr const char* chain = "vj_verify_macro_chain_flat";
inline constexpr const char* rms = "vj_ds41_micro_rms_flat";
// Flat HC geometry: one WG per (row, token) dot row (24), one x2 WG per token, one collapse
// WG per token -> 26 WGs x M tokens = 416 waves at M=4 / 624 waves at M=6 (256-thread WGs).
inline constexpr uint32_t hc_blocks = 26u, hc_dots = 24u, hc_x2 = 24u, hc_collapse = 25u;
inline constexpr uint32_t hc_arrivals = 25u; // 24 row dots + 1 x2
inline constexpr uint32_t hc_grid_y(uint32_t m) { return m; }
// Flat micro-RMS: 32 WGs per (row, token) instead of 8 (>=128 WGs at M=4, >=192 at M=6).
inline constexpr uint32_t rms_groups = 32u;
inline bool on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_FLAT_FUSE");
    return v && !std::strcmp(v, "1");
}
} // namespace vjflat
