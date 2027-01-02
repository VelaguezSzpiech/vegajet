// SPDX-License-Identifier: AGPL-3.0-only
// Shapes for the opt-in serving experiments. A prompt row is a request from a
// consumer, not an inference from batch size: verify and API reads need every row.
#pragma once
#include <cstdint>
#include <cstring>
#include "ops/kernels/q4/q4_abi.hpp"
namespace vegajet::q4 {
inline bool transfer_enabled(const char* value) { return value && std::strcmp(value, "1") == 0; }
// Programmatic request. Ordinary servers and environment variables cannot
// enable these experiments; only the fixed synthetic trial requests an arm.
struct TransferArm { bool head = false, pair = false, conv = false; };
inline bool parse_transfer_arm(const char* name, TransferArm& a) {
    a = {};
    if (!name) return false;
    if (!std::strcmp(name, "base") || !std::strcmp(name, "restore")) return true;
    if (!std::strcmp(name, "head")) a.head = true;
    else if (!std::strcmp(name, "pair")) a.pair = true;
    else if (!std::strcmp(name, "prefill-conv")) a.conv = true;
    else if (!std::strcmp(name, "both")) a = {true, true, false};
    else if (!std::strcmp(name, "all")) a = {true, true, true};
    else return false;
    return true;
}
enum class HeadRead { all, prompt_chunk, final_prompt };
constexpr bool tiled_prefill_eligible(bool enabled, HeadRead wanted, bool verify, bool pending, bool forensic,
                                      uint32_t sequences, uint32_t rows) {
    return enabled && wanted != HeadRead::all && !verify && !pending && !forensic &&
           sequences == 1u && rows >= 8u && rows <= 128u;
}
// The tiled kernel derives each row's ring slot from the chunk origin, so
// a discontinuous position list must use the general kernel. Check wrap too.
inline bool contiguous_prompt(const uint32_t* positions, uint32_t rows) {
    if (!rows || uint64_t(positions[0]) + rows - 1u > UINT32_MAX) return false;
    for (uint32_t i = 1; i < rows; ++i) if (positions[i] != positions[0] + i) return false;
    return true;
}
struct HeadSlice {
    uint32_t first, rows;
    constexpr uint64_t quant_offset() const { return uint64_t(first) * kD; }
    constexpr uint64_t scales_offset() const { return uint64_t(first) * (kD / 32u) * sizeof(float); }
    constexpr uint64_t sums_offset() const { return uint64_t(first) * (kD / 32u) * sizeof(int32_t); }
};
constexpr HeadSlice prompt_readout(uint32_t rows, uint32_t sequences, HeadRead wanted, bool enabled,
                                   bool logits, bool verify, bool need_all) {
    return wanted == HeadRead::final_prompt && enabled && logits && !verify && !need_all && sequences == 1 && rows > 1
        ? HeadSlice{rows - 1u, 1u} : HeadSlice{0u, rows};
}
constexpr bool pair_index_eligible(bool loaded, bool single_path, uint32_t qfmt, uint32_t kfmt,
                                   uint32_t qrows, uint32_t krows, uint32_t qcols, uint32_t kcols) {
    return loaded && single_path && qfmt == kWFmtBF16 && kfmt == kWFmtBF16 && qrows == 512 && krows == 128 && qcols == kD && kcols == kD;
}
}  // namespace vegajet::q4
