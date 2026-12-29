// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/q4/q4_abi.hpp"

namespace vegajet::q4 {
// Three planes of row metadata followed by packed IQ4_NL embeddings.
constexpr uint32_t kDraftSlots = 96;
constexpr uint32_t kDraftHeader = 3u * kDraftSlots * sizeof(uint32_t);
constexpr uint32_t kDraftIQBytes = (kD / 32u) * 18u;
struct DraftUploadKA {
    uint64_t host, embedding;
    uint64_t ids, positions, rows;
    uint32_t M, iq4; // format tag 1, same packet layout as the screened kernel
};
} // namespace vegajet::q4
