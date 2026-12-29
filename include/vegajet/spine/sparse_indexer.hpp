// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vegajet::spine {

// Channel-wise [k_min, k_max] envelope for one coarse KV page (Quest 2-stage 1M indexer).
struct CoarsePageEnvelope {
    uint32_t page_id = 0;
    std::vector<float> k_min;   // length = head_dim
    std::vector<float> k_max;   // length = head_dim
};

// Build coarse envelopes from flat K matrix [num_tokens, head_dim] with StrideKV support.
std::vector<CoarsePageEnvelope> build_coarse_envelopes(
    std::span<const float> keys,
    size_t num_tokens,
    size_t head_dim,
    size_t page_size = 64,
    size_t kv_stride = 2);

// Upper-bound Quest page score: sum_d max(q_d * k_min_d, q_d * k_max_d).
float score_coarse_page(
    std::span<const float> query,
    const CoarsePageEnvelope& page);

// Stage 1 coarse selection: returns top_k page_ids sorted by descending upper-bound score.
std::vector<uint32_t> select_top_coarse_pages(
    std::span<const float> query,
    std::span<const CoarsePageEnvelope> pages,
    size_t top_k);

}  // namespace vegajet::spine
