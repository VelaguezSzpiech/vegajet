// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/sparse_indexer.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace vegajet::spine {

std::vector<CoarsePageEnvelope> build_coarse_envelopes(
    std::span<const float> keys,
    size_t num_tokens,
    size_t head_dim,
    size_t page_size,
    size_t kv_stride) {
    if (head_dim == 0 || page_size == 0 || kv_stride == 0) {
        throw std::invalid_argument("build_coarse_envelopes: zero dimension/page/stride");
    }
    if (keys.size() < num_tokens * head_dim) {
        throw std::invalid_argument("build_coarse_envelopes: keys buffer too small");
    }
    const size_t num_pages = (num_tokens + page_size - 1) / page_size;
    std::vector<CoarsePageEnvelope> pages;
    pages.reserve(num_pages);

    for (size_t p = 0; p < num_pages; ++p) {
        const size_t t_begin = p * page_size;
        const size_t t_end = std::min(num_tokens, t_begin + page_size);
        CoarsePageEnvelope env;
        env.page_id = static_cast<uint32_t>(p);
        env.k_min.assign(head_dim, std::numeric_limits<float>::infinity());
        env.k_max.assign(head_dim, -std::numeric_limits<float>::infinity());

        for (size_t t = t_begin; t < t_end; t += kv_stride) {
            const float* row = keys.data() + t * head_dim;
            for (size_t d = 0; d < head_dim; ++d) {
                env.k_min[d] = std::min(env.k_min[d], row[d]);
                env.k_max[d] = std::max(env.k_max[d], row[d]);
            }
        }
        // Always include the last token in the page so tail keys are never missed.
        if (t_end > t_begin) {
            const float* last_row = keys.data() + (t_end - 1) * head_dim;
            for (size_t d = 0; d < head_dim; ++d) {
                env.k_min[d] = std::min(env.k_min[d], last_row[d]);
                env.k_max[d] = std::max(env.k_max[d], last_row[d]);
            }
        }
        pages.push_back(std::move(env));
    }
    return pages;
}

float score_coarse_page(
    std::span<const float> query,
    const CoarsePageEnvelope& page) {
    if (query.size() != page.k_min.size() || query.size() != page.k_max.size()) {
        throw std::invalid_argument("score_coarse_page: query/page head_dim mismatch");
    }
    float acc = 0.0f;
    for (size_t d = 0; d < query.size(); ++d) {
        const float q = query[d];
        acc += std::max(q * page.k_min[d], q * page.k_max[d]);
    }
    return acc;
}

std::vector<uint32_t> select_top_coarse_pages(
    std::span<const float> query,
    std::span<const CoarsePageEnvelope> pages,
    size_t top_k) {
    std::vector<std::pair<float, uint32_t>> scored;
    scored.reserve(pages.size());
    for (const auto& p : pages) {
        scored.emplace_back(score_coarse_page(query, p), p.page_id);
    }
    const size_t k = std::min(top_k, scored.size());
    std::partial_sort(
        scored.begin(),
        scored.begin() + static_cast<std::ptrdiff_t>(k),
        scored.end(),
        [](const auto& a, const auto& b) {
            if (a.first != b.first) return a.first > b.first;
            return a.second < b.second;
        });
    std::vector<uint32_t> out;
    out.reserve(k);
    for (size_t i = 0; i < k; ++i) {
        out.push_back(scored[i].second);
    }
    return out;
}

}  // namespace vegajet::spine
