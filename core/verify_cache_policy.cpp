// SPDX-License-Identifier: AGPL-3.0-only
// Per-expert verify cache policy: hit counting over the batch's predicted routing plus the shared override.
#include "core/verify_cache_policy.hpp"

#include <algorithm>

namespace vegajet::spec {

uint8_t VerifyCachePolicy::at(uint32_t layer, uint32_t expert) const {
    if (layer >= flags.size() || expert >= flags[layer].size()) return kVerifyCacheUnused;
    return flags[layer][expert];
}

bool verify_cache_policy(const std::vector<spec_cascade::Routing>& predicted,
                         const std::vector<std::vector<uint16_t>>& shared, uint32_t n_layers,
                         uint32_t n_experts, VerifyCachePolicy* out, std::string* err) {
    const auto fail = [err](const std::string& why) {
        if (err) *err = why;
        return false;
    };
    if (!out) return fail("verify_cache_policy needs an output");
    if (n_layers == 0 || n_experts == 0) return fail("verify cache policy needs n_layers > 0 and n_experts > 0");
    if (!shared.empty() && shared.size() != n_layers) return fail("shared must hold one id list per layer");
    for (uint32_t l = 0; l < shared.size(); ++l)
        for (uint16_t e : shared[l])
            if (e >= n_experts)
                return fail("shared expert id " + std::to_string(e) + " is outside n_experts " +
                            std::to_string(n_experts));
    for (size_t i = 0; i < predicted.size(); ++i) {
        if (predicted[i].size() != n_layers)
            return fail("verify token " + std::to_string(i) + " routing has " +
                        std::to_string(predicted[i].size()) + " layers, expected " + std::to_string(n_layers));
        for (uint32_t l = 0; l < n_layers; ++l)
            for (uint16_t e : predicted[i][l])
                if (e >= n_experts)
                    return fail("verify token " + std::to_string(i) + " layer " + std::to_string(l) +
                                " routes expert " + std::to_string(e) + " outside n_experts " +
                                std::to_string(n_experts));
    }

    const size_t cells = size_t(n_layers) * size_t(n_experts);
    // Saturating hit count (only 0, 1, >= 2 matter) and a per-token epoch so a duplicated id inside one
    // token counts once, exactly as expert_union_dedup counts occurrences.
    std::vector<uint8_t> hits(cells, 0);
    std::vector<uint32_t> epoch(cells, 0);
    for (size_t i = 0; i < predicted.size(); ++i) {
        const uint32_t stamp = uint32_t(i) + 1;
        for (uint32_t l = 0; l < n_layers; ++l) {
            const size_t base = size_t(l) * n_experts;
            for (uint16_t e : predicted[i][l]) {
                if (epoch[base + e] == stamp) continue;
                epoch[base + e] = stamp;
                if (hits[base + e] < 2) ++hits[base + e];
            }
        }
    }

    out->n_layers = n_layers;
    out->n_experts = n_experts;
    out->flags.assign(n_layers, std::vector<uint8_t>(n_experts, kVerifyCacheUnused));
    out->used = out->kept = out->streamed = 0;
    for (uint32_t l = 0; l < n_layers; ++l) {
        const size_t base = size_t(l) * n_experts;
        const std::vector<uint16_t>* keep_list = shared.empty() ? nullptr : &shared[l];
        for (uint32_t e = 0; e < n_experts; ++e) {
            const uint8_t h = hits[base + e];
            if (h == 0) continue;  // not loaded by this batch: 0xFF, nothing to hint
            const bool is_shared =
                keep_list && std::find(keep_list->begin(), keep_list->end(), uint16_t(e)) != keep_list->end();
            const uint8_t flag = (is_shared || h >= 2) ? kVerifyCacheKeep : kVerifyCacheStream;
            out->flags[l][e] = flag;
            ++out->used;
            if (flag == kVerifyCacheKeep)
                ++out->kept;
            else
                ++out->streamed;
        }
    }
    return true;
}

}  // namespace vegajet::spec
