// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/planner.hpp"
#include <algorithm>
#include <cctype>
#include <sstream>

namespace vegajet::planning {
using status::Error;
using status::ErrorCode;
std::optional<ModelBudget> catalog_model(const std::string& key) {
    struct Entry { const char* key; ModelBudget model; };
    static const Entry entries[] = {
        {"ornith-122b", {"Ornith-122B (A10B hybrid)", 122, 10, 48, 256, 8, .93, 24, 99}},
        {"qwen3-235b-a22b", {"Qwen3-235B-A22B", 235, 22, 94, 128, 8, .94, 188, 99}},
        {"deepseek-v3-671b", {"DeepSeek-V3 671B-A37B", 671, 37, 61, 256, 8, .96, 70, 99}},
        {"glm-4.5-air", {"GLM-4.5-Air 106B-A12B", 106, 12, 46, 128, 8, .90, 184, 99}},
        {"gpt-oss-120b", {"gpt-oss-120b", 117, 5.1, 36, 128, 4, .95, 72, 4.25}},
        {"qwen3-30b-a3b", {"Qwen3-30B-A3B", 30, 3.3, 48, 128, 8, .90, 96, 99}},
        {"llama-3.3-70b", {"Llama-3.3-70B (dense)", 70, 70, 80, 0, 0, 0, 320, 99}},
        {"qwen3-32b", {"Qwen3-32B (dense)", 32, 32, 64, 0, 0, 0, 256, 99}}
    };
    for (const auto& e : entries) if (key == e.key) return e.model;
    return std::nullopt;
}

Error inventory(const std::string& spec, HwProfile& out) {
    struct Card { const char* key; uint64_t gb; double bw; uint32_t cu; const char* isa; };
    static const Card cards[] = {
        {"mi50-32", 32, 790, 60, "gfx906"}, {"mi50-16", 16, 790, 60, "gfx906"},
        {"mi60", 32, 810, 64, "gfx906"}, {"pro-vii", 16, 780, 60, "gfx906"},
        {"radeon-vii", 16, 780, 60, "gfx906"}, {"mi100", 32, 1000, 120, "gfx908"},
        {"mi25", 16, 380, 64, "gfx900"}
    };
    HwProfile candidate;
    candidate.source = "estimated";
    auto invalid = [] { return Error{ErrorCode::InvalidInput, "Expected known SKU[:positive count], at most eight cards."}; };
    if (spec.empty() || spec.back() == ',') return invalid();
    std::istringstream input(spec);
    std::string part;
    while (std::getline(input, part, ',')) {
        const auto colon = part.find(':');
        std::string key = part.substr(0, colon);
        const auto first = key.find_first_not_of(" \t\r\n");
        if (first == std::string::npos) return invalid();
        key = key.substr(first, key.find_last_not_of(" \t\r\n") - first + 1);
        std::transform(key.begin(), key.end(), key.begin(), [](unsigned char c) { return std::tolower(c); });
        const Card* selected = nullptr;
        for (const auto& c : cards) if (key == c.key) selected = &c;
        if (!selected) return invalid();
        size_t count = 1;
        if (colon != std::string::npos && colon + 1 < part.size()) {
            count = 0;
            for (size_t i = colon + 1; i < part.size(); ++i) {
                if (part[i] < '0' || part[i] > '9') return invalid();
                count = count * 10 + static_cast<size_t>(part[i] - '0');
                if (count > hw::kMaxGpus) return invalid();
            }
        }
        if (!count || candidate.size() + count > hw::kMaxGpus) return invalid();
        if (!candidate.gpus.empty() && candidate.arch != selected->isa)
            return {ErrorCode::Unsupported, "Mixed ISA tensor parallelism is unsupported; use separate pipeline stages (not implemented)."};
        candidate.arch = selected->isa;
        for (size_t i = 0; i < count; ++i) {
            hw::Gpu g;
            g.index = static_cast<uint32_t>(candidate.size());
            g.id = key + ":" + std::to_string(g.index);
            g.vram_bytes = selected->gb * 1000000000ull;
            g.bw_gbs = selected->bw;
            g.cu = selected->cu;
            candidate.gpus.push_back(g);
        }
    }
    if (candidate.gpus.empty()) return invalid();
    out = std::move(candidate); // transactional: errors leave caller's profile unchanged
    return {};
}
} // namespace vegajet::planning
