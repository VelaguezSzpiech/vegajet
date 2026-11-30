// SPDX-License-Identifier: AGPL-3.0-only
// CPU micro-benchmark for the VJ-302 SuffixDecoding core: suffix-trie update cost ("Amdahl tax") and candidate
// tree extraction latency. No GPU, no model. Run:
//   ./build-lane/vj_suffix_bench [tokens] [extracts]
#include "core/suffix_governor.hpp"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using Clock = std::chrono::steady_clock;

namespace {

double ms_since(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

}  // namespace

int main(int argc, char** argv) {
    const size_t tokens = argc > 1 ? static_cast<size_t>(std::strtoull(argv[1], nullptr, 10)) : 200000;
    const size_t extracts = argc > 2 ? static_cast<size_t>(std::strtoull(argv[2], nullptr, 10)) : 5000;
    if (tokens < 64) {
        std::fprintf(stderr, "usage: vj_suffix_bench [tokens >= 64] [extracts]\n");
        return 2;
    }

    // Synthetic stream: a small vocabulary with a recurring 8-token scaffold inside otherwise random text, so the
    // tree has both high-frequency deterministic branches and many low-probability ones.
    std::mt19937 rng(2026);
    std::uniform_int_distribution<int32_t> dist(0, 511);
    std::vector<int32_t> stream;
    stream.reserve(tokens);
    const int32_t scaffold[8] = {11, 12, 13, 14, 15, 16, 17, 18};
    for (size_t i = 0; i < tokens; ++i) stream.push_back(i % 64 < 8 ? scaffold[i % 8] : dist(rng));

    vegajet::sfx::PoolLimits limits;
    limits.max_depth = 24;
    vegajet::sfx::SuffixPool pool(limits);
    const Clock::time_point total_start = Clock::now();
    for (int32_t t : stream) pool.push(t);
    const double update_ms = ms_since(total_start);
    const auto& stats = pool.stats();

    // Extraction uses the tail of the request history as the context, exactly like the engine loop does.
    vegajet::sfx::DraftLimits draft;
    draft.max_depth = 8;
    draft.max_spec_tokens = 16;
    draft.max_branch = 2;
    size_t nodes = 0, matches = 0;
    const Clock::time_point extract_start = Clock::now();
    for (size_t i = 0; i < extracts; ++i) {
        const size_t end = pool.request_history().size() - (i % 64);
        const std::vector<int32_t> context(pool.request_history().begin() + static_cast<std::ptrdiff_t>(end - 16),
                                           pool.request_history().begin() + static_cast<std::ptrdiff_t>(end));
        const auto tree = pool.draft_tree(vegajet::sfx::TreeSource::kPerRequest, context, draft);
        nodes += tree.nodes.size();
        matches += tree.match_length > 0 ? 1u : 0u;
    }
    const double extract_ms = ms_since(extract_start);

    // Global tree: same number of tokens through the bounded ring.
    vegajet::sfx::SuffixPool global(limits);
    const Clock::time_point global_start = Clock::now();
    for (int32_t t : stream) global.push_global(t);
    const double global_ms = ms_since(global_start);

    std::printf("[SUFFIX-BENCH] tokens=%zu extracts=%zu\n", tokens, extracts);
    std::printf("[SUFFIX-BENCH] request update: %.3f ms total, %.4f us/token, nodes=%llu build_us=%llu\n",
                update_ms, 1000.0 * update_ms / static_cast<double>(tokens),
                static_cast<unsigned long long>(stats.request_nodes),
                static_cast<unsigned long long>(stats.build_us));
    std::printf("[SUFFIX-BENCH] extract: %.3f ms total, %.3f us/draft, mean_nodes=%.1f match_rate=%.1f%%\n",
                extract_ms, 1000.0 * extract_ms / static_cast<double>(extracts),
                static_cast<double>(nodes) / static_cast<double>(extracts),
                100.0 * static_cast<double>(matches) / static_cast<double>(extracts));
    std::printf("[SUFFIX-BENCH] global update: %.3f ms total, %.4f us/token, nodes=%llu compactions=%llu\n",
                global_ms, 1000.0 * global_ms / static_cast<double>(tokens),
                static_cast<unsigned long long>(global.stats().global_nodes),
                static_cast<unsigned long long>(global.stats().global_compactions));
    return 0;
}
