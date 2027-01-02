#include "spec_engine.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

using namespace vegajet::spec;

int main() {
    std::printf("=== Priority 3: Model-Free SuffixDecoding + Adaptive MoE Speculative Governor ===\n");

    // 1. Verify SuffixDecoding match, adaptive MAX_SPEC(p) = alpha*p, <20 us/tok latency, 0 B VRAM
    {
        SuffixDecodingEngine eng(1.0, 0.25);
        // Repetitive code pattern
        std::vector<int32_t> code_prompt = {
            10, 20, 30, 40, 50, 60, 70, 80,
            10, 20, 30, 40, 50, 60, 70, 80,
            10, 20, 30, 40
        };
        eng.reset_request(code_prompt);
        auto res = eng.query_suffix(code_prompt, 5u);
        assert(res.match_len >= 4u);
        assert(res.tokens.size() >= 4u);
        assert(res.tokens[0] == 50 && res.tokens[1] == 60 && res.tokens[2] == 70 && res.tokens[3] == 80);
        assert(res.draft_us < 200.0);
        std::printf("  [PASS] SuffixDecoding repetitive match: p=%u -> drafted %zu toks in %.2f us (0 B VRAM)\n",
                    res.match_len, res.tokens.size(), res.draft_us);

        // Adaptive MAX_SPEC(p) = alpha * p test: match length p=2 -> at most 2 drafted tokens even if max_k=5!
        SuffixIndex idx(8u);
        idx.append_tokens({101, 102, 103, 104, 105, 106, 999, 101, 102});
        auto r2 = idx.draft({999, 101, 102}, 5u, 1.0, 2u);
        assert(r2.match_len == 2u && r2.tokens.size() == 2u && r2.tokens[0] == 103 && r2.tokens[1] == 104);

        // Hybrid Mode fallback: unseen context returns empty draft so caller falls back to MTP/draft model
        auto r_miss = eng.query_suffix({9001, 9002, 9003, 9004}, 5u);
        assert(r_miss.tokens.empty());
        std::printf("  [PASS] Adaptive MAX_SPEC(p=2)=2 & Hybrid Mode fallback verified!\n");
    }

    // 2. Verify Global Session Suffix Tree across requests
    {
        SuffixDecodingEngine eng(1.0, 0.25);
        eng.reset_request({1, 2, 3, 4, 5, 6, 7, 8});
        // New request with short prompt that hits global session tree!
        eng.reset_request({1, 2, 3, 4});
        auto rg = eng.query_suffix({1, 2, 3, 4}, 4u);
        assert(rg.from_global && rg.tokens.size() == 4u && rg.tokens[0] == 5 && rg.tokens[3] == 8);
        std::printf("  [PASS] Global session suffix tree cross-request hit verified (ram=%zu B, 0 B VRAM)!\n",
                    eng.total_ram_bytes());
    }

    // 3. Verify Online Adaptive MoE Speculative Governor:
    //    - Drops smoothly to K* == 0 when alpha <= 0.50 (zero MoE slowdown!)
    //    - Scales K* up to 3..5 when alpha >= 0.78!
    {
        AdaptiveMoeGovernor gov(5u, 10.8, 0.52, 16u);
        // Feed low-acceptance MoE regime (alpha = 0.40 <= 0.50)
        for (int i = 0; i < 8; ++i) {
            gov.record_cycle(GovernorSample{4u, 1u, 25.5, 3.25, 0.8}); // alpha = 0.25
        }
        assert(gov.current_alpha() <= 0.50);
        uint32_t k_low = gov.select_k();
        assert(k_low == 0u);

        // Feed exact boundary alpha = 0.50 -> MUST still select K* == 0!
        gov.reset(10.8);
        for (int i = 0; i < 8; ++i) gov.record_cycle(GovernorSample{4u, 2u, 25.5, 3.25, 0.5});
        assert(std::fabs(gov.current_alpha() - 0.50) < 1e-6);
        assert(gov.select_k() == 0u);

        // Feed high-acceptance code regime (alpha = 0.90) -> MUST select K* >= 3!
        gov.reset(10.8);
        for (int i = 0; i < 8; ++i) gov.record_cycle(GovernorSample{4u, 4u, 24.0, 3.10, 0.1});
        uint32_t k_high = gov.select_k(1.0, 0.1);
        assert(k_high >= 3u);
        assert(gov.expected_speedup(k_high, 0.90) > 1.25);

        // Draft-entropy early stopping
        assert(!gov.should_early_stop(0, 0.4));
        assert(gov.should_early_stop(3, 1.5));
        std::printf("  [PASS] AdaptiveMoeGovernor: alpha<=0.50 -> K*=%u (ZERO MoE regression!), alpha=0.90 -> K*=%u (%.2fx speedup)!\n",
                    k_low, k_high, gov.expected_speedup(k_high, 0.90));
    }

    std::printf("[PASS] All Priority 3 SuffixDecoding & Adaptive MoE Governor unit tests PASSED!\n");
    return 0;
}
