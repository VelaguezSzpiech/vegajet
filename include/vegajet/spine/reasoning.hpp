// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstddef>
#include <string>
#include <string_view>
#include <array>

namespace vegajet::spine {
enum class ReasoningEffort { kOff, kLow, kMedium, kHigh, kXHigh };
ReasoningEffort parse_reasoning_effort(std::string_view s);
int default_thinking_budget(ReasoningEffort effort, int max_output_tokens);

struct ReasoningDelta {
    std::string reasoning_delta;
    std::string content_delta;
};

class ReasoningParser {
public:
    explicit ReasoningParser(int max_thinking_tokens = -1);
    // Feed one decoded token per push for exact token budgeting. Tags are excluded.
    ReasoningDelta push(std::string_view token);
    ReasoningDelta finish();
    std::size_t thinking_tokens() const noexcept { return tokens_; }
    bool should_force_close() const noexcept;
    // Inject this return value into model context, not into client content.
    std::string force_close();
private:
    int budget_;
    std::size_t tokens_ = 0;
    // Token provenance for ambiguous delimiter prefixes, longest tag first.
    std::array<std::size_t, sizeof("</|thought|>")> origins_{};
    std::size_t sequence_ = 0;
    std::size_t last_counted_ = 0;
    void emit_reasoning(ReasoningDelta& out);
    std::string pending_;
    std::string_view closing_;
};
} // namespace vegajet::spine
