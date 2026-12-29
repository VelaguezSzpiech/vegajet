// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/reasoning.hpp"
#include <algorithm>
#include <stdexcept>
#include <utility>

namespace vegajet::spine {
namespace {
struct Tag { std::string_view open, close; };
constexpr Tag tags[] = {{"<think>", "</think>"}, {"[THINK]", "[/THINK]"},
                        {"<|thought|>", "</|thought|>"}};
}
ReasoningEffort parse_reasoning_effort(std::string_view s) {
    if (s == "off" || s == "none") return ReasoningEffort::kOff;
    if (s == "low") return ReasoningEffort::kLow;
    if (s == "medium") return ReasoningEffort::kMedium;
    if (s == "high") return ReasoningEffort::kHigh;
    if (s == "xhigh") return ReasoningEffort::kXHigh;
    throw std::invalid_argument("unknown reasoning effort");
}
int default_thinking_budget(ReasoningEffort effort, int max_output_tokens) {
    int budget = 0;
    switch (effort) {
        case ReasoningEffort::kOff: break;
        case ReasoningEffort::kLow: budget = 512; break;
        case ReasoningEffort::kMedium: budget = 2048; break;
        case ReasoningEffort::kHigh: budget = 6144; break;
        case ReasoningEffort::kXHigh: budget = 12288; break;
    }
    return std::clamp(max_output_tokens, 0, budget);
}
ReasoningParser::ReasoningParser(int max_thinking_tokens) : budget_(max_thinking_tokens) {
    if (budget_ < -1) throw std::invalid_argument("invalid thinking budget");
}
bool ReasoningParser::should_force_close() const noexcept {
    return !closing_.empty() && budget_ >= 0 && tokens_ >= static_cast<std::size_t>(budget_);
}
std::string ReasoningParser::force_close() {
    if (!should_force_close()) return {};
    // Complete a partially generated closing delimiter rather than duplicating it.
    std::string suffix(closing_.substr(pending_.size()));
    pending_.clear();
    closing_ = {};
    return suffix;
}
void ReasoningParser::emit_reasoning(ReasoningDelta& out) {
    if (origins_[0] != last_counted_) {
        if (should_force_close()) return;
        ++tokens_;
        last_counted_ = origins_[0];
    }
    out.reasoning_delta += pending_.front();
}
ReasoningDelta ReasoningParser::push(std::string_view token) {
    if (should_force_close()) throw std::logic_error("inject force_close before next token");
    ReasoningDelta out;
    ++sequence_;
    for (char ch : token) {
        origins_.at(pending_.size()) = sequence_;
        pending_ += ch;
        while (!pending_.empty()) {
            if (!closing_.empty()) {
                if (closing_.starts_with(pending_)) {
                    if (pending_ == closing_) {
                        closing_ = {};
                        pending_.clear();
                    }
                    break;
                }
                emit_reasoning(out);
            } else {
                bool prefix = false;
                for (auto tag : tags) {
                    if (!tag.open.starts_with(pending_)) continue;
                    prefix = true;
                    if (pending_ == tag.open) {
                        closing_ = tag.close;
                        pending_.clear();
                    }
                    break;
                }
                if (prefix) break;
                out.content_delta += pending_.front();
            }
            std::shift_left(origins_.begin(), origins_.begin() + pending_.size(), 1);
            pending_.erase(0, 1);
        }
    }
    return out;
}
ReasoningDelta ReasoningParser::finish() {
    ReasoningDelta out;
    if (closing_.empty()) out.content_delta = std::move(pending_);
    else while (!pending_.empty()) {
        emit_reasoning(out);
        std::shift_left(origins_.begin(), origins_.begin() + pending_.size(), 1);
        pending_.erase(0, 1);
    }
    pending_.clear();
    closing_ = {};
    return out;
}
} // namespace vegajet::spine
