// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/loop_guard.hpp"
#include "core/server.hpp"

namespace vegajet::sampling {

// A masked period with one '#' per cycle is determined by the literal
// separator between two digit runs. Require ascending counters as well as
// identical separators; don't flag arbitrary numeric data or indexed code.
class EnumerationGuard {
    std::string gap_, period_;
    unsigned value_ = 0, last_ = 0, count_ = 0;
    bool digits_ = false;
public:
    bool append(std::string_view piece) {
        for (char c : piece) {
            if (c >= '0' && c <= '9') {
                if (!digits_) { value_ = 0; digits_ = true; }
                if (value_ < 100000000) value_ = value_ * 10 + unsigned(c - '0');
                continue;
            }
            // Wait for the end of the run (including across token splits).
            if (digits_) {
                digits_ = false;
                const bool next = count_ && last_ + 1 == value_ && value_ < 100000000;
                count_ = !next ? 1 : gap_ == period_ ? count_ + 1 : 2;
                last_ = value_;
                period_ = gap_;
                gap_.clear();
                if (count_ >= 12) return true;
            }
            if (gap_.size() == 256 || std::string_view("[]{}();=_").find(c) != std::string_view::npos) {
                count_ = 0;
                gap_.clear();
            } else gap_ += c;
        }
        return false;
    }
};

struct CommittedLoopGuard {
    LoopGuard exact;
    EnumerationGuard masked;
    bool active = false, detected = false;

    // Preview only the reachable verify prefix, before undo/hidden-row
    // selection. Never advance the real guard on a rejected or unsent row.
    template<class Decode>
    size_t clip(const int32_t* ids, size_t n, Decode decode) {
        auto shadow = masked;
        std::string prefix;
        for (size_t i = 0; i + 1 < n; ++i) {
            const auto piece = decode(ids[i]);
            prefix += piece;
            if (shadow.append(piece) || exact.try_append(prefix, true)) return i + 1;
        }
        return n;
    }
};

// Decorate only the committed output boundary. Keep the triggering token intact.
template<class Generate>
serve::GenerateResult generate_with_loop_guard(bool ds41, float penalty,
                                               const serve::TokenSink& sink, Generate generate,
                                               CommittedLoopGuard* shared = nullptr) {
    if (penalty != 0 || !ds41 || !LoopGuard::enabled()) return generate(sink);
    CommittedLoopGuard local;
    auto& guard = shared ? *shared : local;
    guard.active = true;
    const serve::TokenSink committed = [&](std::string_view piece) -> serve::SinkResult {
        if (guard.detected) return false;
        const auto sent = sink ? sink(piece) : serve::SinkResult(true);
        if (sent.client_gone()) return sent;
        guard.detected = guard.exact.try_append(piece) || guard.masked.append(piece);
        return sent && !guard.detected;
    };
    auto result = generate(committed);
    if (guard.detected && result.finish != serve::FinishReason::Error && result.finish != serve::FinishReason::Cancelled)
        result.finish = serve::FinishReason::LoopDetected;
    return result;
}

} // namespace vegajet::sampling
