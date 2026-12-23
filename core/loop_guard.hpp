// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <string_view>
#include <vector>

namespace vegajet::sampling {

// Feed generated UTF-8 token pieces, not the prompt. A rejected piece leaves
// history (including any incomplete character) untouched: redraw before the
// sink or KV commit. A fresh instance belongs to each generation.
class LoopGuard {
public:
    static constexpr size_t interval = 256, max_period = 6000, horizon = 5 * max_period;
    static bool enabled() {
        const char* v = std::getenv("VJ_LOOP_GUARD");
        return v && std::string_view(v) == "1";
    }

    // Returns the shortest matching period, or zero on commit. Preserve the
    // original bytes of each character, without case folding or normalization.
    size_t try_append(std::string_view piece, bool preview = false) {
        // One capacity check per piece, not per character. used_ and utf_
        // are published only on success, so redraw needs no undo pass.
        if (piece.size() > text_.size() - used_) {
            const size_t capacity = std::max(2 * horizon + interval, used_ + piece.size());
            text_.resize(capacity);
            tags_.resize(capacity);
        }
        size_t n = used_;
        auto state = utf_;
        for (unsigned char byte : piece) {
            if (state.remaining) {
                state.value = (state.value << 8) | byte;
                --state.remaining;
            } else {
                state.value = byte;
                if (byte >= 0xc2) state.remaining = byte <= 0xdf ? 1 : byte <= 0xef ? 2 : byte <= 0xf4 ? 3 : 0;
            }
            if (state.remaining) continue;
            text_[n] = state.value;
            // Overflow forgets all but the last 64 characters (every
            // matching overlap is >=160). Verify all tag hits exactly.
            state.tag = (state.tag << 1) ^ (uint64_t(state.value) * 0x9e3779b97f4a7c15ULL);
            tags_[n++] = static_cast<unsigned char>(state.tag >> 56);
            if (n % interval == 0) {
                if (const auto p = period(n)) return p;
            }
        }
        if (preview) return 0;  // as on rejection, publish neither cursor nor UTF state
        // Drop whole intervals only, keeping the check phase unchanged.
        if (n >= 2 * horizon) {
            const size_t drop = (n - horizon) / interval * interval;
            n -= drop;
            std::memmove(text_.data(), text_.data() + drop, n * sizeof(uint32_t));
            std::memmove(tags_.data(), tags_.data() + drop, n);
        }
        used_ = n;
        utf_ = state;
        return 0;
    }

private:
    size_t used_ = 0;
    size_t period(size_t n) {
        const auto* end = tags_.data() + n - 1;
        const auto* cursor = end - std::min(max_period, n / 5);
        size_t best = 0, candidates = 0;
        while (cursor < end) {
            const auto* hit = static_cast<const unsigned char*>(std::memchr(cursor, *end, end - cursor));
            if (!hit) break;
            // Bound pathological collisions and repeated near-matches.
            if (++candidates > 96) return exact_period(n);
            const size_t p = end - hit;
            const size_t len = std::max<size_t>(5 * p, 200) - p;
            const auto* tail = text_.data() + n - len;
            if (text_[n - 1 - p] == text_[n - 1] && !std::memcmp(tail, tail - p, len * sizeof(uint32_t))) best = p;
            cursor = hit + 1;
        }
        return best;
    }

    // Z-function over the reversed suffix: z[p] is the exact common suffix
    // length with a copy shifted by p. No hashes, no quadratic near-matches.
    size_t exact_period(size_t used) {
        const size_t n = std::min(horizon, used);
        const auto tail = std::make_reverse_iterator(text_.begin() + used);
        z_.resize(std::min(max_period, n / 5) + 1);
        for (size_t p = 1, lo = 0, hi = 0; p < z_.size(); ++p) {
            size_t len = p < hi ? std::min(hi - p, z_[p - lo]) : 0;
            while (p + len < n && tail[len] == tail[p + len]) ++len;
            if (len + p >= std::max<size_t>(5 * p, 200)) return p;
            if (p + len > hi) { lo = p; hi = p + len; }
            z_[p] = len;
        }
        return 0;
    }
    struct { uint32_t value = 0, remaining = 0; uint64_t tag = 0; } utf_;
    std::vector<unsigned char> tags_;
    std::vector<uint32_t> text_;
    std::vector<size_t> z_;
};

} // namespace vegajet::sampling
