// SPDX-License-Identifier: AGPL-3.0-only
// Host-side state for the optional HY41 target-only case batch. One global
// verification row per independent case, one private replicated KV per row.
#pragma once
#include "native_state.hpp"

#include <bit>
#include <cmath>
#include <charconv>
#include <set>
#include <span>
#include <string>

namespace vegajet::hy41::slots {
inline uint32_t raw_number(const std::string& value) {
    uint32_t n = 0;
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), n);
    if (error != std::errc{} || end != value.data() + value.size() || !n || n > kMaxContext)
        throw std::invalid_argument("invalid case or context length");
    return n;
}
inline uint32_t raw_width(const std::string& value) {
    if (value.size() != 1 || value[0] < '1' || value[0] > '4')
        throw std::invalid_argument("independent raw width must be 1..4");
    return unsigned(value[0] - '0');
}

struct SlotResult {
    uint32_t first;
    std::vector<uint32_t> ids;
    std::vector<uint64_t> logits;
};

class RawBatch {
    uint32_t reserve_, round_ = 0, prompt_steps_ = 0;
    std::vector<SlotResult> rows_;
public:
    const NativeState layout;

    template<typename Cases>
    RawBatch(uint32_t count, uint32_t context, uint32_t format, const Cases& cases):
            reserve_(0), layout(context) {
        if (!count || count > std::min(kSiteRowsMax, far::kRowsMax) || count != cases.size() ||
            context % 128 || format != format_for(context))
            throw std::invalid_argument("width, context, or native cache format");
        std::set<std::string> seen;
        for (const auto& c : cases) {
            if (c.name.empty() || c.name.size() > 96 ||
                c.name.find_first_not_of("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-")
                    != std::string::npos ||
                !seen.insert(c.name).second || c.nudge || c.trace || !c.at.empty() ||
                c.tokens.size() > context || !valid_length(c.tokens.size(), c.gen, context) ||
                !std::ranges::all_of(c.tokens, [](uint32_t t) { return t < kVocab; }))
                throw std::invalid_argument("case name, trace, token, or context limit");
            const auto length = uint32_t(c.tokens.size());
            // Short prompts pass through the native row path together. Deep
            // prompts use Prompt::read and replay their final target row.
            const uint32_t prefix = length > kTopPositions ? 0u : length - 1u;
            if (rows_.empty()) reserve_ = c.gen, prompt_steps_ = prefix;
            else if (c.gen != reserve_ || prefix != prompt_steps_ ||
                (length > kTopPositions) != (rows_.front().first > kTopPositions))
                throw std::invalid_argument("need equal output budgets and compatible prompt paths");
            auto& row = rows_.emplace_back(SlotResult{length, c.tokens, {}});
            row.ids.reserve(length + c.gen);
            row.logits.reserve(size_t(c.gen) * kCards);
        }
    }

    bool prefill() const { return rows_.front().first > kTopPositions; }
    uint32_t width() const { return uint32_t(rows_.size()); }
    uint32_t outputs() const { return reserve_; }
    uint32_t epoch() const { return round_; }
    uint32_t prompt_steps() const { return prompt_steps_; }
    bool done() const { return epoch() == reserve_ + prompt_steps_; }
    const SlotResult& result(uint32_t m) const { return rows_.at(m); }
    uint32_t pos(uint32_t m) const {
        if (done()) throw std::logic_error("completed batch");
        const auto& row = rows_.at(m);
        return (prefill() ? row.first - 1 : 0) + round_;
    }
    int64_t previous(uint32_t m, uint32_t delta) const {
        if (!delta || delta > 2) throw std::invalid_argument("Engram lag");
        const auto p = pos(m);
        return p < delta ? -1 : int64_t(rows_.at(m).ids.at(p - delta));
    }
    std::vector<uint32_t> inputs() const {
        std::vector<uint32_t> v;
        for (uint32_t m = 0; m < width(); ++m) v.push_back(rows_[m].ids.at(pos(m)));
        return v;
    }

    // Only the engine's successful all-rank completion fence may call this.
    // Validate the entire round before advancing a single session.
    template<typename Row>
    void commit(uint32_t expected, std::span<const Row> results) {
        if (done() || expected != round_ || results.size() != width())
            throw std::invalid_argument("stale or incomplete independent batch");
        for (const auto& q : results) {
            uint32_t winner = 0;
            for (uint32_t c = 0; c < kCards; ++c) {
                const auto part = vocab_range(c);
                if (q.id[c] < part.begin || q.id[c] - part.begin >= part.count ||
                    !std::isfinite(q.v[c])) throw std::runtime_error("invalid rank result");
                if (q.v[c] > q.v[winner]) winner = c;
            }
            if (q.best != q.id[winner]) throw std::runtime_error("target winner mismatch");
        }
        if (round_ >= prompt_steps_) {
            for (uint32_t m = 0; m < width(); ++m) {
                const auto& q = results[m];
                rows_[m].ids.push_back(q.best);
                for (uint32_t c = 0; c < kCards; ++c)
                    rows_[m].logits.push_back(std::bit_cast<uint32_t>(q.v[c]) | (uint64_t(q.id[c]) << 32));
            }
        }
        ++round_;
    }

    void charge(Room& room) const {
        for (uint32_t c = 0; c < kCards; ++c)
            room.add(c, "private raw slot caches", layout.bytes() * (width() - 1u));
    }

    // Allocate each buffer separately so the native bounds checker keeps
    // exact extents and the GPU's zero-fill pass keeps its normal grid sizes.
    template<typename Get>
    void bind(StepBuffers& b, far::Buffers& f, Get get) const {
        uint64_t base = 0;
        for (auto s : layout.spans()) {
            const auto addr = get(s.kind.data(), s.bytes);
            if (!base) base = addr;
            if (!addr || base > UINT64_MAX - layout.bytes() || addr != base + s.offset)
                throw std::runtime_error("unexpected allocation gap or invalid private address");
        }
        layout.bind(b, f, base, layout.bytes());
    }

    // The pinned Prompt writes slot zero. At an idle TP3 fence, stage its
    // completed state to a fresh slot on the same rank before the next prompt.
    // Keep native packing and ownership. Never copy a tensor across ranks.
    template<typename Copy>
    void snapshot(uint32_t m, uint32_t card, const StepBuffers& src, const far::Buffers& far_src,
                  const StepBuffers& dst, const far::Buffers& far_dst, Copy copy) const {
        if (!prefill() || !m || m >= width() || round_ || card >= kCards ||
            src.capacity != layout.context() || dst.capacity != layout.context() ||
            far_src.context != layout.context() || far_dst.context != layout.context() ||
            far_src.format != format_for(layout.context()) || far_dst.format != far_src.format)
            throw std::invalid_argument("unexpected private prefill copy");
        const auto rows = rows_[m].first;
        std::map<std::string_view, uint32_t> next;
        std::vector<CopyKA> plan;
        if (!layout.walk(rows, card, [&](NativeSpan span) {
            const auto addresses = [&](const uint64_t* from, const uint64_t* to) {
                auto& l = next[span.kind];
                while (l < kLayers && !from[l] && !to[l]) ++l;
                if (l == kLayers || !from[l] || !to[l] || from[l] % 256 || to[l] % 256 ||
                    span.bytes % 4 || std::max(from[l], to[l]) > UINT64_MAX - span.bytes ||
                    std::max(from[l], to[l]) - std::min(from[l], to[l]) < span.bytes)
                    return false;
                for (uint64_t at = 0; at < span.bytes; ) {
                    const auto n = std::min<uint64_t>(4ull << 20, span.bytes - at);
                    plan.push_back({to[l] + at, from[l] + at, n / 4});
                    at += n;
                }
                ++l;
                return true;
            };
            if (span.kind == "window") return addresses(src.window, dst.window);
            if (span.kind == "sparse") return addresses(src.sparse, dst.sparse);
            if (span.kind == "raw") return addresses(src.raw, dst.raw);
            if (span.kind == "keys") return addresses(src.keys, dst.keys);
            if (span.kind == "screen") return addresses(src.screen, dst.screen);
            if (span.kind == "far packed") return addresses(far_src.packed, far_dst.packed);
            return false;
        })) throw std::invalid_argument("inconsistent native prefill buffers");
        for (const auto& op : plan) copy(op);
    }
};

// A slot's only row has local index zero. Exchange state belongs to the
// global row, so pre-offset all three inboxes before calling far::patch.
inline void separate_inbox(far::Buffers& f, uint32_t row) {
    if (row >= far::kRowsMax) throw std::invalid_argument("global row");
    for (auto q : f.inbox)
        if (!q || q > UINT64_MAX - far::kInboxBytes) throw std::invalid_argument("inbox range");
    for (auto& q : f.inbox) q += far::box(row, 0, 0);
}
}  // namespace vegajet::hy41::slots
