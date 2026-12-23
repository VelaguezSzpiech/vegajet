// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace vegajet::vmflow { struct Flow; }
namespace vegajet::vmplan { struct TokenPlan; }

namespace vegajet::vmengine::ds41rows {
// vj_ds41_head writes the winning id at out_next and its logit at out_next+52.
// Rescore and generic batch_argmax instead write adjacent (id, logit) pairs.
constexpr uint32_t stride(bool plain) { return plain ? 64u : 8u; }
constexpr uint32_t score_offset(bool plain) { return plain ? 52u : 4u; }
constexpr uint64_t row(uint64_t batch, uint64_t offset, uint32_t capacity,
                       uint32_t m, uint64_t bytes) {
    return batch + offset * capacity + uint64_t(m) * bytes;
}
// A qualified dataflow value has one offset, even when it is updated in place.
// Never reuse scalar offsets directly: one segment can finish m=0 before
// starting m=1. Compact mode shares layer-local scratch at equal stride,
// except for standalone score buffers ordered by a full layer boundary.
struct Span {
    uint64_t scalar, bytes, offset;
};
constexpr size_t kExternal = SIZE_MAX;  // host uploads and exported taps, not launch operands
struct Layout {
    uint64_t bytes_per_token = 0;
    std::vector<std::vector<Span>> launches;
    std::vector<Span> external;

    const Span* find(size_t launch, uint64_t p) const {
        if (launch != kExternal && launch >= launches.size()) return nullptr;
        const auto& spans = launch == kExternal ? external : launches[launch];
        const Span* found = nullptr;
        for (const auto& s : spans) {
            if (p < s.scalar || p - s.scalar >= s.bytes) continue;
            if (found && found->offset != s.offset) return nullptr; // ambiguous scalar binding
            found = &s;
        }
        return found;
    }
};
Layout make_layout(const vmflow::Flow& flow, uint64_t scalar, size_t launches, uint64_t align,
                   std::string_view hidden_export = {}, const vmplan::TokenPlan* compact_plan = nullptr);

struct CircularWrite {
    uint64_t base = 0, undo = 0;
    uint32_t slots = 0, bytes = 0;
    uint64_t live(uint32_t pos) const { return base + uint64_t(pos % slots) * bytes; }
    uint64_t saved(uint32_t m) const { return undo + uint64_t(m) * bytes; }
    bool overwrites(uint32_t pos) const { return pos >= slots; }
};
}  // namespace vegajet::vmengine::ds41rows
