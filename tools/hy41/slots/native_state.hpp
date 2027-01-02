// SPDX-License-Identifier: AGPL-3.0-only
// Allocation and rebinding for replicated native HY41 state. Scratch, weights
// and exchange mailboxes stay in the original row set. No GPU calls here.
#pragma once
#include "pages.hpp"
#include "core/hy41_rows_step.hpp"

#include <limits>
#include <string_view>

namespace vegajet::hy41::slots {
struct NativeSpan {
    std::string_view kind;
    uint64_t offset, bytes;
};

class NativeState {
    uint32_t context_;
    uint64_t extent_ = 0;
    std::vector<NativeSpan> spans_;
    StepBuffers state_{};
    far::Buffers far_state_{};
    static constexpr uint64_t bias = 256;  // leave address zero as the unbound sentinel
public:
    explicit NativeState(uint32_t context): context_(context) {
        const Geometry g(context);
        const auto place = [&](const char* name, uint64_t bytes) -> uint64_t {
            if (!RowAlloc::shared(name)) return 0;
            const auto offset = extent_;
            spans_.push_back({name, offset, bytes});
            extent_ += aligned(bytes);
            return offset + bias;
        };
        state_ = alloc_step(place, context_, kLayers, false, true);
        far_state_ = far::alloc(place, context_, format_for(context_), kLayers);
        if (extent_ != uint64_t(g.state)) throw std::logic_error("HY41 private allocation drift");
    }
    const auto& spans() const { return spans_; }
    uint64_t bytes() const { return extent_; }
    uint32_t context() const { return context_; }

    // Only the original replicated KV layout may be bound to the existing
    // kernels. A striped allocation is shorter and must never be treated as one.
    void bind(StepBuffers& b, far::Buffers& f, uint64_t base, uint64_t allocated) const {
        if (!base || base % 256 || allocated < extent_ || base > UINT64_MAX - extent_ ||
            b.capacity != context_ || f.context != context_ || f.format != format_for(context_))
            throw std::invalid_argument("private arena or context mismatch");
        const auto addr = [&](uint64_t va) { return va ? base + (va - bias) : 0; };
        for (size_t layer = 0; layer < kLayers; ++layer) {
            b.window[layer] = addr(state_.window[layer]);
            b.sparse[layer] = addr(state_.sparse[layer]);
            b.raw[layer] = addr(state_.raw[layer]);
            b.keys[layer] = addr(state_.keys[layer]);
            b.screen[layer] = addr(state_.screen[layer]);
            f.packed[layer] = addr(far_state_.packed[layer]);
        }
        f.stage = addr(far_state_.stage);
    }
    uint64_t reserve(const Alloc& get) const {
        const auto base = get("HY41 slot state", extent_);
        if (!base || base % 256 || base > UINT64_MAX - extent_)
            throw std::runtime_error("invalid slot allocation");
        return base;
    }

    // Compact native image at a completed step fence. Preserve the whole
    // window/raw rings, near tiles and current partial packed pool. Only
    // completed index keys exist. The final partial pool must never contribute
    // an index key until its fourth position has been accepted.
    template<typename Visit>
    bool walk(uint32_t rows, uint32_t rank, Visit visit) const {
        if (!rows || rows > context_ || rank >= kCards) return false;
        const uint32_t pools = rows / kPool;
        const uint32_t mirrored = std::min(pools, kMirroredPools);
        const uint32_t owned = mirrored + (pools - mirrored + kCards - rank - 1) / kCards;
        for (auto span : spans_) {
            // Cold prefill zeros 2048 near rows including padding. The extra three tiles are draft scratch.
            if (span.kind == "sparse") span.bytes = uint64_t(kTopPositions) * kCacheRowBytes;
            if (span.kind == "keys") span.bytes = uint64_t(owned) * kIdxDim * kIndexKeyBytes;
            if (span.kind == "screen") span.bytes = uint64_t(owned) * kScreenBytes;
            if (span.kind == "far packed") span.bytes = far::packed_bytes(rows, format_for(context_));
            // The input stage is temporary and contains no committed history.
            if (span.kind == "far stage") continue;
            if (span.bytes && !visit(span)) return false;
        }
        return true;
    }

    // DMA-sized chunks with absolute arena offsets. These are scoped to this
    // layout, never imported from a file or from another session.
    template<typename Visit>
    bool chunks(uint32_t rows, uint32_t rank, Visit visit) const {
        constexpr uint64_t block = 4ull << 20;
        return walk(rows, rank, [&](NativeSpan span) {
            while (span.bytes) {
                const auto n = std::min(span.bytes, block);
                if (!visit(NativeSpan{span.kind, span.offset, n})) return false;
                span.offset += n;
                span.bytes -= n;
            }
            return true;
        });
    }
};
}  // namespace vegajet::hy41::slots
