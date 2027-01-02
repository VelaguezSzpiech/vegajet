// SPDX-License-Identifier: AGPL-3.0-only
// At a full-device fence the session state follows its physical home.
// Scratch, result slots, threshold mailboxes, expert lists and attention
// exchange stay with the transient launch row. Never move cache contents
// when merely compacting the launch list.
#pragma once
#include "stream.hpp"
#include "striped.hpp"

namespace vegajet::hy41::slots {
template<class RowSet>
class StreamState {
    std::array<std::vector<RowSet>,kCards> home_;
    uint32_t width_;
    static void state(RowSet& dst, const RowSet& src) {
        for (size_t l=0;l<kLayers;++l) {
            dst.b.window[l]=src.b.window[l];
            dst.b.sparse[l]=src.b.sparse[l];
            dst.b.raw[l]=src.b.raw[l];
            dst.b.keys[l]=src.b.keys[l];
            dst.b.screen[l]=src.b.screen[l];
            dst.far.packed[l]=src.far.packed[l];
        }
        dst.far.stage=src.far.stage;
    }
public:
    using Rows=std::vector<RowSet>[kCards];
    explicit StreamState(const Rows& rows,uint32_t width):width_(width) {
        if (width!=2 && width!=4) throw std::invalid_argument("invalid row count");
        for (uint32_t c=0;c<kCards;++c) {
            if (rows[c].size()<width) throw std::invalid_argument("missing physical rows");
            for (uint32_t m=0;m<width;++m) {
                const auto& q=rows[c][m];
                if (q.b.capacity!=SlotOwner::context || q.far.context!=SlotOwner::context ||
                    q.far.format!=far::kFar8) throw std::invalid_argument("invalid slot format");
                home_[c].push_back(q);
            }
        }
    }
    void bind(Rows& rows,const SlotOwner& owner) const {
        if (owner.capacity()!=width_ || !owner.width() || owner.width()>width_)
            throw std::invalid_argument("invalid decode width");
        for (uint32_t c=0;c<kCards;++c)
            for (uint32_t i=0;i<owner.width();++i)
                state(rows[c].at(i),home_[c].at(owner.slot(i)));
    }
    void restore(Rows& rows) const {
        for (uint32_t c=0;c<kCards;++c)
            for (uint32_t i=0;i<width_;++i) state(rows[c].at(i),home_[c][i]);
    }

    // Wipe a vacant home only. Include incomplete packed pools, draft
    // padding, future index rows, and the staging tile. Public packed
    // layers have a single writer. All other allocations are rank-local.
    std::vector<CopyKA> clear_plan(const NativeState& layout,uint32_t card,uint32_t slot) const {
        if (layout.context()!=SlotOwner::context || card>=kCards || slot>=width_)
            throw std::invalid_argument("invalid clear plan");
        const auto& q=home_[card][slot];
        std::map<std::string_view,uint32_t> next;
        std::vector<CopyKA> plan;
        uint64_t covered=0;
        for (auto span: layout.spans()) {
            uint32_t& l=next[span.kind];
            const auto select=[&](const uint64_t* addr) {
                while (l<kLayers && !addr[l]) ++l;
                if (l==kLayers) throw std::invalid_argument("missing native clear extent");
                return addr[l];
            };
            uint64_t va=0;
            if (span.kind=="window") va=select(q.b.window);
            else if (span.kind=="sparse") va=select(q.b.sparse);
            else if (span.kind=="raw") va=select(q.b.raw);
            else if (span.kind=="keys") va=select(q.b.keys);
            else if (span.kind=="screen") va=select(q.b.screen);
            else if (span.kind=="far packed") va=select(q.far.packed);
            else if (span.kind=="far stage" && !l) va=q.far.stage;
            if (!va || va%256 || !span.bytes || span.bytes%4 || va>UINT64_MAX-span.bytes)
                throw std::invalid_argument("unsafe clear extent");
            covered+=aligned(span.bytes);
            const bool local=width_!=4 || !slot || span.kind!="far packed" ||
                             card==LayerStripes::owner(slot,l);
            ++l;
            if (!local) continue;
            for (uint64_t at=0;at<span.bytes;) {
                const auto n=std::min<uint64_t>(4ull << 20,span.bytes-at);
                plan.push_back({va+at,0,n/4});
                at+=n;
            }
        }
        if (covered!=layout.bytes()) throw std::logic_error("incomplete clear plan");
        return plan;
    }
};
}  // namespace vegajet::hy41::slots
