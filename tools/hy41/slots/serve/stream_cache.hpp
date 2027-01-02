// SPDX-License-Identifier: AGPL-3.0-only
// At dispatch, a clear has the exact coverage of a frozen physical home,
// including every padding tile. Mapped layers have a single owner. No reg-
// ular copy acquires write access to another rank's persistent packed BO.
#pragma once
#include "tools/hy41/slots/stream_state.hpp"

namespace vegajet::hy41::slots {
inline bool mapped_clear(const LayerStripes* stripes, uint32_t card, uint32_t slot, const CopyKA& op) {
    constexpr uint64_t block=4ull<<20;
    if (card>=kCards || slot>=(stripes ? 4u : 2u) || op.src || !op.words || op.words>block/4 ||
        !op.dst || op.dst%256 || op.dst>UINT64_MAX-4*op.words)
        throw std::invalid_argument("invalid private clear");
    if (!stripes) return false;
    for (uint32_t m=1;m<4;++m)
        for (uint32_t l=0;l<kLayers;++l) if (is_sparse(l)) {
            const auto base=stripes->home(m,l);
            const auto bytes=LayerStripes::layer_bytes;
            if (op.dst>=base+bytes || op.dst+op.words*4<=base) continue;
            if (m!=slot || LayerStripes::owner(m,l)!=card || op.dst<base ||
                (op.dst-base)%block || op.words*4!=std::min(block,bytes-(op.dst-base)))
                throw std::invalid_argument("wrong mapped clear ownership or coverage");
            return true;
        }
    return false;
}

template<class RowSet>
class StreamCache {
    const RawBatch& storage_;
    const LayerStripes* stripes_;
    StreamState<RowSet> state_;
    using Rows=typename StreamState<RowSet>::Rows;
    Rows& rows_;
    std::array<bool,4> dirty_{};
    std::array<RowTicket,4> bound_{};
    uint32_t active_=0;
public:
    StreamCache(const RawBatch& storage,const LayerStripes* stripes,Rows& rows,uint32_t width):
        storage_(storage),stripes_(stripes),state_(rows,width),rows_(rows) {
        if (width!=(stripes_ ? 4u : 2u) || storage_.layout.context()!=SlotOwner::context ||
            storage_.capacity()!=width || storage_.width())
            throw std::invalid_argument("incompatible private storage");
    }

    // row_set can be rebound only at an idle fence. The source lists carry
    // persistent pointers. Rebuild them after any owner change, including
    // swaps at constant width. An unchanged map keeps its validated lists.
    bool bind(const SlotOwner& owner,const Lease& action) {
        if (action.task!=Task::decode || action.count!=owner.width())
            throw std::logic_error("invalid private decode lease");
        for (uint32_t m=0;m<action.count;++m)
            if (action.rows[m]!=owner.ticket(owner.slot(m)) || !dirty_.at(owner.slot(m)))
                throw std::logic_error("uninitialized private cache");
        const bool changed=active_!=action.count || bound_!=action.rows;
        bound_=action.rows;
        active_=action.count;
        state_.bind(rows_,owner);
        return changed;
    }
    void restore() const { state_.restore(rows_); }

    // The host initializes every allocation once. On reuse erase all
    // persistent KV and scratch histories before touching a new request.
    template<class Emit,class Finish>
    void prepare(const SlotOwner& owner,const Lease& action,uint32_t slot,Emit emit,Finish finish) {
        owner.check_destination(action,slot);
        if (!dirty_.at(slot)) { dirty_[slot]=true; return; }
        for (uint32_t c=0;c<kCards;++c) {
            const auto plan=state_.clear_plan(storage_.layout,c,slot);
            for (const auto& op:plan) emit(c,op,mapped_clear(stripes_,c,slot,op));
            finish(c);
        }
    }
    template<class Emit,class Finish>
    void copy(const SlotOwner& owner,const Lease& action,Emit emit,Finish finish) {
        const uint32_t slot=action.target;
        const auto src=action.rows[0].slot;
        const uint32_t n=owner.request(src).cached();
        owner.check_destination(action,slot);
        if (!slot || !dirty_.at(0) || !dirty_.at(slot) || n<=kTopPositions || n>=SlotOwner::context)
            throw std::logic_error("invalid private snapshot request");
        for (uint32_t c=0;c<kCards;++c) {
            const auto& from=rows_[c].at(0);
            const auto& to=rows_[c].at(slot);
            std::vector<CopyKA> plan;
            storage_.snapshot_rows(slot,c,n,from.b,from.far,to.b,to.far,
                                   [&](CopyKA op){ plan.push_back(op); });
            if (stripes_) {
                const auto sealed=stripes_->checked_copies(c,slot,n,plan);
                for (const auto& part:sealed) emit(c,part.ka,part.packed);
            } else for (const auto& op:plan) emit(c,op,false);
            finish(c);
        }
    }
};
}  // namespace vegajet::hy41::slots
