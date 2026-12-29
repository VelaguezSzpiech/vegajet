// SPDX-License-Identifier: AGPL-3.0-only
// CPU adapter for core's single-row step, not a batched verify implementation.
#pragma once
#include "core/hy41_draft.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace vegajet::hy41::draft {
// Snapshot immediately after each relevant index pick: core reuses sel in the next layer.
// Mutable draft pool lists must be built in a copy, not appended to this snapshot.
struct Anchor {
    uint32_t pos = 0, bonus = 0, have = 0;
    std::array<float,kDim> head{};
    std::array<std::array<uint32_t,kTopPools>,kLayers> pools{};

    uint32_t count() const { return std::min(kTopPools,(pos+kPool-1)/kPool); }
    void capture(uint32_t layer, const uint32_t* sel) {
        if (!pos || pos>kMirrored) throw std::out_of_range("draft needs mirrored cache");
        for (unsigned i=0;i<kLayers;i++) if (kTargetLayer[i]==layer) {
            auto& dst=pools[i];
            if (pos<=kTopPositions) {
                for (unsigned j=0;j<count();j++) dst[j]=j;
            } else {
                if (!sel) throw std::invalid_argument("missing target pool list");
                std::copy_n(sel,kTopPools,dst.begin());
            }
            for (unsigned j=1;j<count();j++) if (dst[j-1]>=dst[j]) throw std::invalid_argument("pool order");
            if (dst[count()-1]!=(pos-1)/kPool) throw std::invalid_argument("missing anchor pool");
            have |= 1u<<i;
        }
    }
    void check() const {
        if (!pos || pos>kMirrored || bonus>=kVocab || have!=(1u<<kLayers)-1) throw std::invalid_argument("invalid draft anchor");
        for (float x:head) if (!std::isfinite(x)) throw std::invalid_argument("invalid normalized head");
    }
};

// propose(anchor, tokens) writes L<=7 candidate ids and returns L. target(pos, input,
// snapshot) executes one core step, copies b.cur and five pool selections and returns
// the global argmax. Any auxiliary token history (Engram) must also be keyed by pos.
// Deliberately execute even the rejected suffix, to exercise cache rollback. No ring
// slot required after rollback can be overwritten by this block.
static_assert(kWindowRing >= kWindow+kBlock && kRawRing >= kPool+kBlock);
template<class Propose, class Target>
Accept verify_cpu(Anchor& state, Propose propose, Target target, std::array<uint32_t,kBlock>& emitted) {
    state.check();
    if (state.pos>kMirrored-kBlock) throw std::out_of_range("verify crosses mirrored cache");
    std::array<uint32_t,kMaxDrafts> d;
    d.fill(kVocab);
    const uint32_t n=propose(static_cast<const Anchor&>(state),d);
    if (n>kMaxDrafts) throw std::invalid_argument("draft length");
    for (unsigned i=0;i<n;i++) if (d[i]>=kVocab) throw std::invalid_argument("draft id");
    Anchor keep;
    bool live=true;
    std::array<uint32_t,kBlock> t{};
    for (unsigned i=0;i<=n;i++) {
        Anchor row;
        row.pos=state.pos+i+1;
        row.bonus=t[i]=target(state.pos+i,i?d[i-1]:state.bonus,row);
        if (row.pos!=state.pos+i+1) throw std::invalid_argument("verify position");
        row.check();
        if (live) keep=row;
        if (i<n && t[i]!=d[i]) live=false;
    }
    const Accept a=accept(d.data(),t.data(),n,state.pos);
    if (keep.pos!=a.new_pos || keep.bonus!=a.next) throw std::logic_error("rollback row");
    std::copy_n(t.begin(),a.emitted,emitted.begin());
    state=keep;
    return a;
}
} // namespace vegajet::hy41::draft
