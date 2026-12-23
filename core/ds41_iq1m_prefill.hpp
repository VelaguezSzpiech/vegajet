// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ds41_iq1m_csa.hpp"

namespace vegajet::ds41_iq1m {
// Single layer, single rank. The compressor and window projections for all
// rows of a layer can finish before any query uses the new KV. Only a tile
// whose end was reserved may append. No index or window state is rewound.
class PrefillWindow {
    enum class State { empty, reading, committed, failed } state=State::empty;
    unsigned start=0,rows=0,layer=0,history=0,next=0;
    uint64_t ring=0,span=0,plane=0;
    static constexpr unsigned width=528;
    struct Range {
        uint64_t va,bytes;
        bool valid() const { return va && !(va%16) && va<=UINT64_MAX-bytes; }
        bool overlaps(Range b) const { return va<b.va+b.bytes && b.va<va+bytes; }
    };
    template<class Copy>
    bool wrap(Copy& copy,unsigned pos,unsigned count,uint64_t linear,bool write) const {
        while (count) {
            unsigned slot=pos%128;
            unsigned n=std::min({count,128-slot,65536/width});
            uint64_t circular=ring+slot*width;
            if (!copy(write?circular:linear,write?linear:circular,n*width)) return false;
            count-=n; pos+=n; linear+=n*width;
        }
        return true;
    }
  public:
    static constexpr unsigned capacity=64, bytes=(127+capacity)*width;
    // Addresses are device VAs. ring_base is this layer's ring, window_rows
    // is a contiguous immutable stage, compressed_rows starts at the FIRST
    // completed compressor output (not necessarily the first input row).
    template<class Copy>
    bool begin(unsigned l,unsigned pos,unsigned m,unsigned reserved_end,uint64_t ring_base,
               uint64_t scratch,uint64_t window_rows,uint64_t plane_base,
               uint64_t compressed_rows,Copy copy) {
        if (state!=State::empty || l>=40 || !m || m>capacity || reserved_end>1048576 ||
            pos>=reserved_end || m>reserved_end-pos) return false;
        CsaFrame f{}; f.layer=l;
        unsigned ratio=f.ratio();
        unsigned first=ratio?pos/ratio:0, end=ratio?(pos+m)/ratio:0;
        unsigned emit=ratio && f.source()==l ? end-first : 0;
        if (bool(emit)!=bool(compressed_rows) || (ratio && !plane_base)) return false;
        Range ranges[]={{ring_base,CsaFrame::ring_bytes},{scratch,bytes},{window_rows,m*width},
                        {plane_base,end*288},{compressed_rows,emit*288}};
        for (auto& a:ranges) if (a.bytes) {
            if (!a.valid()) return false;
            for (auto& b:ranges) if (&a!=&b && b.bytes && a.overlaps(b)) return false;
        }
        start=pos; rows=m; layer=l; ring=ring_base; span=scratch; plane=plane_base;
        history=std::min(127u,pos);
        state=State::failed; // partial queue submission is not restartable
        if (!wrap(copy,pos-history,history,span,false) ||
            !copy(span+history*width,window_rows,m*width) ||
            (emit && !copy(plane+first*288,compressed_rows,emit*288))) return false;
        state=State::reading;
        return true;
    }
    // Only vj_ds41_iq1m_csa_f32: no fused inverse rotation. Transform
    // the local window coordinate AFTER both absolute RoPE packets bind.
    bool bind(const CsaFrame& f,const CsaFrame::Chain& c,vjds41spec::MlaLatentArgs& a) {
        if (state!=State::reading || next>=rows || f.layer!=layer || f.pos!=start+next ||
            !f.ordered(uint64_t(f.pos)*40+layer) || c.forward.pos!=f.pos || c.inverse.pos!=f.pos ||
            a.pos!=f.pos || a.flags!=1 || a.win!=ring || a.win_stride!=width ||
            a.win_slots!=128 || a.window!=128 || a.n_sel!=f.selected ||
            a.cmp_visible!=f.visible || (f.ratio() && a.cmp!=plane)) return false;
        a.pos=std::min(f.pos,127u);
        a.win=span+(history+next-a.pos)*width;
        a.pad=0; // use explicit visible count, never the end of the batch
        ++next;
        return true;
    }
    // Caller orders after ALL readers. Only commit the appended rows.
    template<class Copy> bool commit(Copy copy) {
        if (state!=State::reading || next!=rows) return false;
        state=State::failed;
        if (!wrap(copy,start,rows,span+history*width,true)) return false;
        state=State::committed;
        return true;
    }
};
} // namespace vegajet::ds41_iq1m
