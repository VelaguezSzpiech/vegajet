// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_prefill.hpp"
#include <cassert>
#include <cstdio>
using namespace vegajet::ds41_iq1m;
namespace {
struct alignas(16) Row { uint32_t data[132]; };
static_assert(sizeof(Row)==528);
struct Buffers {
    Row ring[128], linear[191], added[64];
    void run(unsigned l,unsigned p,unsigned n) {
        constexpr uint64_t plane=0x100000000ull, source=0x200000000ull;
        auto r=uintptr_t(ring), s=uintptr_t(linear), v=uintptr_t(added);
        auto fill=[](Row& x,unsigned pos){for (unsigned j=0;j<132;j++) x.data[j]=pos*132+j;};
        for (unsigned i=0;i<std::min(128u,p);i++) fill(ring[(p-1-i)%128],p-1-i);
        for (unsigned i=0;i<n;i++) fill(added[i],p+i);
        CsaFrame f{}; f.layer=l;
        unsigned ratio=f.ratio();
        unsigned first=ratio?p/ratio:0, end=ratio?(p+n)/ratio:0;
        unsigned emit=ratio && f.source()==l?end-first:0;
        unsigned copies=0,appends=0;
        auto copy=[&](uint64_t dst,uint64_t src,unsigned size) {
            assert(size && size<=65536 && !(size%16));
            if (src==source) {
                assert(dst==plane+288*first && size==288*emit);
                ++appends;
            } else {
                assert((dst>=s && dst+size<=s+sizeof(linear)) || (dst>=r && dst+size<=r+sizeof(ring)));
                std::memcpy(reinterpret_cast<void*>(dst),reinterpret_cast<void*>(src),size);
                ++copies;
            }
            return true;
        };
        PrefillWindow tile;
        auto open=[&](unsigned limit,uint64_t work) {
            return tile.begin(l,p,n,limit,r,work,v,plane,emit?source:0,copy);
        };
        assert(!open(p+n-1,s) && !open(p+n,r) && !copies && !appends);
        assert(open(p+n,s) && !open(p+n,s) && appends==bool(emit));
        for (unsigned i=0;i<n;i++) {
            assert(!tile.commit(copy));
            f.pos=p+i;
            f.visible=ratio?(f.pos+1)/ratio:0;
            f.selected=std::min(512u,f.visible);
            f.emitted=ratio && l==f.source() && !((f.pos+1)%ratio)?reinterpret_cast<const uint8_t*>(source):nullptr;
            for (unsigned j=0;j<f.selected;j++) f.indices[j]=f.visible-f.selected+j;
            CsaFrame::Chain c{};
            c.forward.pos=c.inverse.pos=f.pos;
            vjds41spec::MlaLatentArgs a{};
            a.pos=f.pos; a.flags=1; a.win=r; a.win_stride=528; a.win_slots=a.window=128;
            a.cmp=plane; a.cmp_visible=f.visible; a.n_sel=f.selected; a.pad=ratio;
            ++c.inverse.pos; assert(!tile.bind(f,c,a)); --c.inverse.pos;
            assert(tile.bind(f,c,a) && !tile.bind(f,c,a));
            assert(!a.pad && a.cmp_visible==f.visible && c.inverse.pos==p+i && c.forward.pos==p+i);
            for (unsigned t=127-a.pos;t<128;t++) {
                const unsigned slot=(a.pos+1+t)&127, pos=p+i+t-127;
                Row want; fill(want,pos);
                assert(!std::memcmp(&want,reinterpret_cast<Row*>(a.win)+slot,528));
            }
        }
        assert(tile.commit(copy) && !tile.commit(copy) && copies<=6);
        for (unsigned i=0;i<std::min(128u,p+n);i++) {
            unsigned pos=p+n-1-i;
            Row want; fill(want,pos); assert(!std::memcmp(&want,&ring[pos%128],528));
        }
    }
};
}
int main() {
    Buffers b;
    for (unsigned l=0;l<40;l++) for (unsigned p:{0u,1u,63u,120u,127u,128u,509u,1019u,32735u,524256u,1048512u})
        for (unsigned m:{1u,6u,63u,64u}) b.run(l,p,m);
    for (unsigned p=128;p<256;p++) b.run(20,p,64);
    unsigned calls=0;
    auto fail=[&](uint64_t,uint64_t,unsigned){return ++calls<2;};
    PrefillWindow t;
    auto open=[&](unsigned p,unsigned m){return t.begin(1,p,m,1048576,16,1<<20,2<<20,0,0,fail);};
    assert(!open(0,0) && !open(0,65) && !open(UINT32_MAX,2) && !open(1048575,2) && !calls);
    assert(!open(100,2) && !open(100,2) && calls==2);
    std::puts("PASS chronological prefill windows, explicit causal visibility and compressor spans");
}
