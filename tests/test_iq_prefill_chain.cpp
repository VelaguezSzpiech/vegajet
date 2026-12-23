// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_prefill_chain.hpp"
#include <cassert>
#include <cstdio>
#include <vector>
#include <type_traits>
using namespace vegajet::ds41_iq1m;
using P=PrefillChain;
struct Fixture {
    alignas(256) uint8_t gtt[262144],ed[36*5120*4],y[6*65536*4],ring[CsaFrame::ring_total];
    CsaFrame f[8]{};
    float x[8][1280]{},out[8][5120]{},sink[24]{},freq[32]{};
    void run(unsigned r,unsigned start,unsigned n) {
        constexpr unsigned l=24;
        const unsigned heads=r==1?16:24;
        auto base=uintptr_t(ring),buffer=uintptr_t(y),scratch=uintptr_t(ed),stage=uintptr_t(gtt);
        constexpr uint64_t plane=0x100000000ull;
        for (unsigned j=0;j<n;j++) {
            auto& a=f[j]; a.pos=start+j; a.layer=l;
            a.visible=a.pos+1; a.selected=std::min(a.visible,512u);
            for (unsigned i=0;i<a.selected;i++) a.indices[i]=a.visible-a.selected+i;
            a.inv_freq=freq; a.window=ring+l*CsaFrame::ring_bytes;
            a.weight[r]={16,32,48}; a.rank[r]={heads,x[j],sink,out[j]};
            x[j][1279]=float(a.pos); out[j][5119]=-1;
        }
        PrefillWindow tile;
        auto copy=[](uint64_t dst,uint64_t src,unsigned n) {
            assert(n<=65536 && !(n%4));
            std::memcpy(reinterpret_cast<void*>(dst),reinterpret_cast<void*>(src),n);
            return true;
        };
        assert(tile.begin(l,start,n,start+n,base+l*CsaFrame::ring_bytes,scratch+P::window_offset,stage,plane,0,copy));
        P plan{};
        std::memset(gtt,0xa5,sizeof(gtt));
        assert(plan.pack(f,n,r,{base,plane},tile,gtt,stage,scratch,buffer,true));
        unsigned launches=0,rot=0,csa=0,gemv=0,copies=0;
        auto move=[&](uint64_t dst,uint64_t src,unsigned n) { ++copies;return copy(dst,src,n); };
        auto launch=[&](const char* name,unsigned gx,unsigned gy,const auto& a) {
            using T=std::decay_t<decltype(a)>;
            assert(gx%256==0); ++launches;
            if constexpr (std::is_same_v<T,P::Dense>) {
                ++gemv;
                const bool four=P::q5x4_enabled() && n%4==0;
                assert(!std::strcmp(name,four?"vj_ds41_iq1m_prefill_q5x4":"vj_ds41_iq1m_dense_q5k_f32"));
                assert(a.m_tokens==n && a.w_ptr==16*gemv && gx==a.rows/8*256 && gy==a.n_groups*n/(four?4:1));
                for (unsigned i=0;i<n;i++) {
                    const float* src=reinterpret_cast<float*>(a.x_f32)+i*a.x_stride;
                    float* dst=reinterpret_cast<float*>(a.y_out)+i*a.y_stride;
                    if (gemv==1) {
                        assert(src[1279]==start+i);
                        dst[heads*512-1]=src[1279];
                    } else if (gemv==2) {
                        assert(csa==n && rot==2*n && src[heads*512-1]==start+i);
                        dst[1024*a.n_groups-1]=src[heads*512-1];
                    } else dst[5119]=src[a.cols-1];
                }
            } else if constexpr (std::is_same_v<T,P::Multi>) {
                assert(gx==a.n*heads*32 && gy==1);
                for (unsigned j=0;j<a.n;j++,rot++) {
                    unsigned i=rot%n;
                    assert(a.pos[j]==start+i && a.sign[j]==(rot<n?1:-1));
                    assert(a.table[j]==buffer+P::output_bytes+P::prefix+P::stride*i+CsaFrame::table);
                    assert(a.x[j]==(rot<n?plan.args[i].qh:plan.args[i].oq));
                }
            } else {
                assert(gemv==1 && rot==n && gy==1 && a.cmp_visible==start+csa+1 && !a.pad);
                unsigned groups=a.n_sel>=128 ? ((a.os&1)?8:4) : 1;
                assert(gx==256*heads*groups);
                if (groups>1) {
                    auto planes=a.os&~uint64_t(1);
                    assert(planes==scratch+CsaFrame::planes);
                    assert(planes>=scratch+P::window_offset+(127+64)*528);
                    assert(planes+groups*heads*520*4<=scratch+sizeof(this->ed));
                }
                assert(reinterpret_cast<const uint32_t*>(a.sel)[a.n_sel-1]==start+csa);
                assert(!*reinterpret_cast<unsigned*>(a.status));
                for (unsigned j=0;j<heads;j++) {
                    auto& counter=reinterpret_cast<unsigned*>(a.status+CsaFrame::counters)[j];
                    assert(!counter); counter=groups;
                }
                reinterpret_cast<float*>(a.oq)[heads*512-1]=reinterpret_cast<float*>(a.qh)[heads*512-1];
                ++csa;
            }
            return true;
        };
        assert(plan.enqueue(move,launch) && gemv==3 && rot==2*n && csa==n);
        assert(n!=8 || launches+copies==19);
        auto& last=plan.host[n*P::result+(n-1)*P::status_stride];
        last=1; assert(!plan.unpack() && out[0][5119]==-1); last=0;
        assert(plan.unpack());
        for (unsigned i=0;i<n;i++) assert(out[i][5119]==start+i);
        assert(tile.commit(copy));
    }
};
int main() {
    static Fixture test;
    for (unsigned r=0;r<3;r++) for (unsigned n=1;n<=8;n++)
        for (unsigned p:{0u,121u,127u,509u,1024u,1048576u-n}) test.run(r,p,n);
    std::puts("PASS M1..8 TP3 prefill packet emulation and late status failure");
}
