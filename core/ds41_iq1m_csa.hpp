#pragma once
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_ds41_iq1m_dense_abi.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cstdlib>

namespace vegajet::ds41_iq1m {
// Host view for a single attention site. Q already rotated, context before inverse RoPE.
// Compact only selected rows, preserving order and every byte, including scales.
struct CsaFrame {
    uint32_t pos=0, selected=0;
    const uint8_t* window=nullptr;
    const uint8_t* rows[512]{};
    // Optional resident layout. A source emits once even if its own row
    // was not selected. Consumers use the original sorted row indices.
    unsigned layer=0, visible=0, indices[512]{};
    const uint8_t* emitted=nullptr;
    struct Resident { uint64_t ring,plane; };
    static constexpr unsigned ring_bytes=128*528;
    static constexpr unsigned ring_total=40*ring_bytes;
    unsigned ratio() const { return layer<2?0:layer<20?2:1; }
    unsigned source() const { return layer<2?0:layer<8?2:layer<14?8:layer<20?14:20; }
    bool ordered(uint64_t cursor) const {
        if (layer>=40 || pos>=1048576 || cursor!=uint64_t(pos)*40+layer) return false;
        const unsigned n=ratio()?(pos+1)/ratio():0;
        const bool append=ratio() && layer==source() && (pos+1)%ratio()==0;
        if (visible!=n || selected!=std::min(n,512u) || bool(emitted)!=append) return false;
        for (unsigned j=0;j<selected;j++) if (indices[j]>=n || (j && indices[j]<=indices[j-1])) return false;
        return true;
    }
    struct Rank { uint32_t heads; const float *q,*sink; float* out; } rank[3]{};
    struct Weights { uint64_t qb,oa,ob; } weight[3]{};
    const float* inv_freq=nullptr; // non-null: q is Q_A norm, out is rank-local O_B
    static constexpr size_t table=2176;
    struct Rope {
        uint64_t x;
        uint32_t rows,dim,pos,padding;
        uint64_t freq;
        int32_t sign;
    };
    static_assert(offsetof(Rope,sign)==32 && sizeof(Rope)==40);
    using Dense=ds41_iq1m_dense_abi::DenseF32Args;
    struct Chain { Dense qb,oa,ob; Rope forward,inverse; };
    bool bind(unsigned r,vjds41spec::MlaLatentArgs& a,uint64_t q,uint64_t ctx,Chain& c) const {
        if (!inv_freq || r>=3 || !q || !ctx || q==ctx || a.heads!=(r==1?16u:24u)) return false;
        auto w=weight[r];
        if (!w.qb || !w.oa || !w.ob) return false;
        auto dense=[](uint64_t w,uint64_t x,uint64_t y,unsigned n,unsigned k,unsigned groups) {
            return Dense{w,x,y,n,k,1,groups,k*groups,n*groups,0,ds41_iq1m_dense_abi::kDenseAbiMagic};
        };
        unsigned groups=a.heads/8;
        c.qb=dense(w.qb,a.qh,q,a.heads*512,1280,1);
        c.forward={q,a.heads,512,pos,0,a.status+table,1};
        c.inverse={ctx,a.heads,512,pos,0,a.status+table,-1};
        c.oa=dense(w.oa,ctx,q,1024,4096,groups);
        c.ob=dense(w.ob,q,a.oq,5120,groups*1024,1);
        a.qh=q; a.oq=ctx;
        return true;
    }
    static constexpr size_t header=2560, capacity=header+24*2048+128*528+512*288;
    static constexpr size_t status=0, sinks=16, ids=128;
    // Counters lie in zero padding after the rotary table. The plane
    // workspace is disjoint from the largest nonresident frame and output.
    static constexpr size_t counters=2304, planes=320*1024;
    static_assert(table+128==counters && counters+24*4<=header);
    static_assert(24*2048+capacity<=planes && planes+24*8*520*4<=36*5120*4);
    static unsigned split_grid(vjds41spec::MlaLatentArgs& a,uint64_t ed) {
        static const bool wide=[] {
            const char* s=std::getenv("VJ_IQ_EIGHT");
            return s && !std::strcmp(s,"1");
        }();
        // Low bit tags the larger grid. Older objects reject unaligned
        // workspaces rather than running a four-plane merge on this grid.
        a.os=(ed+planes) | uint64_t(wide);
        return (wide?8:4)*256*a.heads;
    }
    size_t win_bytes() const { return std::min(pos+1,128u)*528u; }
    size_t input(unsigned r) const { return inv_freq?5120:rank[r].heads*2048; }
    size_t result(unsigned r) const { return 4+(inv_freq?20480:rank[r].heads*2048); }
    size_t bytes(unsigned r,bool resident=false) const {
        return header+input(r)+(resident?528+(emitted?288:0):win_bytes()+selected*288);
    }
    bool pack(unsigned r,uint8_t* p,size_t cap,uint64_t va,uint64_t output,vjds41spec::MlaLatentArgs& a,
              const Resident* live=nullptr) const {
        if (r>=3 || pos>=1048576 || selected>512 || !window || !p || !va || !output) return false;
        auto h=rank[r];
        if (!h.heads || h.heads>24 || !h.q || !h.sink || !h.out || cap<bytes(r,live!=nullptr)) return false;
        if (live && (!live->ring || !live->plane || !ordered(uint64_t(pos)*40+layer))) return false;
        if (inv_freq && !live) return false;
        const size_t w=header+input(r), c=w+win_bytes();
        std::memset(p,0,header);
        std::memcpy(p+sinks,h.sink,h.heads*4);
        std::memcpy(p+header,h.q,input(r));
        if (inv_freq) std::memcpy(p+table,inv_freq,128);
        if (live) {
            std::memcpy(p+ids,indices,selected*4);
            std::memcpy(p+w,window+528*(pos%128),528);
            if (emitted) std::memcpy(p+w+528,emitted,288);
        } else {
            std::memcpy(p+w,window,win_bytes());
        }
        for (uint32_t j=0;!live && j<selected;++j) {
            if (!rows[j]) return false;
            std::memcpy(p+ids+j*4,&j,4);
            std::memcpy(p+c+j*288,rows[j],288);
        }
        a={}; a.qh=va+header; a.win=va+w; a.cmp=va+c; a.sel=va+ids;
        a.sink=va+sinks; a.rope=va; // required by shared validation, unused for unrotated output
        a.status=va+status; a.oq=output; a.pos=pos; a.heads=h.heads; a.lat=512;
        a.rope_dim=64; a.win_slots=a.window=128; a.n_sel=a.cmp_visible=selected;
        if (live) {
            a.win=live->ring+layer*ring_bytes; a.cmp=live->plane; a.cmp_visible=visible;
        }
        a.win_stride=528; a.cmp_stride=288; a.softmax_scale=1/std::sqrt(512.f); a.flags=1;
        return true;
    }
};
} // namespace vegajet::ds41_iq1m
