// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_dfly_store.hpp"
#include "ops/kernels/vj_dfly2_context.hpp"
#include "ops/kernels/vj_dfly2_attn.hpp"
#include "ops/kernels/vj_dfly2_proj.hpp"
#include "ops/kernels/vj_dfly2_norm.hpp"

namespace vegajet::ram::dfly {
// No modifications to target state. All addresses are local to the rank.
// pick points to anchor-1's published top-512 rows, window is the 128-row
// ring, both in paired target layer order (28,32,36). latent = KV source 20.
struct Captured {
    uint64_t latent,pick[3],window[3];
};
// One such allocation per rank. Freely reused within the same barriered
// stream, never by target verification. Inputs/outputs are supplied separately.
struct alignas(256) HeadScratch {
    float keys[3][640][512];
    uint32_t valid[3][640];
    float block[6][512],correction[6][512],phase[6][64];
    float qkv[6][1792],query[6][24][512];
    int8_t aq[6*1280],oq[6*24*512],wq[6*3072];
    float as[6*40],os[6*24*16],ws[6*96];
};
static_assert(sizeof(HeadScratch)<5*1024*1024);
struct HeadFrame {
    uint64_t scratch; // sizeof(HeadScratch), 256-aligned
    uint64_t q,s; // normed input (backbone) or normalized H+E pair (correction)
    uint64_t partial; // output, or read-write MLP contribution during correction
};

template<class Device,class Args>
bool packet(Device& dev,unsigned r,const char* symbol,unsigned blocks,unsigned y,const Args& args) {
    auto kernel=dev.get_kernel(r,symbol);
    return kernel && !dev.drain_requested() && dev.enqueue_kernel(r,*kernel,blocks*256,y,1,256,1,1,&args,sizeof args,true);
}

// One round per proposed block. A failed stage poisons the list: never
// submit a partial TP3 list. Start again only with a fresh engine.
class HeadRound {
    using Frames=std::array<HeadFrame,3>;
    std::array<uint64_t,3> arena{};
    unsigned pos=0,stage=0;
    bool failed=false;
    template<class Device,class Weights>
    bool heads(Device& dev,const Weights& store,unsigned r,const HeadFrame& f,unsigned l,bool corr,unsigned slot) const {
        constexpr unsigned start[]={0,24,48,64};
        unsigned first=start[r],h=start[r+1]-first,m=corr?1:6;
        if (arena[r]!=f.scratch) return false;
        std::string prefix=corr?"c.":std::to_string(l)+".";
        auto w=[&](const std::string& n,size_t skip=0)->uint64_t {
            auto va=store.va(r,prefix+n);
            return va?va+skip:0;
        };
        auto gemm=[&](const char* name,unsigned rows,unsigned k,unsigned xs,unsigned ys,uint64_t q,uint64_t s,
                      uint64_t y,uint64_t yq=0,uint64_t scale=0,unsigned group=0,unsigned add=0) {
            b6::Proj a{w(name),w(std::string(name)+".s"),q,s,y,yq,scale,k,xs,ys,group,add,0};
            return a.ready(rows) && packet(dev,r,m==1?"vj_dfly2_proj_m1":"vj_dfly2_proj_m6",rows/64,1,a);
        };
#define B6_TMP(field) (f.scratch+offsetof(HeadScratch,field))
        unsigned stride=corr?1856:1792,cols=corr?10240:hidden;
        auto block=corr?B6_TMP(correction):B6_TMP(block);
        if (!gemm(corr?"rest":"qkv",stride,cols,cols,stride,f.q,f.s,B6_TMP(qkv))) return false;
        b6::Norm norm{B6_TMP(qkv),w("q_norm.weight"),0,w("kv_norm.weight"),B6_TMP(aq),B6_TMP(as),block,
                      store.va(r,"freq"),B6_TMP(phase),b6::Norm::qkv,m,stride,pos,slot,0};
        if (!norm.ready() || !packet(dev,r,"vj_dfly2_norm",norm.groups(),1,norm)) return false;
        if (corr && !slot) return true; // slot zero seeds KV but does not produce a draft token
        if (!gemm("wq_b",h*512,1280,1280,h*512,B6_TMP(aq),B6_TMP(as),B6_TMP(query))) return false;
        b6::Attention attn{B6_TMP(query),B6_TMP(keys)+l*640*512*4,B6_TMP(valid)+l*640*4,block,
            w("attn_sink",first*4),B6_TMP(phase),B6_TMP(oq),B6_TMP(os),
            corr?w("block_rel_bias",first*64):0,corr?w("block_sink",first*4):0,
            corr?B6_TMP(qkv)+(1792+first)*4:0,corr?w("block_gate_bias",first*64):0,pos,slot,h,0};
        if (!attn.ready() || !packet(dev,r,"vj_dfly2_attn",h,m,attn)) return false;
        return gemm("wo_a",h*128,4096,h*512,h*128,B6_TMP(oq),B6_TMP(os),0,B6_TMP(wq),B6_TMP(ws),1024) &&
               gemm("wo_b",hidden,h*128,h*128,hidden,B6_TMP(wq),B6_TMP(ws),f.partial,0,0,0,corr);
#undef B6_TMP
    }
  public:
    template<class Device>
    bool capture(Device& dev,unsigned anchor,const std::array<Captured,3>& ctx,const Frames& f) {
        if (pos || failed || !anchor || anchor>1048576-6 || dev.devices().size()!=3) return false;
        failed=true;
        for (unsigned r=0;r<3;r++) {
            auto base=f[r].scratch;
            if (!base || base%256 || base>UINTPTR_MAX-sizeof(HeadScratch)) return false;
            arena[r]=base;
            b6::Context a{ctx[r].latent,{}, {},base+offsetof(HeadScratch,keys),base+offsetof(HeadScratch,valid),anchor,0};
            for (unsigned j=0;j<3;j++) { a.pick[j]=ctx[r].pick[j]; a.window[j]=ctx[r].window[j]; }
            if (!a.ready() || !packet(dev,r,"vj_dfly2_context",640,3,a)) return false;
        }
        pos=anchor; failed=false; return true;
    }
    // In order: backbone layers 0..2, correction slots 0..depth. During
    // correction c.d MUST already have produced partial before wo_b adds.
    template<class Device,class Weights>
    bool append(Device& dev,const Weights& store,const Frames& frames,bool correction,unsigned index) {
        if (!pos || failed || (correction?index>=6:index>=3) || stage!=(correction?3:0)+index) return false;
        failed=true;
        for (unsigned r=0;r<3;r++) if (!heads(dev,store,r,frames[r],correction?2:index,correction,correction?index:0)) return false;
        ++stage; failed=false; return true;
    }
};
} // namespace vegajet::ram::dfly
