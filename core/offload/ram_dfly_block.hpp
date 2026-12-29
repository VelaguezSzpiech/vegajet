// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_dfly_heads.hpp"
#include "ops/kernels/vj_dfly2_hc.hpp"
#include "ops/kernels/vj_dfly2_route.hpp"

namespace vegajet::ram::dfly {
// Translation of W11 engine_f3's B6 schedule. All addresses on a given
// rank are local. Exchange callbacks are ordered boundaries on all ranks.
struct alignas(256) Scratch {
    HeadScratch heads;
    float x[6][4][hidden],col[6][hidden],z[6][24],partial[6][hidden],normalized[6][hidden];
    float previous[hidden],gate[1792],up[1792],logits[6][128],weights[18];
    unsigned ids[18];
    int8_t aq[6*hidden],fq[24*896];
    float as[6*hidden/32],fs[24*896/32];
};
static_assert(sizeof(Scratch)<6*1024*1024);
struct SeedFrame {
    // Hidden of anchor-1 after target final norm. Both embeddings are
    // decoded Q5_K rows (anchor and mask 128799), not W11 BF16 pointers.
    uint64_t scratch,hidden_normed,anchor,mask;
};
using Addresses=std::array<uint64_t,3>;

// TP::gather(partial) joins EH shards 1728/1728/1664 in place.
// TP::sum(partial,rows) completes ordered reduction into all three buffers.
// TP::predict(partial,H,next_embedding,more,id) reduces correction plus H,
// uses full target head and global argmax, and fills decoded next embeddings
// if more. All ranks must finish before host reads. On ANY error discard
// packets, drain/tear down; partial draft output must not be used.
template<class Device,class Weights,class TP>
bool draft_block(Device& dev,const Weights& store,TP& tp,unsigned pos,unsigned depth,
                 const std::array<Captured,3>& ctx,const std::array<SeedFrame,3>& seed,uint32_t* out) {
    if (!depth || depth>5 || !out || !pos || pos>1048576-6) return false;
    HeadRound head;
    std::array<HeadFrame,3> frames;
    std::array<Store::Frame,3> moe;
    Addresses partial,previous;
    constexpr unsigned fusion[]={1728,1728,1664},cut[]={1792,1792,1536};
#define B6_BUF(field) (seed[r].scratch+offsetof(Scratch,field))
    for (unsigned r=0;r<3;r++) {
        auto& b=seed[r];
        if (!b.scratch || b.scratch%256 || b.scratch>UINTPTR_MAX-sizeof(Scratch) ||
            !b.hidden_normed || !b.anchor || !b.mask || (b.hidden_normed|b.anchor|b.mask)%4) return false;
        partial[r]=B6_BUF(partial); previous[r]=B6_BUF(previous);
        frames[r]={B6_BUF(heads),B6_BUF(aq),B6_BUF(as),partial[r]};
        moe[r]={B6_BUF(ids),B6_BUF(weights),B6_BUF(aq),B6_BUF(as),B6_BUF(fq),B6_BUF(fs),partial[r]};
    }
    if (!head.capture(dev,pos,ctx,frames)) return false;
    auto norm=[&](unsigned r,uint64_t x,const char* name,uint64_t e=0,const char* second=nullptr) {
        b6::Norm a{x,store.va(r,name),e,second?store.va(r,second):0,B6_BUF(aq),B6_BUF(as),B6_BUF(normalized),0,0,
                   e?b6::Norm::pair:b6::Norm::final_rms,e?1u:6u,hidden,0,0,0};
        return a.ready() && packet(dev,r,"vj_dfly2_norm",a.groups(),1,a);
    };
    auto proj=[&](unsigned r,const std::string& name,unsigned n,unsigned k,uint64_t y,bool act=false) {
        b6::Proj a{store.va(r,name),store.va(r,name+".s"),act?B6_BUF(fq):B6_BUF(aq),act?B6_BUF(fs):B6_BUF(as),
                   y,0,0,k,k,n,0,0,0};
        return a.ready(n) && packet(dev,r,"vj_dfly2_proj_m1",n/64,1,a);
    };
    for (unsigned r=0;r<3;r++) if (!norm(r,seed[r].hidden_normed,"hnorm.weight",seed[r].anchor,"enorm.weight") ||
        !proj(r,"eh",fusion[r],2*hidden,partial[r])) return false;
    if (!tp.gather(partial)) return false;
    for (unsigned r=0;r<3;r++) {
        b6::Seed init{seed[r].anchor,seed[r].mask,store.va(r,"gate.f"),partial[r],B6_BUF(x),B6_BUF(col)};
        if (!init.gate || !packet(dev,r,"vj_dfly2_seed",6,20,init)) return false;
    }
    for (unsigned l=0;l<3;l++) for (bool ffn:{false,true}) {
        auto p=std::to_string(l)+".",kind=p+(ffn?"ffn":"attn"),hc=p+(ffn?"hc_ffn_":"hc_attn_");
        for (unsigned r=0;r<3;r++) {
            b6::Pre pre{B6_BUF(x),B6_BUF(col),store.va(r,hc+"fn"),store.va(r,kind+"_norm.weight"),
                        B6_BUF(z),B6_BUF(aq),B6_BUF(as),ffn?B6_BUF(normalized):0};
            if (!pre.fn || !pre.norm || !packet(dev,r,"vj_dfly2_hc_pre",78,1,pre)) return false;
            if (ffn) {
                b6::Gate gate{B6_BUF(normalized),store.va(r,p+"gate"),B6_BUF(logits)};
                b6::Top top{B6_BUF(logits),store.va(r,p+"ffn.gate.bias"),B6_BUF(ids),B6_BUF(weights)};
                if (!gate.weight || !top.bias || !packet(dev,r,"vj_dfly2_gate",128,1,gate) ||
                    !packet(dev,r,"vj_dfly2_top",6,1,top)) return false;
            }
        }
        if (ffn) {
            std::array<Jobs,3> jobs;
            if (!store.bind(l,moe,jobs) || !stage_moe(dev,jobs,l,store.fp4())) return false;
        } else if (!head.append(dev,store,frames,false,l)) return false;
        if (!tp.sum(partial,6)) return false;
        for (unsigned r=0;r<3;r++) {
            b6::Post post{B6_BUF(x),B6_BUF(col),B6_BUF(z),store.va(r,hc+"scale"),store.va(r,hc+"base"),partial[r]};
            if (!post.base || !post.scale || !packet(dev,r,"vj_dfly2_hc_post",6,20,post)) return false;
        }
    }
    for (unsigned r=0;r<3;r++) if (!norm(r,B6_BUF(col),"final_norm")) return false;
    uint32_t proposed[5]{};
    for (unsigned j=0;j<=depth;j++) {
        Addresses h;
        for (unsigned r=0;r<3;r++) {
            h[r]=B6_BUF(normalized)+4*j*hidden;
            if (!norm(r,h[r],"c.hidden_norm.weight",j>1?previous[r]:seed[r].anchor,"c.embed_norm.weight")) return false;
            if (!j) continue;
            b6::Silu gate{B6_BUF(gate),B6_BUF(up),B6_BUF(fq),B6_BUF(fs)};
            if (!proj(r,"c.g",cut[r],2*hidden,gate.gate) || !proj(r,"c.u",cut[r],2*hidden,gate.up) ||
                !packet(dev,r,"vj_dfly2_silu",cut[r]/256,1,gate) || !proj(r,"c.d",hidden,cut[r],partial[r],true)) return false;
        }
        if (!head.append(dev,store,frames,true,j)) return false;
        if (j && (!tp.predict(partial,h,previous,j<depth,proposed[j-1]) || proposed[j-1]>=129280)) return false;
    }
    std::copy_n(proposed,depth,out);
    return true;
#undef B6_BUF
}

// Adaptive-depth B6 draft block: after each correction slot j in 1..max_depth,
// TP::predict_with_conf returns (id, top1_prob) and `decide(j, id, prob)`
// returns false to stop drafting early before remaining correction iterations.
template<class Device,class Weights,class TP,class Decide>
bool draft_block_adaptive(Device& dev,const Weights& store,TP& tp,unsigned pos,unsigned max_depth,
                          const std::array<Captured,3>& ctx,const std::array<SeedFrame,3>& seed,
                          uint32_t* out,float* probs,unsigned& out_depth,Decide decide) {
    out_depth=0;
    if (!max_depth || max_depth>5 || !out || !probs || !pos || pos>1048576-6) return false;
    HeadRound head;
    std::array<HeadFrame,3> frames;
    std::array<Store::Frame,3> moe;
    Addresses partial,previous;
    constexpr unsigned fusion[]={1728,1728,1664},cut[]={1792,1792,1536};
#define B6_BUF(field) (seed[r].scratch+offsetof(Scratch,field))
    for (unsigned r=0;r<3;r++) {
        auto& b=seed[r];
        if (!b.scratch || b.scratch%256 || b.scratch>UINTPTR_MAX-sizeof(Scratch) ||
            !b.hidden_normed || !b.anchor || !b.mask || (b.hidden_normed|b.anchor|b.mask)%4) return false;
        partial[r]=B6_BUF(partial); previous[r]=B6_BUF(previous);
        frames[r]={B6_BUF(heads),B6_BUF(aq),B6_BUF(as),partial[r]};
        moe[r]={B6_BUF(ids),B6_BUF(weights),B6_BUF(aq),B6_BUF(as),B6_BUF(fq),B6_BUF(fs),partial[r]};
    }
    if (!head.capture(dev,pos,ctx,frames)) return false;
    auto norm=[&](unsigned r,uint64_t x,const char* name,uint64_t e=0,const char* second=nullptr) {
        b6::Norm a{x,store.va(r,name),e,second?store.va(r,second):0,B6_BUF(aq),B6_BUF(as),B6_BUF(normalized),0,0,
                   e?b6::Norm::pair:b6::Norm::final_rms,e?1u:6u,hidden,0,0,0};
        return a.ready() && packet(dev,r,"vj_dfly2_norm",a.groups(),1,a);
    };
    auto proj=[&](unsigned r,const std::string& name,unsigned n,unsigned k,uint64_t y,bool act=false) {
        b6::Proj a{store.va(r,name),store.va(r,name+".s"),act?B6_BUF(fq):B6_BUF(aq),act?B6_BUF(fs):B6_BUF(as),
                   y,0,0,k,k,n,0,0,0};
        return a.ready(n) && packet(dev,r,"vj_dfly2_proj_m1",n/64,1,a);
    };
    for (unsigned r=0;r<3;r++) if (!norm(r,seed[r].hidden_normed,"hnorm.weight",seed[r].anchor,"enorm.weight") ||
        !proj(r,"eh",fusion[r],2*hidden,partial[r])) return false;
    if (!tp.gather(partial)) return false;
    for (unsigned r=0;r<3;r++) {
        b6::Seed init{seed[r].anchor,seed[r].mask,store.va(r,"gate.f"),partial[r],B6_BUF(x),B6_BUF(col)};
        if (!init.gate || !packet(dev,r,"vj_dfly2_seed",6,20,init)) return false;
    }
    for (unsigned l=0;l<3;l++) for (bool ffn:{false,true}) {
        auto p=std::to_string(l)+".",kind=p+(ffn?"ffn":"attn"),hc=p+(ffn?"hc_ffn_":"hc_attn_");
        for (unsigned r=0;r<3;r++) {
            b6::Pre pre{B6_BUF(x),B6_BUF(col),store.va(r,hc+"fn"),store.va(r,kind+"_norm.weight"),
                        B6_BUF(z),B6_BUF(aq),B6_BUF(as),ffn?B6_BUF(normalized):0};
            if (!pre.fn || !pre.norm || !packet(dev,r,"vj_dfly2_hc_pre",78,1,pre)) return false;
            if (ffn) {
                b6::Gate gate{B6_BUF(normalized),store.va(r,p+"gate"),B6_BUF(logits)};
                b6::Top top{B6_BUF(logits),store.va(r,p+"ffn.gate.bias"),B6_BUF(ids),B6_BUF(weights)};
                if (!gate.weight || !top.bias || !packet(dev,r,"vj_dfly2_gate",128,1,gate) ||
                    !packet(dev,r,"vj_dfly2_top",6,1,top)) return false;
            }
        }
        if (ffn) {
            std::array<Jobs,3> jobs;
            if (!store.bind(l,moe,jobs) || !stage_moe(dev,jobs,l,store.fp4())) return false;
        } else if (!head.append(dev,store,frames,false,l)) return false;
        if (!tp.sum(partial,6)) return false;
        for (unsigned r=0;r<3;r++) {
            b6::Post post{B6_BUF(x),B6_BUF(col),B6_BUF(z),store.va(r,hc+"scale"),store.va(r,hc+"base"),partial[r]};
            if (!post.base || !post.scale || !packet(dev,r,"vj_dfly2_hc_post",6,20,post)) return false;
        }
    }
    for (unsigned r=0;r<3;r++) if (!norm(r,B6_BUF(col),"final_norm")) return false;
    uint32_t proposed[5]{};
    float conf[5]{};
    unsigned produced=0;
    for (unsigned j=0;j<=max_depth;j++) {
        Addresses h;
        for (unsigned r=0;r<3;r++) {
            h[r]=B6_BUF(normalized)+4*j*hidden;
            if (!norm(r,h[r],"c.hidden_norm.weight",j>1?previous[r]:seed[r].anchor,"c.embed_norm.weight")) return false;
            if (!j) continue;
            b6::Silu gate{B6_BUF(gate),B6_BUF(up),B6_BUF(fq),B6_BUF(fs)};
            if (!proj(r,"c.g",cut[r],2*hidden,gate.gate) || !proj(r,"c.u",cut[r],2*hidden,gate.up) ||
                !packet(dev,r,"vj_dfly2_silu",cut[r]/256,1,gate) || !proj(r,"c.d",hidden,cut[r],partial[r],true)) return false;
        }
        if (!head.append(dev,store,frames,true,j)) return false;
        if (!j) continue;
        float p=0.0f;
        uint32_t tok=0;
        if (!tp.predict_with_conf(partial,h,previous,false,tok,p) || tok>=129280 ||
            !std::isfinite(p) || p<0.0f || p>1.0f) return false;
        proposed[j-1]=tok;
        conf[j-1]=p;
        produced=j;
        if (j<max_depth) {
            if (!decide(j,tok,p)) break;
            if (!tp.stage_next(tok,previous)) return false;
        }
    }
    std::copy_n(proposed,produced,out);
    std::copy_n(conf,produced,probs);
    out_depth=produced;
    return true;
#undef B6_BUF
}
} // namespace vegajet::ram::dfly
