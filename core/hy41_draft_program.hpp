// SPDX-License-Identifier: AGPL-3.0-only
// CPU description of a DFly2.1 block, including TP boundaries. Not a GPU launcher.
// A consumer must implement every collective and token-dependent embedding request.
#pragma once
#include "core/hy41_draft_load.hpp"
#include "core/hy41_draft_screen.hpp"
#include <array>
#include <stdexcept>
#include <variant>

namespace vegajet::hy41::draft {
struct DraftBinding {
    uint64_t weights, output, scratch, scratch_bytes;
    uint64_t embeddings, anchor_head, rope; // [7,D] bonus and masks (mutable), [D], [7,64]
    uint64_t cache[kLayers], pools[kLayers]; // target sparse cache and block_pools result
    unsigned np[kLayers], pos, capacity, card;
    bool normf;              // fused post-attn norm + mlp norm (vj_hy41_draft_normF)
    uint64_t head_q = 0;     // int8 copy of the output matrix with its bounds (HeadSide::q): slots pick by screen. 0: all rows from BF16
    bool q8 = false;         // weights are card_plan(card, true): Q8_0 products (RowsQ8sKA, pad = number of activation vectors)
    unsigned rows = kMaxDrafts; // rows of the block that are computed. The block is causal (row m sees rows <= m): the first n rows never depend on later ones
};
// Sum across cards in card order into the original buffer; apply scale afterwards
// for the 128-dimensional logit correction only. Best returns the winning token
// across groups and cards. Embed reads the previous Best (bonus at slot zero).
struct SumKA { uint64_t values, scale; unsigned n; };
struct PickKA { uint64_t parts; unsigned count, slot; };
struct EmbedKA { uint64_t dest; unsigned slot; };
using DraftArgs=std::variant<NormKA,NormSKA,NormFKA,FuseKA,DenseSetKA,AppendKA,AttnDKA,SiluKA,DenseKA,HeadKA,ConfKA,SumKA,PickKA,EmbedKA,RowsQ8sKA,HsRowsKA,HsBoundKA,HsPickKA>;
struct DraftOp { const char* name; unsigned groups; DraftArgs args; };
struct DraftProgram {
    std::vector<DraftOp> ops;
    uint64_t bytes=0, confidence=0, hidden=0;
    explicit DraftProgram(const DraftBinding& b) {
        constexpr unsigned D=kDim;
        const unsigned M=b.rows;
        if (M!=kMaxDrafts && (M<2u || M>4u)) throw std::invalid_argument("draft rows");
        if (b.card>=kCards || !b.pos || b.capacity>kMirrored || b.capacity%kPool || b.capacity<kMaxDrafts || b.pos>b.capacity-kMaxDrafts)
            throw std::invalid_argument("draft context");
        if (!b.weights || !b.output || !b.scratch || !b.embeddings || !b.anchor_head || !b.rope)
            throw std::invalid_argument("draft inputs");
        auto plan=card_plan(b.card, b.q8);
        auto weight=[&](const std::string& key){
            auto p=plan.find(key);
            if (!p) throw std::logic_error("missing draft piece: "+key);
            return b.weights+p->dst;
        };
        const auto v=value_cols(kTargetLayer[0],b.card), vocab=vocab_range(b.card);
        const unsigned H=v.count/kHeadDim;
        auto alloc=[&](unsigned floats){
            const uint64_t offset=bytes;
            bytes+=(uint64_t(floats)*4+255)&~255ull;
            if (bytes>b.scratch_bytes) throw std::length_error("draft scratch");
            return b.scratch+offset;
        };
        const uint64_t pair=alloc(2*D), x=alloc(M*D), residual=alloc(M*D), normed=alloc(M*D);
        const uint64_t lc_pair=alloc(M*2*D);
        // One reusable partial+atomic-counter area for every split-column product (S4):
        // max 6144 rows M7: 4*M*rows floats + rows/64 counters, plus slack alignment.
        // max partials 4*7*6144 floats (688 KiB) + 32 KiB unique counters after them
        const uint64_t part=alloc(4u*7u*6144u + 8192u);
        unsigned counter_next=0;
        const uint64_t qa=alloc(M*kQRank), kv=alloc(M*kKvRow), q=alloc(M*v.count), gate=alloc(M*v.count), o=alloc(M*v.count);
        const uint64_t scores=alloc(M*H*(4*kSelWidth+kKvRow));
        const uint64_t g=alloc(M*kFfnShare), u=alloc(M*kFfnShare), act=alloc(M*kFfnShare);
        hidden=alloc(kMaxDrafts*D); confidence=alloc(kMaxDrafts);   // full size: the reader takes the first rows
        const uint64_t logits=alloc(M*vocab.count), low=alloc(kLcRank), prev=alloc(D);
        const unsigned groups=(vocab.count+kHeadGroup-1)/kHeadGroup;
        const bool hs=b.head_q!=0;
        if (hs && (M!=3u || vocab.count%64u)) throw std::invalid_argument("head screen needs three rows");
        const uint64_t corr=hs?alloc(vocab.count):0, upper=hs?alloc(vocab.count):0, thr=hs?alloc(groups):0;
        const uint64_t best=alloc(groups*8);   // up to 4x groups for head2 (64 rows per block)
        auto add=[&](const char* name,unsigned grid,DraftArgs a){ops.push_back({name,grid,a});};
        auto norm=[&](uint64_t in,uint64_t plus,uint64_t gamma,uint64_t out,uint64_t save,unsigned width,unsigned rows){
            add("vj_hy41_draft_norm",rows,NormKA{in,plus,gamma,out,save,width,rows});
        };
        struct Product { uint64_t w,y; unsigned rows; };
        auto mm=[&](uint64_t in,unsigned cols,unsigned rows,std::initializer_list<Product> parts){
            if (b.q8) {
                RowsQ8sKA a{};
                if (parts.size()>4u || cols%64u || (rows!=1 && rows!=M)) throw std::logic_error("draft Q8 product shape");
                const unsigned W=rows==1u && cols==2u*D?16u:8u;
                unsigned wg=0;
                a.x=in; a.recs=cols/64u; a.q=a.recs/W; a.rem=a.recs%W; a.x_step=rows==1u?D:cols; a.pad=rows;
                for (auto& e:a.wg_end) e=0xffffffffu;
                for (auto p:parts) { a.w[a.nseg]=p.w; a.y[a.nseg]=p.y; a.y_step[a.nseg]=p.rows; a.wg_end[a.nseg++]=wg+=p.rows/64u; }
                add("vj_hy41_draft_q8",wg,a);
                return;
            }
            DenseSetKA a{};
            a.x=in; a.M=rows; a.cols=a.x_stride=cols;
            for (auto p:parts) {
                if (a.n_segs>=kMaxSegs) throw std::length_error("draft segments");
                a.seg[a.n_segs++]={p.w,0,p.y,p.rows,p.rows,kBF16,0,0,0};
            }
            auto grid=mm_plan(a);
            if (!grid || (rows!=1 && rows!=M)) throw std::logic_error("draft product shape");
            uint64_t poff=part;
            for (unsigned i=0;i<a.n_segs;i++) {
                a.seg[i].d=poff;
                poff += uint64_t(4)*rows*a.seg[i].rows*4u;
                const uint64_t ctr=part + uint64_t(4u*7u*6144u)*4u + uint64_t(counter_next)*4u;
                counter_next += a.seg[i].rows/64u;
                a.seg[i].rows_per_group=uint32_t(ctr);
                a.seg[i].act=uint32_t(ctr>>32);
            }
            if (poff > part + uint64_t(4u*7u*6144u)*4u || counter_next > 8192u) throw std::length_error("partial area");
            add(rows==1?"vj_hy41_draft_mm1":"vj_hy41_draft_mm7",grid,a);
        };
        norm(b.embeddings,0,weight("enorm"),pair,0,D,1);
        norm(b.anchor_head,0,weight("hnorm"),pair+D*4,0,D,1);
        mm(pair,2*D,1,{{weight("eh_proj"),x,D}});
        add("vj_hy41_draft_fuse",3*D/256,FuseKA{b.embeddings,x,weight("gate"),weight("gate1"),weight("gate2"),M,0});
        for (unsigned i=0;i<kLayers;i++) {
            if (!b.cache[i] || !b.pools[i] || !b.np[i] || b.np[i]>kSelWidth) throw std::invalid_argument("draft pools");
            auto w=[&](const char* suffix){return weight(std::to_string(i)+"."+suffix);};
            norm(i?x:b.embeddings,i?residual:0,w("in_norm"),normed,residual,D,M);
            mm(normed,D,M,{{w("q_a"),qa,kQRank},{w("kv_a"),kv,kKvRow},{w("gate"),gate,v.count}});
            norm(qa,0,w("q_a_norm"),qa,0,kQRank,M);
            // q_b and transposed k_b contain all heads; tiles start on 64-row boundaries.
            mm(qa,kQRank,M,{{w("q_b")+(b.q8?uint64_t(v.begin/64u)*(kQRank/64u)*kQ8sRec:uint64_t(v.begin)*kQRank*2),q,v.count}});
            add("vj_hy41_draft_append",M,AppendKA{b.cache[i],kv,w("kv_a_norm"),b.rope,b.pos,M});
            const unsigned h0=v.begin/kHeadDim;
            AttnDKA a{b.cache[i],b.pools[i],q,w("k_b")+uint64_t(h0)*kKvRank*kNope*2,w("v_b"),w("sink")+h0*4,
                      b.rope,gate,scores,o,b.pos,M,H,b.np[i]};
            add("vj_hy41_draft_attn7",H,a);
            mm(o,v.count,M,{{w("o"),x,D}});
            add("sum",0,SumKA{x,0,M*D});
            if (b.normf) add("vj_hy41_draft_normF",M,NormFKA{x,residual,w("post_norm"),w("mlp_norm"),normed,M,D,0u,0u});
            else { norm(x,0,w("post_norm"),x,0,D,M); norm(x,residual,w("mlp_norm"),normed,residual,D,M); }
            mm(normed,D,M,{{w("mlp_gate"),g,kFfnShare},{w("mlp_up"),u,kFfnShare}});
            add("vj_hy41_draft_silu",M*kFfnShare/256,SiluKA{g,u,act,M*kFfnShare,0});
            mm(act,kFfnShare,M,{{w("mlp_down"),x,D}});
            add("sum",0,SumKA{x,0,M*D});
        }
        norm(x,residual,weight("final_norm"),hidden,0,D,M);
        add("vj_hy41_draft_normS",M,NormSKA{hidden,weight("lc_hnorm"),lc_pair,D,M,2u*D,0u});
        if (hs) add("hs",vocab.count/64u,HsRowsKA{b.head_q,hidden,logits,vocab.count,0});
        else add("vj_hy41_draft_shared2",vocab.count/32,DenseKA{b.output,0,hidden,logits,vocab.count,D,M,D,vocab.count,kBF16,0,32});
        for (unsigned m=0;m<M;m++) {
            auto hd=hidden+m*D*4;
            add("embed",0,EmbedKA{prev,m});
            norm(prev,0,weight("lc_enorm"),lc_pair+uint64_t(m)*2*D*4u+D*4u,0,D,1);
            mm(lc_pair+uint64_t(m)*2*D*4u,2*D,1,{{weight("lc_gate"),g,kLcShare},{weight("lc_up"),u,kLcShare}});
            add("vj_hy41_draft_silu",kLcShare/256,SiluKA{g,u,act,kLcShare,0});
            mm(act,kLcShare,1,{{weight("lc_down"),low,kLcRank}});
            add("sum",0,SumKA{low,weight("slot_scale")+m*4,kLcRank});
            if (hs) {
                add("hs",groups,HsBoundKA{b.head_q,logits+m*vocab.count*4,weight("lc_out"),low,hd,corr,upper,thr,vocab.count,0});
                add("hs",kHsPickGroups,HsPickKA{b.output,hd,corr,upper,thr,best,vocab.count,vocab.begin});
            } else add("vj_hy41_draft_head",groups,HeadKA{logits+m*vocab.count*4,weight("lc_out"),low,best,vocab.count,vocab.begin});
            add("vj_hy41_draft_conf",1,ConfKA{weight("conf_w"),weight("conf_b"),hd,low,confidence+m*4});
            add("pick",0,PickKA{best,hs?kHsPickGroups:groups,m});
        }
    }
};
} // namespace vegajet::hy41::draft
