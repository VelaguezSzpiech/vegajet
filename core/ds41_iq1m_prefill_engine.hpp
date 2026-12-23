// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ds41_iq1m_runtime.hpp"
#include "ds41_iq1m_prefill_ffn.hpp"
#include "ds41_iq1m_prefill_sites.hpp"
#include <cstdlib>
#include <type_traits>
#include "ds41_iq1m_prefill_index.hpp"
#include <chrono>
#ifndef VJ_DS41_CSA_CPU_EMU
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa_common.hpp"
#undef VJ_DS41_CSA_CPU_EMU
#else
#include "ops/kernels/vj_ds41_csa_common.hpp"
#endif

namespace vegajet::ds41_iq1m {
// FP32 reference prefill. The Engram provider must support layer-major
// access to precomputed features. After an error tear down the session.
struct PrefillEngine {
    static constexpr unsigned H=5120;
    static bool pair_enabled() {
        const char* mode=std::getenv("VJ_IQ_PREFILL_PAIR");
        return mode && !std::strcmp(mode,"1");
    }
    struct Times {
        double prepare=0,index=0,attention=0,router=0,ffn=0,post=0,head=0;
    };
    struct Row {
        std::vector<float> hc=std::vector<float>(4*H);
        float pre[4]{1,0,0,0},post[4],comb[16],qa[1280],query[4128];
        int32_t picks[512];
    };
    // Same expression ordering as the host side of forward_m1, including
    // double norm accumulation and (rank0 + rank1) + rank2 before HC.
    static void normalize(const float* x,const float* w,unsigned n,float eps,float* out) {
        double ss=0;
        for (unsigned j=0;j<n;j++) ss+=double(x[j])*x[j];
        float inv=1.f/std::sqrt(float(ss/n)+eps);
        for (unsigned j=0;j<n;j++) out[j]=x[j]*inv*w[j];
    }
    static void post(Row& row,const float* a,const float* b,const float* c) {
        auto* v=row.hc.data(); auto* w=row.comb;
#if defined(__SSE2__) && !defined(__FMA__)
        static const bool vector=[] {
            const char* mode=std::getenv("VJ_IQ_PREFILL_POST");
            return mode && !std::strcmp(mode,"1");
        }();
        if (vector) {
            // No horizontal reduction: each lane follows the scalar rank
            // and stream order. Snapshot all four inputs before overwriting.
            for (unsigned j=0;j<H;j+=4) {
                auto f=_mm_add_ps(_mm_add_ps(_mm_loadu_ps(a+j),_mm_loadu_ps(b+j)),_mm_loadu_ps(c+j));
                auto p=_mm_loadu_ps(v+j),q=_mm_loadu_ps(v+H+j);
                auto r=_mm_loadu_ps(v+2*H+j),s=_mm_loadu_ps(v+3*H+j);
                for (unsigned k=0;k<4;k++) {
                    auto z=_mm_mul_ps(_mm_set1_ps(w[k]),p);
                    z=_mm_add_ps(z,_mm_mul_ps(_mm_set1_ps(w[4+k]),q));
                    z=_mm_add_ps(z,_mm_mul_ps(_mm_set1_ps(w[8+k]),r));
                    z=_mm_add_ps(z,_mm_mul_ps(_mm_set1_ps(w[12+k]),s));
                    _mm_storeu_ps(v+k*H+j,_mm_add_ps(_mm_mul_ps(_mm_set1_ps(row.post[k]),f),z));
                }
            }
            return;
        }
#endif
        for (unsigned j=0;j<H;j++) {
            float f=a[j]+b[j]+c[j];
            float p=v[j],q=v[H+j],r=v[2*H+j],s=v[3*H+j];
            for (unsigned k=0;k<4;k++) v[k*H+j]=row.post[k]*f+
                (w[k]*p+w[4+k]*q+w[8+k]*r+w[12+k]*s);
        }
    }
    template<class Engine,class Backend>
    static bool snapshot(Engine& e,Backend& b,std::vector<uint8_t>& bytes) {
        bytes.clear();
        if (e.layer_h_.size()!=40 || !e.seq_pos_) return false;
        for (unsigned l=0;l<40;l++) {
            auto& h=e.layer_h_[l];
            unsigned n=h.has_comp?e.seq_pos_/h.compress_ratio:0;
            if (h.win_kv.size()!=128*528 || h.cmp_slots_written!=n || h.cmp_kv.size()!=n*288 ||
                h.cmp_ikey.size()!=n*68 || !PrefillKfd::matches(b,l,h.win_kv.data(),std::min(e.seq_pos_,128u),
                    h.cmp_kv.data(),h.cmp_ikey.data(),n)) return false;
            for (const auto* v:{&h.win_kv,&h.cmp_kv,&h.cmp_ikey}) bytes.insert(bytes.end(),v->begin(),v->end());
        }
        return true;
    }
    template<class Engine,class Backend,class Emit>
    static bool step(Engine& e,Backend& b,const RamImage& image,const int32_t* tokens,
                     unsigned pos,unsigned n,bool all_logits,Emit emit,std::string& err,
                     const int32_t* expected_picks=nullptr,Times* times=nullptr) {
        const auto& m=e.plan_.meta;
        auto fail=[&](const std::string& reason){err=reason;return false;};
        if (!tokens || !n || n>64 || pos>1048576-n || pos+n>e.plan_.opt.max_context ||
            !e.loaded_ || e.seq_pos_!=pos || !e.has_mhc_ || e.layer_h_.size()!=40 ||
            &e.backend_!=&b || b.peer_post() || !b.input_chain() || !b.ffn_chain() ||
            b.index_mode()!=ComputeBackend::CsaMode::device || b.hc_mode()!=ComputeBackend::CsaMode::device ||
            b.chain_mode()!=ComputeBackend::CsaMode::device || e.cpu_embd_.empty() ||
            m.hidden!=H || m.n_experts!=384 || m.top_k!=6 || m.n_layers!=40 ||
            m.key_len!=512 || m.q_lora_rank!=1280 || m.rope_dim!=64 || m.sliding_window!=128 ||
            !e.reserve_context_fn_ || !e.engram_provider_fn_ || image.permanent!=e.plan_.resident_mask)
            return fail("invalid TP3 prefill state");
        const float eps=float(m.rms_eps>0?m.rms_eps:1e-20);
        std::vector<Row> rows(n);
        for (unsigned i=0;i<n;i++) {
            auto& hc=rows[i].hc;
            if (unsigned(tokens[i])>=m.vocab_size || !GgufShardSet::decode_embedding_row(tokens[i],m.vocab_size,H,
                e.embd_type_,e.cpu_embd_.data(),hc.data(),&err)) return fail("prefill embedding");
            for (unsigned k=1;k<4;k++) std::copy_n(hc.data(),H,hc.data()+H*k);
        }
        PrefillKfd tx;
        PrefillKfd::Index index;
        if (!e.reserve_context_fn_(pos+n) || !tx.begin(b,pos,n,pos+n) || !index.begin(b,pos,n,pos+n))
            return fail("prefill reservation or cursor");
        e.max_reserved_ctx_=std::max<size_t>(e.max_reserved_ctx_,pos+n);
        std::vector<CsaFrame> frames(n);
        std::vector<float> x(n*H),y(3*n*H);
        float* partial[]={y.data(),y.data()+n*H,y.data()+2*n*H};
        const char* overlap=std::getenv("VJ_IQ_PREFILL_OVERLAP");
        auto residual=[&](unsigned i) noexcept {
            post(rows[i],partial[0]+i*H,partial[1]+i*H,partial[2]+i*H);
        };
        PrefillKfd::Posts queue(residual);
        auto* posts=overlap && !std::strcmp(overlap,"1")?&queue:nullptr;
        auto finish_posts=[&] {
            if (posts) posts->consume();
            else for (unsigned i=0;i<n;i++) residual(i);
        };
        const bool pair=pair_enabled();
        const char* stripe=std::getenv("VJ_IQ_PREFILL_WIDE");
        const bool wide=pair && stripe && !std::strcmp(stripe,"1");
        const char* mode=std::getenv("VJ_IQ_SITES");
        const bool grouped=mode && (!std::strcmp(mode,"1") || !std::strcmp(mode,"hc"));
        const bool grouped_query=grouped && !std::strcmp(mode,"1");
        const char* compact=std::getenv("VJ_IQ_PREFILL_LEAN");
        const bool lean=grouped && compact && !std::strcmp(compact,"1");
        const bool hc8=PrefillKfd::Sites::hc8_enabled();
        if (hc8 && !lean) return fail("prefill HC8 requires grouped lean sites");
        std::vector<HcSite> sites(n);
        std::vector<HcInputs> projections(n);
        std::vector<float> scores(n*384);
        std::vector<RoutedRow> routes(n);
        std::vector<PrefillKfd::Index::Query> queries(n);
        const auto step_id=e.step_counter_++;
        using Clock=std::chrono::steady_clock;
        auto last=Clock::now();
        auto tick=[&](double Times::*field) {
            if (!times) return;
            auto now=Clock::now();
            times->*field+=std::chrono::duration<double,std::micro>(now-last).count();
            last=now;
        };
        for (unsigned l=0;l<40;l++) {
            auto& h=e.layer_h_[l];
            const auto& freq=h.compress_ratio?e.compressed_inv_freq_:e.sliding_inv_freq_;
            const bool source=l==2 || l==8 || l==14 || l==20;
            if (!h.has_hc_attn || !h.has_hc_ffn || !h.has_shexp || !h.has_router || !h.has_attn ||
                h.has_comp!=source || h.has_idx_q!=(IndexState::source(l)>=0) || freq.size()<32 ||
                h.attn_q_a_norm.size()!=1280 || h.attn_kv_a_norm.size()!=512 || h.attn_sinks.size()!=64 ||
                h.win_kv.size()!=CsaFrame::ring_bytes || h.compress_ratio!=(l<2?0u:l<20?2u:1u))
                return fail("prefill layer shape");
            auto site=[&](bool attention) {
                for (unsigned i=0;i<n;i++) {
                    auto& row=rows[i];
                    auto& a=sites[i];
                    // carry has been uploaded before the readback replaces pre.
                    a={attention?h.hc_a:h.hc_f,row.hc.data(),row.pre,m.hc_sinkhorn_iters?m.hc_sinkhorn_iters:20u,
                       float(m.hc_eps>0?m.hc_eps:1e-6),eps,row.pre,row.post,row.comb,x.data()+i*H};
                    if (attention) {
                        auto& inputs=projections[i];
                        inputs.weights[0]=h.attn_q_a; inputs.weights[1]=h.attn_kv;
                        inputs.weights[2]=source?h.comp_kv_w:0;
                        inputs.weights[3]=source && h.compress_ratio==2?h.comp_gate_w:0;
                        a.inputs=&inputs;
                    } else {a.router=h.router_w; a.logits=scores.data()+i*384;}
                    if (!grouped && !b.hc_pre(a)) return false;
                }
                return !grouped || PrefillKfd::Sites::hc(b,sites.data(),n,lean,
                    lean && attention && !source && !h.has_idx_q,hc8);
            };
            const unsigned first=h.cmp_slots_written;
            if (h.has_engram) for (unsigned i=0;i<n;i++)
                if (!e.run_layer_engram_tok(l,tokens[i],pos+i,rows[i].hc,&err)) return false;
            if (!site(true)) return fail("prefill attention HC");
            for (unsigned i=0;i<n;i++) {
                auto& row=rows[i];
                auto& inputs=projections[i];
                normalize(inputs.data,h.attn_q_a_norm.data(),1280,eps,row.qa);
                float kv[512];
                normalize(inputs.data+1280,h.attn_kv_a_norm.data(),512,eps,kv);
                if (grouped_query) {
                    if (source) {
                        // Older runtimes can group HC but cannot defer query work.
                        using Compress=decltype(&Engine::run_layer_csa_compress_and_index);
                        if constexpr (std::is_invocable_v<Compress,Engine&,unsigned,unsigned,float*,float*,
                                                          std::string*,HcInputs*,float*,bool>) {
                            if (!e.run_layer_csa_compress_and_index(l,pos+i,x.data()+i*H,
                                row.qa,&err,&inputs,row.query,true)) return false;
                        } else return fail("prefill requires compressor-only runtime hook");
                    }
                } else if ((source || h.has_idx_q) && !e.run_layer_csa_compress_and_index(l,pos+i,x.data()+i*H,
                           row.qa,&err,&inputs,row.query)) return false;
                queries[i]={row.query,row.query+4096,row.picks};
                for (unsigned j=0;j<32;j++) {
                    const float a=float(pos+i)*freq[j],s=std::sin(a),c=std::cos(a);
                    unsigned k=448+2*j; float u=kv[k],v=kv[k+1];
                    kv[k]=u*c-v*s;kv[k+1]=u*s+v*c;
                }
                vj_csa::window_encode_row(kv,h.win_kv.data()+((pos+i)%128)*528,512);
            }
            if (grouped_query && h.has_idx_q &&
                (h.idx_q_b_type!=uint32_t(GgmlType::BF16) || h.idx_proj_type!=uint32_t(GgmlType::BF16) ||
                 !PrefillKfd::Sites::queries(b,rows.data(),x.data(),pos,n,h.compress_ratio,
                                             h.idx_q_b_w,h.idx_proj_w,freq.data())))
                return fail("prefill index query tile");
            tick(&Times::prepare);
            if (h.has_idx_q) {
                const unsigned appended=source?h.cmp_slots_written-first:0;
                if (source && (h.cmp_slots_written<first || h.cmp_ikey.size()!=68ull*h.cmp_slots_written ||
                               h.cmp_kv.size()!=288ull*h.cmp_slots_written)) return fail("prefill compressor");
                if (!index.select(b,l,appended?h.cmp_ikey.data()+first*68:nullptr,appended,queries.data()))
                    return fail("prefill index");
                if (expected_picks) {
                    unsigned site=0;
                    while (site<8 && PrefillKfd::Index::layers[site]!=l) ++site;
                    if (site==8) return fail("unknown prefill selector");
                    for (unsigned i=0;i<n;i++) if (std::memcmp(expected_picks+(i*8+site)*512,rows[i].picks,2048))
                        return fail("selector mismatch at layer "+std::to_string(l)+" pos "+std::to_string(pos+i));
                }
                h.sel_indices.assign(rows.back().picks,rows.back().picks+512);
            }
            tick(&Times::index);
            for (unsigned i=0;i<n;i++) {
                auto& f=frames[i]; auto& row=rows[i];
                f={}; f.pos=pos+i; f.layer=l; f.inv_freq=freq.data(); f.window=h.win_kv.data();
                if (f.ratio()) {
                    f.visible=(pos+i+1)/f.ratio(); f.selected=std::min(f.visible,512u);
                    if (source && !((pos+i+1)%f.ratio())) f.emitted=h.cmp_kv.data()+(f.visible-1)*288;
                    std::copy_n(row.picks,f.selected,f.indices);
                }
                for (unsigned r=0;r<3;r++) {
                    if (h.attn_group_off[r]+h.attn_groups[r]>8) return fail("prefill group range");
                    f.rank[r]={8*h.attn_groups[r],row.qa,h.attn_sinks.data()+8*h.attn_group_off[r],partial[r]+i*H};
                    f.weight[r]={h.attn_q_b[r],h.attn_o_a[r],h.attn_o_b[r]};
                }
            }
            if (!tx.attention(b,frames.data(),n,posts)) return fail("prefill attention tile");
            tick(&Times::attention);
            finish_posts();
            if (!site(false)) return fail("prefill FFN HC");
            for (unsigned i=0;i<n;i++) {
                if (!e.route_top_k(l,x.data()+i*H,routes[i].ids,routes[i].weights,scores.data()+i*384))
                    return fail("prefill FFN HC or router");
                if (e.routes_ && !e.routes_->row(step_id,l,routes[i].ids,6)) return fail("prefill route trace");
            }
            tick(&Times::router);
            PrefillKfd::Ffn::Shared shared[3];
            for (unsigned r=0;r<3;r++) shared[r]={h.shexp_gate[r],h.shexp_up[r],h.shexp_down[r],h.shexp_inter[r]};
            if (!PrefillKfd::Ffn::run(b,e.tier_,image,l,e.plan_.layers[l],shared,routes.data(),n,x.data(),partial,pair,wide,posts))
                return fail("prefill FFN tile");
            tick(&Times::ffn);
            finish_posts();
            tick(&Times::post);
        }
        if (!index.finish(b) || !tx.finish(b)) return fail("prefill commit");
        std::vector<float> logits;
        for (unsigned i=all_logits?0:n-1;i<n;i++) {
            auto& row=rows[i]; auto* p=row.pre; auto* h=row.hc.data();
            for (unsigned j=0;j<H;j++) x[j]=p[0]*h[j]+p[1]*h[H+j]+p[2]*h[2*H+j]+p[3]*h[3*H+j];
            if (!e.compute_logits(x.data(),logits,&err) || !emit(pos+i,logits)) return false;
        }
        tick(&Times::head);
        e.seq_pos_=pos+n;
        return true;
    }
};
} // namespace vegajet::ds41_iq1m
