// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_iq1m_index.hpp"
#include "core/ds41_iq1m_runtime.hpp"
#include "ram_t1_clock.hpp"
#include <array>
#include <cmath>
#include <fstream>

namespace vegajet::ds41_iq1m {
// T1 only. The BF16 router receives exactly the normalized FFN hidden row
// saved as `x` by the oracle. Tap the public backend ABI, without guessing
// stream offsets inside the engine. Keep the two FFN phases asynchronous.
class T1Trace final: public ComputeBackend {
    ComputeBackend& b;
    std::array<uint64_t,40> router{};
    unsigned seen=0;
    std::ofstream file,delta;
    std::array<float,5120> sum{};
    unsigned parts=0;
    bool good=true;
    ram::Tier* timed=nullptr;
    using Slots=std::vector<ds41_iq1m_abi::IqSlotDesc>;
    CsaMode effective(CsaMode m) const {
        return paired && timed && m==CsaMode::check ? CsaMode::device : m;
    }
    using Time=T1Clock::Clock::time_point;
    template<class Fn> bool track(uint64_t& ns,Fn call,Time* began=nullptr,Time* ended=nullptr) {
        auto start=T1Clock::Clock::now();
        if (!good || !call()) return good=false;
        auto end=T1Clock::Clock::now();
        if (began) *began=start;
        if (ended) *ended=end;
        ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-start).count();
        return true;
    }
  public:
    explicit T1Trace(ComputeBackend& backend):b(backend) {}
    bool paired=false; // paired survey: local scalar checks ONLY during capture
    struct PrefixTimes {
        uint64_t csa=0,hc=0,publish=0,select=0;
        // HC-return to attention-entry gap, excluding all index sites. Reuse
        // existing stamps; no additional clock reads in timed steps.
        uint64_t gap=0;
        unsigned sites=0;
        Time last_input{};
    } prefix;
    CsaMode index_mode() const override { return effective(b.index_mode()); }
    void reset_index() override { b.reset_index(); }
    bool publish_keys(unsigned l,unsigned i,unsigned n,const uint8_t* p) override {
        return track(prefix.publish,[&]{return b.publish_keys(l,i,n,p);});
    }
    bool select_keys(unsigned l,unsigned n,const float* q,const float* w,int32_t* ids) override {
        return track(prefix.select,[&]{return b.select_keys(l,n,q,w,ids);});
    }
    CsaMode hc_mode() const override { return effective(b.hc_mode()); }
    bool peer_post() const override { return b.peer_post(); }
    bool input_chain() const override { return b.input_chain(); }
    bool prepare_window() const override { return b.prepare_window(); }
    bool ffn_chain() const override { return b.ffn_chain(); }
    bool ffn_begin_hc() override { return good && b.ffn_begin_hc(); }
    bool hc_pre(const HcSite& h) override {
        if (!track(prefix.hc,[&]{return b.hc_pre(h);},nullptr,h.inputs?&prefix.last_input:nullptr)) return false;
        if (!h.router) return true;
        // Router time is now inside HC, not a second dense submission.
        auto end=T1Clock::Clock::now();
        if (timed && !clock.dense(end,end,false,true)) return good=false;
        return capture(h.router,h.y,h.logits);
    }
    bool capture(uint64_t w,const float* x,const float* y) {
        if (w!=router[seen%40]) return good=false;
        if (!timed) {
            for (unsigned j=0;j<384;j++) if (!std::isfinite(y[j])) return good=false;
            for (unsigned j=0;j<5120;j++) if (!std::isfinite(x[j])) return good=false;
            if (!file.write(reinterpret_cast<const char*>(x),5120*sizeof(float))) return good=false;
        }
        ++seen;
        return true;
    }
    CsaMode csa_mode() const override { return effective(b.csa_mode()); }
    CsaMode chain_mode() const override { return effective(b.chain_mode()); }
    bool attention(const CsaFrame& f) override {
        Time start;
        if (!track(prefix.csa,[&]{return b.attention(f);},&start)) return false;
        if (prefix.last_input!=Time{} && f.inv_freq && IndexState::source(f.layer)<0 &&
            hc_mode()==CsaMode::device) {
            prefix.gap+=std::chrono::duration_cast<std::chrono::nanoseconds>(start-prefix.last_input).count();
            ++prefix.sites;
        }
        prefix.last_input={};
        return true;
    }
    T1Clock clock;
    bool open(const AdoptedImage& a,const std::string& path,ram::Tier* timing=nullptr) {
        for (unsigned l=0;l<40;l++) {
            auto it=a.dense.find("blk."+std::to_string(l)+".ffn_gate_inp.weight");
            if (it==a.dense.end() || !(router[l]=it->second.handle[0])) return false;
        }
        return reset(path,timing);
    }
    bool reset(const std::string& path,ram::Tier* timing) {
        if (file.is_open()) file.close();
        if (delta.is_open()) delta.close();
        if (!file.good() || !delta.good() || !good || (parts && parts!=3*seen)) return false;
        parts=seen=0;
        timed=timing;
        if (!timed) file.open(path,std::ios::binary);
        return file.good();
    }
    bool record_delta(const std::string& path) {
        if (timed || seen || delta.is_open()) return false;
        delta.open(path,std::ios::binary);
        return delta.good();
    }
    bool step(unsigned end) const {
        return good && seen==end*40 && file.good() && (!delta.is_open() || (parts==seen*3 && delta.good()));
    }
    bool close() {
        if (!timed) file.close();
        if (delta.is_open()) delta.close();
        return file.good() && delta.good() && good;
    }
    // This path must never attempt an extra upload or silently use M>1 Q8.
    uint64_t upload_dense(uint32_t,const void*,size_t) override {good=false;return 0;}
    void* upload_resident_expert(uint32_t,const void*,size_t) override {good=false;return nullptr;}
    void* alloc_cold_host(size_t) override {good=false;return nullptr;}
    bool run_routed_batch(uint32_t,uint32_t,const LayerPlan&,uint32_t,const float*,
                          const std::vector<ds41_iq1m_abi::IqBatchTask>&,bool,float*) override {return good=false;}
    bool run_dense_gemv(uint32_t r,uint32_t t,uint64_t w,uint32_t n,uint32_t k,uint32_t m,
                        const float* x,bool add,float* y) override {
        auto a=T1Clock::Clock::now();
        if (!good || !b.run_dense_gemv(r,t,w,n,k,m,x,add,y)) return good=false;
        bool gate=n==384 && k==5120;
        if (gate && (r || t!=uint32_t(GgmlType::BF16) || m!=1 || add)) return good=false;
        if (gate && ffn_chain()) return seen && hc_mode()==CsaMode::check && w==router[(seen-1)%40];
        if (timed && !clock.dense(a,T1Clock::Clock::now(),false,gate)) return good=false;
        return !gate || capture(w,x,y);
    }
    bool run_dense_tp3_parallel(const Tp3DenseOp* ops,uint32_t count) override {
        auto a=T1Clock::Clock::now();
        return good && b.run_dense_tp3_parallel(ops,count) && (!timed || clock.dense(a,T1Clock::Clock::now(),true,false));
    }
    bool run_shared_expert(uint32_t r,uint64_t g,uint64_t u,uint64_t d,uint32_t i,uint32_t h,
                           float c,uint32_t m,const float* x,bool add,float* y) override {
        return good && b.run_shared_expert(r,g,u,d,i,h,c,m,x,add,y);
    }
    bool run_routed_m1(uint32_t r,uint32_t l,const LayerPlan& p,const float* x,const Slots& s,bool add,float* y) override {
        return good && b.run_routed_m1(r,l,p,x,s,add,y);
    }
    bool sync_rank(uint32_t r) override {return b.sync_rank(r);}
    bool supports_async_ffn() const override {return b.supports_async_ffn();}
    bool ffn_begin_async(uint32_t r,uint32_t h,const float* x) override {return good && b.ffn_begin_async(r,h,x);}
    bool ffn_enqueue_shared(uint32_t r,uint64_t g,uint64_t u,uint64_t d,uint32_t i,uint32_t h,float c) override {
        return b.ffn_enqueue_shared(r,g,u,d,i,h,c);
    }
    bool ffn_enqueue_routed_m1(uint32_t r,uint32_t l,const LayerPlan& p,const Slots& s,bool add,bool cold) override {
        return b.ffn_enqueue_routed_m1(r,l,p,s,add,cold);
    }
    bool ffn_enqueue_download(uint32_t r,uint32_t h) override {return b.ffn_enqueue_download(r,h);}
    bool ffn_submit_async(uint32_t r) override {return b.ffn_submit_async(r);}
    bool ffn_wait_read(uint32_t r,uint32_t h,float* y) override {
        auto a=T1Clock::Clock::now();
        if (!b.ffn_wait_read(r,h,y)) return false;
        if (timed) return clock.read(r,a,T1Clock::Clock::now(),r==2?timed->stats():ram::Stats{});
        if (delta.is_open()) {
            // Mirror the host reduction exactly, without changing its inputs.
            if (h!=sum.size() || r!=parts%3 || seen!=1+parts/3) return good=false;
            for (unsigned j=0;j<h;j++) sum[j]=r?sum[j]+y[j]:y[j];
            ++parts;
            if (r==2 && !delta.write(reinterpret_cast<const char*>(sum.data()),h*sizeof(float))) return good=false;
        }
        return true;
    }
};
} // namespace vegajet::ds41_iq1m
