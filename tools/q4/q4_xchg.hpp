// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <array>
#include <vector>
#include "ops/kernels/q4/q4_abi_xchg.hpp"

namespace vegajet::q4 {
// Gather the source bytes rather than building two float arrays. Wide
// verify is opt-in; prefill and drafting retain their old input paths.
struct RawInputs {
    static bool provisioned() {
        static const bool have=std::getenv("VJ_Q4_RAW_INPUTS")!=nullptr;
        return have;
    }
    template<class Tables> static bool use(const Tables& h,unsigned M,bool single,bool verify,bool logits,bool nudge) {
        if (!provisioned() || M<=8 || !logits || nudge || !h.tok_is_iq4_nl ||
            !h.has_ple || !h.ple_is_q8_0 || !h.ple_mmap_ptr) return false;
        if (verify) {
            const char* v=std::getenv("VJ_Q4_GTT_VERIFY");
            const char* g=std::getenv("VJ_Q4_GTT_INPUTS");
            if (!v || std::strcmp(v,"1") || !g || std::strcmp(g,"1") || M>kHostSlots) return false;
        } else if (!single) return false;
        const char* s=std::getenv("VJ_Q4_RAW_INPUTS");
        return s && !std::strcmp(s,"1");
    }
    std::vector<uint8_t> data;
    template<class Tables, class Batch, class History, class Pool, class Inputs>
    void gather(const Tables& h,const Batch& batch,History& hist,Pool& pool,bool parallel,Inputs& in) {
        auto& rows=in.rows;
        const size_t M=batch.size();
        data.resize(M*kInputBytes);
        in.ids.resize(M);
        rows.resize(M);
        for (size_t m=0;m<M;++m) {
            in.ids[m]=batch[m].token;
            auto& seq=hist[batch[m].seq_id];
            rows[m]=h.ple_rows(batch[m].token,seq);
            seq.push_back(batch[m].token);
        }
        const unsigned parts=parallel ? std::min(unsigned(M),pool.size()+1u) : 1;
        auto copy=[&](unsigned i) {
            size_t begin=M*i/parts,end=M*(i+1)/parts;
            for (size_t m=begin;m<end;m++) for (auto r:rows[m]) {
                auto* p=h.ple_mmap_ptr+size_t(r)*136;
                __builtin_prefetch(p); __builtin_prefetch(p+64); __builtin_prefetch(p+128);
            }
            for (size_t m=begin;m<end;m++) {
                auto* dst=data.data()+m*kInputBytes;
                unsigned tok=unsigned(batch[m].token);
                if (tok<h.vocab) std::memcpy(dst,h.tok_raw.data()+size_t(tok)*kInputTokenBytes,kInputTokenBytes);
                else std::memset(dst,0,kInputTokenBytes);
                dst+=kInputTokenBytes;
                for (auto r:rows[m]) {
                    std::memcpy(dst,h.ple_mmap_ptr+size_t(r)*136,136);
                    dst+=136;
                }
            }
        };
        if (parallel) pool.run(parts,copy); else copy(0);
    }
    // Audit and input reuse still see the exact float arrays. Materialize
    // these only after the cards have started, from the now-hot rows.
    template<class Tables, class Inputs>
    static void mirror(const Tables& h,Inputs& in) {
        in.tok.resize(in.ids.size()*kD);
        in.ple.resize(in.ids.size()*kD);
        for (size_t m=0;m<in.ids.size();m++) {
            h.lookup_tok_embd(in.ids[m],in.tok.data()+m*kD);
            h.read_ple(in.rows[m],in.ple.data()+m*kD);
        }
    }
};

// The driver owns this single pinned buffer. All three first launches
// read it; the next step cannot overwrite it until all ranks have returned.
struct SharedInputs {
    uint8_t* pinned=nullptr;
    bool prepared=false;
    std::vector<uint32_t> clean;
    static bool provisioned() {
        static const bool have=std::getenv("VJ_Q4_GTT_INPUTS")!=nullptr;
        return have && RawInputs::provisioned();
    }
    template<class System> void init(System& s) {
        if (provisioned()) pinned=static_cast<uint8_t*>(s.host_alloc(kHostHeader+kHostSlots*kInputBytes+(kHostSlots+1)*4));
    }
    bool use(bool raw,unsigned M) const {
        if (!pinned || !raw || M>kHostSlots) return false;
        const char* e=std::getenv("VJ_Q4_GTT_INPUTS");
        return e && !std::strcmp(e,"1");
    }
    void stage(const std::vector<uint32_t>& ids,const std::vector<uint32_t>& pos,const RawInputs& data,
               const std::vector<uint32_t>* starts=nullptr) const {
        std::memcpy(pinned,ids.data(),ids.size()*4);
        std::memcpy(pinned+kHostSlots*4,pos.data(),pos.size()*4);
        std::memcpy(pinned+kHostHeader,data.data.data(),data.data.size());
        if (starts) std::memcpy(pinned+kHostHeader+data.data.size(),starts->data(),starts->size()*4);
    }
    // Only rollback can set a nonzero replay count; a reset or prefix
    // restore can only clear it. A cache miss always checks the real counts.
    void invalidate() { clean.clear(); }
    bool no_replay(bool enabled,const std::vector<uint32_t>& ids) const {
        return enabled && !clean.empty() && ids==clean;
    }
};

// Rearrange only the private descriptors. Repeated slots must retain the
// original serial host updates, so decline such a batch before changing it.
struct BackBatch {
    static bool provisioned() {
        static const bool have=std::getenv("VJ_Q4_BACK_BATCH")!=nullptr;
        return have;
    }
    template<class Chats> static bool eligible(const Chats& chats,bool prepared) {
        if (prepared || !provisioned() || chats.size()<4 || chats.size()>kBackSlots) return false;
        const char* e=std::getenv("VJ_Q4_BACK_BATCH");
        if (!e || std::strcmp(e,"1")) return false;
        for (size_t i=0;i<chats.size();i++) for(size_t j=0;j<i;j++)
            if (chats[i].sid==chats[j].sid) return false;
        return true;
    }
    template<class Rank> static bool fits(const Rank& r) {
        const unsigned dim=(2*r.w.shard.lin_qk+r.w.shard.lin_v)*kLinHeadDim;
        return !r.lin_cache.empty() && r.lin_cache.size()<=kBackLayers && dim && !(dim%256);
    }
    template<class Chats,class Rank> static BackBatchKA pack(const Chats& chats,const Rank& r,bool ple) {
        BackBatchKA a{};
        a.pend=uint64_t(r.d_pend_n);
        a.count=unsigned(chats.size());
        a.layers=unsigned(r.lin_cache.size());
        a.dim=(2*r.w.shard.lin_qk+r.w.shard.lin_v)*kLinHeadDim;
        for (unsigned i=0;i<a.layers;i++) {
            a.dst[i]=r.lin_cache[i].conv; a.snap[i]=r.lin_cache[i].conv_snap;
        }
        if (ple) { a.dst[a.layers]=r.ple_conv_cache; a.snap[a.layers]=r.ple_conv_snap; }
        unsigned tail=a.count;
        for (const auto& c:chats) {
            unsigned i=c.keep<c.len ? a.cuts++ : --tail;
            a.sid[i]=c.sid;
            a.meta[i]=c.keep|(((c.pos0+c.keep)&3u)<<8);
        }
        return a;
    }
    static unsigned groups(const BackBatchKA& a) {
        return a.cuts ? std::max(1u,(a.layers*a.dim+(a.dst[a.layers]?kHcDim:0))/256u) : 1;
    }
};

// Fixed for the process. The untagged allocation has exactly one format,
// including during prefill, retries and prepared dispatches.
inline bool ar_int8_enabled() {
    static const bool enabled = [] {
        const char* s = std::getenv("VJ_Q4_AR_INT8");
        return s && !std::strcmp(s, "1");
    }();
    return enabled;
}

// Set to 0 at startup to provision isolated cells and enable in-load A/B.
inline bool ar_split_provisioned() {
    static const bool have = std::getenv("VJ_Q4_AR_SPLIT") != nullptr;
    return have;
}
inline bool ar_split_enabled() {
    const char* s = std::getenv("VJ_Q4_AR_SPLIT");
    return s && !std::strcmp(s,"1");
}

// Like split: 0 at startup loads the candidate for alternating in one process.
inline bool ar_stripe_provisioned() {
    static const bool have=std::getenv("VJ_Q4_AR_STRIPE")!=nullptr;
    return have;
}
inline bool ar_stripe_enabled() {
    const char* s=std::getenv("VJ_Q4_AR_STRIPE");
    return ar_stripe_provisioned() && s && !std::strcmp(s,"1");
}

// Startup 0 provisions the early sender for an in-process A/B.
inline bool ar_early_provisioned() {
    static const bool have=std::getenv("VJ_Q4_AR_EARLY")!=nullptr;
    return have;
}
inline bool ar_early_enabled() {
    if (!ar_early_provisioned() || !ar_split_enabled() || !ar_stripe_enabled()) return false;
    const char* s=std::getenv("VJ_Q4_AR_EARLY");
    return s && !std::strcmp(s,"1");
}
// Rows already sent by the linear output producer, relative to this slice.
inline unsigned early_prefix(unsigned M,unsigned first) {
    const unsigned end=(M-1u)&~7u;
    return end>first ? std::min(32u,end-first) : 0u;
}

// Keep at most 128 groups live. A group can wait for another stream's
// sender, so a single grid of 4*96 groups risks a residency deadlock.
inline ArHcCombineKA ar_slice(ArHcCombineKA ka, uint32_t first) {
    auto& h = ka.hc;
    h.M -= first;
    if (h.M > 32) h.M = 32;
    h.res_hc += first*kHcDim*4u;
    h.block_out += first*kD*4u;
    h.inject += first*kHc*4u;
    h.next_xn += first*kHcDim*4u;
    h.next_xq += first*kHcDim;
    h.next_xd += first*kHcDim/32u*4u;
    h.next_xs += first*kHcDim/32u*4u;
    ka.ar.count = h.M*kD;
    for (unsigned r=0; r<3; ++r) {
        ka.ar.tx[r] += first*1024u;
        ka.ar.rx[r] += first*1024u;
    }
    return ka;
}
} // namespace vegajet::q4
