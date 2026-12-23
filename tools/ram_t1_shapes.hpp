// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_iq1m_loader.hpp"
#include <algorithm>

namespace vegajet::ds41_iq1m {
// This diagnostic targets just the verified 1214 GSQ-RCO allocation. The
// generic runtime accepts missing tensors for small synthetic test models;
// never silently disable an attention site, Engram gate or router here.
template<class Reader>
bool t1_shapes(const Reader& g,std::string& err) {
    const auto& m=g.meta();
    if (m.vocab_size!=129280 || m.hidden!=5120 || m.n_layers!=40 || m.n_experts!=384 ||
        m.top_k!=6 || m.expert_ff!=2304 || m.expert_gating_func!=4 || m.expert_weights_scale!=1.5 ||
        !m.expert_weights_norm || m.hc_sinkhorn_iters!=20 || m.compress_ratios.size()<40 ||
        m.kv_source_layers!=std::vector<uint32_t>{2,8,14,20} ||
        m.idx_source_layers!=std::vector<uint32_t>{2,8,14,20,24,28,32,36} ||
        m.ple_layers!=std::vector<uint32_t>{1,14}) {
        err="wrong 1214 metadata"; return false;
    }
    using T=GgmlType;
    auto check=[&](const std::string& name,T kind,std::initializer_list<uint64_t> ne) {
        auto t=g.find_tensor(name);
        if (!t || t->type!=uint32_t(kind) || t->n_dims!=ne.size() || !std::equal(ne.begin(),ne.end(),&t->ne[0])) {
            err="missing or wrong 1214 shape/type: "+name; return false;
        }
        return true;
    };
    if (!check("token_embd.weight",T::Q5_K,{5120,129280}) || !check("output.weight",T::Q5_K,{5120,129280}) ||
        !check("output_norm.weight",T::F32,{5120})) return false;
    for (unsigned l=0;l<40;l++) {
        std::string p="blk."+std::to_string(l)+".";
        if (m.compress_ratios[l]!=(l<2?0:l<20?2:1) || m.swiglu_clamp_exp.size()<=l ||
            m.swiglu_clamp_shexp.size()<=l || m.swiglu_clamp_exp[l]!=10 || m.swiglu_clamp_shexp[l]!=10) {
            err="wrong clamp or compression: "+p; return false;
        }
        for (std::string site:{"attn","ffn"}) {
            auto h=p+"hc_"+site;
            if (!check(p+site+"_norm.weight",T::F32,{5120}) || !check(h+"_fn.weight",T::F32,{20480,24}) ||
                !check(h+"_scale.weight",T::F32,{3}) || !check(h+"_base.weight",T::F32,{24})) return false;
        }
        if (!check(p+"attn_q_a.weight",T::Q8_0,{5120,1280}) || !check(p+"attn_kv.weight",T::Q8_0,{5120,512}) ||
            !check(p+"attn_q_a_norm.weight",T::F32,{1280}) || !check(p+"attn_kv_a_norm.weight",T::F32,{512}) ||
            !check(p+"attn_q_b.weight",T::Q5_K,{1280,32768}) || !check(p+"attn_sinks.weight",T::F32,{64}) ||
            !check(p+"attn_output_a.weight",T::Q5_K,{4096,1024,8}) || !check(p+"attn_output_b.weight",T::Q5_K,{8192,5120}) ||
            !check(p+"ffn_gate_inp.weight",T::BF16,{5120,384}) || !check(p+"exp_probs_b.bias",T::F32,{384}) ||
            !check(p+"ffn_gate_shexp.weight",T::Q5_K,{5120,2304}) || !check(p+"ffn_up_shexp.weight",T::Q5_K,{5120,2304}) ||
            !check(p+"ffn_down_shexp.weight",T::Q5_K,{2304,5120})) return false;
        if ((l==1 || l==14) && (!check(p+"engram_gate.weight",T::F32,{5120,4}) ||
            !check(p+"engram_kv.weight",T::Q5_K,{6144,25600}))) return false;
        if (std::binary_search(m.kv_source_layers.begin(),m.kv_source_layers.end(),l)) {
            if (!check(p+"attn_compressor_kv.weight",T::BF16,{5120,512}) ||
                (l!=20 && !check(p+"attn_compressor_gate.weight",T::BF16,{5120,512})) ||
                !check(p+"attn_compressor_norm.weight",T::F32,{512}) ||
                !check(p+"indexer.attn_k.weight",T::BF16,{512,128}) || !check(p+"indexer.k_norm.weight",T::F32,{128})) return false;
        }
        if (std::binary_search(m.idx_source_layers.begin(),m.idx_source_layers.end(),l) &&
            (!check(p+"indexer.attn_q_b.weight",T::BF16,{1280,4096}) || !check(p+"indexer.proj.weight",T::BF16,{5120,32}))) return false;
    }
    return true;
}
} // namespace vegajet::ds41_iq1m
