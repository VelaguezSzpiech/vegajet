// SPDX-License-Identifier: AGPL-3.0-only
#include "tools/ram_t1_shapes.hpp"
#include <cassert>
using namespace vegajet;
using namespace vegajet::ds41_iq1m;
// Exercise the pre-device refusal path without opening any shard.
struct Shapes {
    ModelMeta m;
    std::unordered_map<std::string,GgufTensorInfo> table;
    auto& meta() const { return m; }
    const GgufTensorInfo* find_tensor(const std::string& n) const {
        auto it=table.find(n); return it==table.end()?nullptr:&it->second;
    }
    void add(std::string n,unsigned type,unsigned cols,unsigned rows=0,unsigned groups=0) {
        auto& t=table[n]; t.type=type; t.n_dims=groups?3:rows?2:1;
        t.ne[0]=cols; t.ne[1]=rows; t.ne[2]=groups;
    }
    Shapes() {
        m.vocab_size=129280; m.hidden=5120; m.n_layers=40; m.n_experts=384; m.top_k=6;
        m.expert_ff=2304; m.expert_gating_func=4; m.expert_weights_scale=1.5; m.expert_weights_norm=true;
        m.hc_sinkhorn_iters=20; m.kv_source_layers={2,8,14,20}; m.idx_source_layers={2,8,14,20,24,28,32,36};
        m.ple_layers={1,14}; m.swiglu_clamp_exp.assign(40,10); m.swiglu_clamp_shexp=m.swiglu_clamp_exp;
        add("output.weight",13,5120,129280); add("output_norm.weight",0,5120); add("token_embd.weight",13,5120,129280);
        for (unsigned l=0;l<40;l++) {
            m.compress_ratios.push_back(l<2?0:l<20?2:1);
            auto p="blk."+std::to_string(l)+".";
            for (std::string s:{"attn","ffn"}) {
                add(p+s+"_norm.weight",0,5120);
                add(p+"hc_"+s+"_base.weight",0,24); add(p+"hc_"+s+"_fn.weight",0,20480,24);
                add(p+"hc_"+s+"_scale.weight",0,3);
            }
            add(p+"attn_q_a.weight",8,5120,1280); add(p+"attn_q_b.weight",13,1280,32768);
            add(p+"attn_q_a_norm.weight",0,1280); add(p+"attn_kv_a_norm.weight",0,512);
            add(p+"attn_kv.weight",8,5120,512); add(p+"attn_sinks.weight",0,64);
            add(p+"attn_output_a.weight",13,4096,1024,8); add(p+"attn_output_b.weight",13,8192,5120);
            add(p+"ffn_gate_inp.weight",30,5120,384); add(p+"exp_probs_b.bias",0,384);
            add(p+"ffn_gate_shexp.weight",13,5120,2304); add(p+"ffn_up_shexp.weight",13,5120,2304);
            add(p+"ffn_down_shexp.weight",13,2304,5120);
            if (l==1 || l==14) {add(p+"engram_gate.weight",0,5120,4); add(p+"engram_kv.weight",13,6144,25600);}
            if (l==2 || l==8 || l==14 || l==20) {
                add(p+"attn_compressor_kv.weight",30,5120,512); add(p+"attn_compressor_norm.weight",0,512);
                if (l<20) add(p+"attn_compressor_gate.weight",30,5120,512);
                add(p+"indexer.k_norm.weight",0,128); add(p+"indexer.attn_k.weight",30,512,128);
            }
            if ((l<20 && l%6==2) || (l>=20 && l%4==0)) {
                add(p+"indexer.proj.weight",30,5120,32); add(p+"indexer.attn_q_b.weight",30,1280,4096);
            }
        }
    }
};
int main() {
    Shapes g;
    std::string err;
    assert(t1_shapes(g,err));
    for (auto& item:g.table) {
        ++item.second.ne[0];
        assert(!t1_shapes(g,err) && err.find(item.first)!=std::string::npos);
        --item.second.ne[0];
    }
    g.m.swiglu_clamp_exp.clear(); assert(!t1_shapes(g,err));
}
