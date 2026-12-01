// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/lower/model.hpp"
#include <cmath>
#include <set>
#include <stdexcept>

namespace universal::lower {
namespace {
void require(bool ok, const std::string& reason) {
    if (!ok) throw std::invalid_argument("lower: " + reason);
}
class Builder {
    const ModelDesc& model;
    GraphBuilder b;
    Lowered result;
    std::map<std::string,ValueId> bound;
    std::set<std::string> used;
    int32_t layer = -1;
public:
    explicit Builder(const ModelDesc& m) : model(m) {}
    ValueId weight(const std::string& role, Dims shape) {
        auto it = model.tensors.find(role);
        require(it != model.tensors.end(), "missing tensor " + role);
        require(it->second.shape == shape, "tensor axes " + role);
        used.insert(role);
        auto old = bound.find(role);
        if (old != bound.end()) return old->second;
        auto id = b.weight(role,shape);
        try { result.weights.emplace(id,decode_tensor(it->second)); }
        catch (const std::invalid_argument& e) { throw std::invalid_argument(role + ": " + e.what()); }
        bound.emplace(role,id); return id;
    }
    ValueId op(OpKind kind, std::vector<ValueId> ins, Dims shape,
               const std::string& role, OpAttrs attrs = NoAttrs{}) {
        auto out = b.value(role,DType::F32,std::move(shape));
        b.node(kind,std::move(ins),{out},attrs,role,layer); return out;
    }
    ValueId view(ValueId x, Dims shape, const std::string& role) {
        return op(OpKind::View,{x},std::move(shape),role);
    }
    ValueId norm(ValueId x, const std::string& role, Dims shape, uint32_t width) {
        return op(OpKind::RMSNorm,{x,weight(role+".weight",{width})},std::move(shape),role,NormAttrs{model.config.rms_norm_eps});
    }
    ValueId projection(ValueId x, const std::string& role, uint32_t m, uint32_t n, uint32_t k,
                       bool bias = false, ValueId ids = UINT32_MAX) {
        auto experts = model.config.num_local_experts;
        auto slots = model.config.num_experts_per_tok;
        bool routed = ids != UINT32_MAX;
        Dims shape = routed ? Dims{m,slots,n} : Dims{m,n};
        auto w = weight(role+".weight",routed ? Dims{experts,n,k} : Dims{n,k});
        auto y = routed ? op(OpKind::ExpertLinear,{x,ids,w},shape,role+".linear") :
                          op(OpKind::Linear,{x,w},shape,role+".linear");
        if (bias) {
            auto v = weight(role+".bias",routed ? Dims{experts,n} : Dims{n});
            y = op(OpKind::Bias,routed ? std::vector<ValueId>{y,v,ids} : std::vector<ValueId>{y,v},shape,role+".bias_add");
        }
        return y;
    }
    Lowered build(uint32_t t) {
        const auto& c = model.config;
        bool oss = c.model_type == "gpt_oss", moe = c.num_local_experts != 0;
        require(c.model_type == "llama" || c.model_type == "qwen2" || c.model_type == "qwen3_moe" || c.model_type == "mixtral" || oss, "unsupported model_type");
        require(t && c.hidden_size && c.intermediate_size && c.num_hidden_layers && c.vocab_size &&
                c.num_attention_heads && c.num_key_value_heads && c.head_dim, "zero geometry");
        require(c.num_hidden_layers <= INT32_MAX && c.num_attention_heads % c.num_key_value_heads == 0 &&
                uint64_t(c.num_attention_heads)*c.head_dim <= UINT32_MAX &&
                uint64_t(c.num_key_value_heads)*c.head_dim <= UINT32_MAX, "GQA geometry/overflow");
        require(c.head_dim % 2 == 0 && std::isfinite(c.rope_theta) && c.rope_theta > 0 &&
                std::isfinite(c.rms_norm_eps) && c.rms_norm_eps > 0, "norm/RoPE parameters");
        require(c.rope_scaling == "default", "unsupported RoPE scaling " + c.rope_scaling);
        require(moe == (c.model_type == "qwen3_moe" || c.model_type == "mixtral" || oss), "family/expert mismatch");
        require(moe ? c.num_experts_per_tok && c.num_experts_per_tok <= c.num_local_experts : !c.num_experts_per_tok, "top-k range");
        require(c.sliding_layers.empty() || c.sliding_layers.size() == c.num_hidden_layers, "layer schedule length");
        require(!oss || (c.sliding_layers.size() == c.num_hidden_layers && c.sliding_window && c.attention_bias &&
                         c.norm_topk_prob && !c.qk_norm), "gpt_oss requires schedule/window/biases/normalized router");
        require(c.model_type != "mixtral" || c.norm_topk_prob, "Mixtral requires top-k renormalization");
        require(c.model_type != "qwen3_moe" || c.qk_norm, "Qwen3-MoE requires QK RMSNorm");
        for (bool sliding : c.sliding_layers) require(!sliding || c.sliding_window, "sliding layer without window");
        b.graph.family = moe ? Family::PureMoE : Family::DenseGQA;
        result.tokens = b.value("tokens",DType::U32,{t},Storage::Input);
        result.positions = b.value("positions",DType::U32,{t},Storage::Input);
        auto embedding = weight("token_embd.weight",{c.vocab_size,c.hidden_size});
        ValueId x = op(OpKind::Embed,{result.tokens,embedding},{t,c.hidden_size},"embedding");
        for (uint32_t l = 0; l < c.num_hidden_layers; ++l) {
            layer = static_cast<int32_t>(l); const std::string p = "blk."+std::to_string(l)+".";
            Dims hidden{t,c.hidden_size};
            auto z = norm(x,p+"attn_norm",hidden,c.hidden_size);
            auto q = projection(z,p+"attn_q",t,c.num_attention_heads*c.head_dim,c.hidden_size,c.attention_bias);
            auto k = projection(z,p+"attn_k",t,c.num_key_value_heads*c.head_dim,c.hidden_size,c.attention_bias);
            auto v = projection(z,p+"attn_v",t,c.num_key_value_heads*c.head_dim,c.hidden_size,c.attention_bias);
            Dims qs{t,c.num_attention_heads,c.head_dim}, ks{t,c.num_key_value_heads,c.head_dim};
            q = view(q,qs,p+"q.heads"); k = view(k,ks,p+"k.heads"); v = view(v,ks,p+"v.heads");
            if (c.qk_norm) {
                q = norm(q,p+"attn_q_norm",qs,c.head_dim); k = norm(k,p+"attn_k_norm",ks,c.head_dim);
            }
            RopeAttrs rope{c.head_dim,c.rope_theta,true,c.rope};
            q = op(OpKind::RoPE,{q,result.positions},qs,p+"q.rope",rope);
            k = op(OpKind::RoPE,{k,result.positions},ks,p+"k.rope",rope);
            AttentionAttrs attention{1/std::sqrt(float(c.head_dim)),true,0,
                !c.sliding_layers.empty() && c.sliding_layers[l] ? c.sliding_window : 0,oss};
            std::vector<ValueId> ins{q,k,v};
            if (oss) ins.push_back(weight(p+"attn_sinks",{c.num_attention_heads}));
            auto att = op(OpKind::AttentionGQA,ins,qs,p+"attention",attention);
            att = view(att,{t,uint64_t(c.num_attention_heads)*c.head_dim},p+"context");
            att = projection(att,p+"attn_output",t,c.hidden_size,c.num_attention_heads*c.head_dim,oss && c.attention_bias);
            x = op(OpKind::ResidualAdd,{x,att},hidden,p+"attn_residual");
            z = norm(x,p+"ffn_norm",hidden,c.hidden_size);
            ValueId ids = UINT32_MAX, probabilities = UINT32_MAX;
            if (moe) {
                auto scores = projection(z,p+"ffn_gate_inp",t,c.num_local_experts,c.hidden_size,oss);
                ids = b.value(p+"route.ids",DType::U32,{t,c.num_experts_per_tok});
                probabilities = b.value(p+"route.probs",DType::F32,{t,c.num_experts_per_tok});
                b.node(OpKind::MoERouter,{scores},{ids,probabilities},RouterAttrs{c.num_experts_per_tok,c.norm_topk_prob},p+"router",layer);
            }
            std::string suffix = moe ? "_exps" : "";
            auto gate = projection(z,p+"ffn_gate"+suffix,t,c.intermediate_size,c.hidden_size,oss,ids);
            auto up = projection(z,p+"ffn_up"+suffix,t,c.intermediate_size,c.hidden_size,oss,ids);
            Dims fshape = moe ? Dims{t,c.num_experts_per_tok,c.intermediate_size} : Dims{t,c.intermediate_size};
            auto activation = c.activation;
            activation.kind = oss ? Activation::GptOss : Activation::SwiGLU;
            auto act = op(OpKind::ActMul,{gate,up},fshape,p+"activation",activation);
            auto ff = projection(act,p+"ffn_down"+suffix,t,c.hidden_size,c.intermediate_size,oss,ids);
            if (moe) ff = op(OpKind::ExpertCombine,{ff,probabilities},hidden,p+"expert_combine");
            x = op(OpKind::ResidualAdd,{x,ff},hidden,p+"ffn_residual");
        }
        layer = -1;
        x = norm(x,"output_norm",{t,c.hidden_size},c.hidden_size);
        auto head = c.tie_word_embeddings ? embedding : weight("output.weight",{c.vocab_size,c.hidden_size});
        result.logits = op(OpKind::Linear,{x,head},{t,c.vocab_size},"logits");
        for (const auto& entry : model.tensors) require(used.count(entry.first), "unconsumed/unsupported tensor " + entry.first);
        result.graph = b.finish({result.logits}); return std::move(result);
    }
};
} // namespace
Lowered lower_model(const ModelDesc& model, uint32_t sequence) { return Builder(model).build(sequence); }
} // namespace universal::lower
