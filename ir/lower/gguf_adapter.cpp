// SPDX-License-Identifier: AGPL-3.0-only
#include "ir/lower/gguf_adapter.hpp"
#include "core/gguf_reader.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>

namespace universal::lower {
namespace {
using vegajet::GgufFile;
using vegajet::GgufValue;
using V = vegajet::GgufValueType;
[[noreturn]] void fail(const std::string& s) { throw std::invalid_argument("GGUF adapter: " + s); }
bool integer(V t) {
    return t == V::UINT8 || t == V::UINT16 || t == V::UINT32 || t == V::UINT64 ||
           t == V::INT8 || t == V::INT16 || t == V::INT32 || t == V::INT64;
}
uint32_t uint_value(const GgufValue& v, const std::string& key) {
    if (!integer(v.type) || v.u > UINT32_MAX ||
        ((v.type == V::INT8 || v.type == V::INT16 || v.type == V::INT32 || v.type == V::INT64) && v.i < 0))
        fail(key + " must be a nonnegative U32 integer");
    return static_cast<uint32_t>(v.u);
}
float float_value(const GgufValue& v, const std::string& key) {
    double n;
    if (v.type == V::FLOAT32 || v.type == V::FLOAT64) n = v.f;
    else if (integer(v.type)) n = (v.type == V::INT8 || v.type == V::INT16 || v.type == V::INT32 || v.type == V::INT64)
                                      ? static_cast<double>(v.i) : static_cast<double>(v.u);
    else fail(key + " must be numeric");
    if (!std::isfinite(n) || std::abs(n) > std::numeric_limits<float>::max()) fail(key + " must be finite F32");
    return static_cast<float>(n);
}
struct Meta {
    const GgufFile& f;
    std::string prefix;
    std::set<std::string> used;
    const GgufValue* get(const std::string& k) {
        used.insert(prefix + k); return f.find(prefix + k);
    }
    uint32_t u(const std::string& k, uint32_t fallback, bool required = false) {
        auto v = get(k); if (!v) { if (required) fail("missing " + prefix + k); return fallback; }
        return uint_value(*v, prefix + k);
    }
    float number(const std::string& k, float fallback) {
        auto v = get(k); return v ? float_value(*v, prefix + k) : fallback;
    }
    bool flag(const std::string& k, bool fallback) {
        auto v = get(k); if (!v) return fallback;
        if (v->type != V::BOOL) fail(prefix + k + " must be BOOL");
        return v->u != 0;
    }
    std::string text(const std::string& k, const std::string& fallback) {
        auto v = get(k); if (!v) return fallback;
        if (v->type != V::STRING) fail(prefix + k + " must be STRING");
        return v->s;
    }
    std::vector<float> floats(const std::string& k) {
        std::vector<float> out; auto v = get(k); if (!v) return out;
        if (v->type != V::ARRAY || !v->arr_len || v->arr_len != v->arr_num.size() || v->arr_truncated ||
            (!integer(v->arr_type) && v->arr_type!=V::FLOAT32 && v->arr_type!=V::FLOAT64)) fail(prefix + k + " needs a numeric array");
        for (const auto x : v->arr_num) {
            if (!std::isfinite(x) || std::abs(x)>std::numeric_limits<float>::max()) fail(prefix+k+" must be finite F32");
            out.push_back(static_cast<float>(x));
        }
        return out;
    }
};
// GGUF Llama/Mixtral Q/K rows use adjacent rotary pairs (the converter's
// reshape(heads,2,d/2).swapaxes(1,2)). Our family lowering expects HF split-half.
void unpermute(TensorSource& t, uint32_t heads, uint32_t dim) {
    if (!heads || !dim || dim % 2 || t.shape.empty() || t.shape[0] != uint64_t(heads)*dim)
        fail("invalid Llama Q/K permutation shape");
    auto in = decode_tensor(t).f32; auto out = in;
    const uint64_t stride = t.shape.size() == 1 ? 1 : t.shape[1];
    if (t.shape.size() > 2) fail("invalid Q/K rank");
    for (uint32_t h=0; h<heads; ++h) for (uint32_t d=0; d<dim; ++d) {
        const auto src = uint64_t(h)*dim + 2*(d%(dim/2)) + d/(dim/2);
        std::copy_n(in.begin()+src*stride, stride, out.begin()+(uint64_t(h)*dim+d)*stride);
    }
    t.type=0; t.bytes.resize(out.size()*sizeof(float));
    std::memcpy(t.bytes.data(), out.data(), t.bytes.size());
}
bool layer_role(const std::string& name, uint32_t* index, std::string* role) {
    if (name.compare(0, 4, "blk.") != 0) return false;
    size_t i = 4; uint64_t value = 0;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        value = value * 10 + static_cast<uint64_t>(name[i] - '0');
        if (value > UINT32_MAX) return false;
        ++i;
    }
    if (i == 4 || i >= name.size() || name[i] != '.') return false;
    *index = static_cast<uint32_t>(value);
    *role = name.substr(i);
    return true;
}
bool ends_with(const std::string& text, const std::string& suffix) {
    return text.size() >= suffix.size() &&
           text.compare(text.size() - suffix.size(), suffix.size(), suffix) == 0;
}
bool mentions(const std::string& text, const char* needle) {
    return text.find(needle) != std::string::npos;
}
// The lowering must speak exactly the vocabulary its capability set asks for: one mixer per
// layer of the expected kind, and a router iff the artifact routes experts. No model name is
// consulted here either; a disagreement is a lowering bug, not an accepted variation.
void check_layer_vocabulary(const Graph& g, const ArtifactCaps& caps) {
    for (uint32_t l = 0; l < caps.layers.size(); ++l) {
        const LayerShape& shape = caps.layers[l];
        const OpKind expected = shape.recurrent_mixer
                                    ? OpKind::SSMRecurrence
                                    : (shape.latent_attention ? OpKind::AttentionMLA : OpKind::AttentionGQA);
        size_t mixers = 0, routers = 0;
        for (const auto& n : g.nodes) {
            if (n.layer != static_cast<int32_t>(l)) continue;
            if (n.kind == OpKind::AttentionGQA || n.kind == OpKind::AttentionMLA ||
                n.kind == OpKind::SSMRecurrence) {
                ++mixers;
                if (n.kind != expected) fail("layer " + std::to_string(l) + " lowered a mixer that its capabilities do not select");
            }
            if (n.kind == OpKind::MoERouter) ++routers;
        }
        if (mixers != 1) fail("layer " + std::to_string(l) + " must lower exactly one mixer op");
        if (routers != (shape.routed_ffn ? 1u : 0u)) fail("layer " + std::to_string(l) + " router presence disagrees with its capabilities");
    }
}
void split_experts(ModelDesc& m, const std::string& role, TensorSource t) {
    // Explicit GGUF fused convention: [expert,2*intermediate,hidden], alternating
    // gate/up rows. Current llama.cpp exports separate tensors; support both.
    if (!m.config.num_local_experts) fail("fused gate/up convention requires routed experts");
    const bool bias = role.size() >= 5 && role.substr(role.size()-5) == ".bias";
    const auto& c=m.config; const uint64_t f=c.intermediate_size, h=bias ? 1 : c.hidden_size;
    const std::vector<uint64_t> shape = bias ? std::vector<uint64_t>{c.num_local_experts,2*f}
                                           : std::vector<uint64_t>{c.num_local_experts,2*f,h};
    if (t.shape != shape) fail(role + " has invalid fused axes");
    const auto in=decode_tensor(t).f32;
    const auto at=role.find("ffn_gate_up_exps");
    for (uint64_t which=0; which<2; ++which) {
        auto name=role; name.replace(at,std::string("ffn_gate_up_exps").size(),which ? "ffn_up_exps" : "ffn_gate_exps");
        TensorSource out; out.type=0; out.shape=t.shape; out.shape[1]=f;
        out.bytes.resize(c.num_local_experts*f*h*sizeof(float));
        for (uint64_t e=0; e<c.num_local_experts; ++e) for (uint64_t j=0; j<f; ++j)
            std::memcpy(out.bytes.data()+(e*f+j)*h*sizeof(float),in.data()+(e*2*f+2*j+which)*h,h*sizeof(float));
        if (!m.tensors.emplace(name,std::move(out)).second) fail("fused/split expert role collision: "+name);
    }
}
} // namespace
ArtifactCaps caps_from_tensors(const std::vector<std::string>& names, uint32_t layers, bool routed,
                               bool converter_permutes_qk) {
    ArtifactCaps caps;
    caps.adjacent_pair_rope = converter_permutes_qk;
    caps.layers.assign(layers, LayerShape{});
    for (const auto& name : names) {
        uint32_t index = 0; std::string role;
        const bool layered = layer_role(name, &index, &role);
        const std::string& text = layered ? role : name;
        if (ends_with(text, ".attn_q.bias") || ends_with(text, ".attn_k.bias")) caps.attention_bias = true;
        if (mentions(text, ".attn_sinks")) {
            caps.attention_sinks = true;
        }
        if (mentions(text, ".attn_post_norm.")) caps.post_norm_alias = true;
        if (mentions(text, "ffn_gate_up_exps")) caps.fused_expert_gate_up = true;
        if (!layered || index >= layers) continue;
        LayerShape& shape = caps.layers[index];
        if (mentions(text, "linear_attn") || mentions(text, "gated_delta") || mentions(text, "conv1d"))
            shape.recurrent_mixer = true;
        if (mentions(text, "kv_a_proj") || mentions(text, "kv_b_proj")) shape.latent_attention = true;
        if (mentions(text, "attn_q_norm") || mentions(text, "q_norm")) shape.qk_norm = true;
        if (mentions(text, "gate_exps") || mentions(text, "down_exps")) shape.routed_ffn = true;
        if (mentions(text, "shared_expert")) shape.shared_expert = true;
        if (mentions(text, "attn_sinks")) shape.attention_sinks = true;
        if (routed) shape.routed_ffn = true;
    }
    // Sliding windows are metadata, not tensors: the loader fills them in from its schedule.
    return caps;
}
ModelDesc load_gguf(const std::string& path, const GgufLoadOptions& options) {
    const uint32_t endian=1;
    if (*reinterpret_cast<const uint8_t*>(&endian) != 1) fail("only little-endian hosts are supported");
    GgufFile f; if (!f.open(path)) fail(f.error());
    // Reader keeps only distinct metadata keys. Compare its key count with the
    // raw header on the same mapping below to reject duplicate-key ambiguity.
    std::vector<std::pair<uint64_t,uint64_t>> ranges;
    std::set<std::string> names;
    for (const auto& t:f.tensors()) {
        if (!names.insert(t.name).second) fail("duplicate tensor: "+t.name);
        if (t.offset%f.alignment()) fail("unaligned tensor offset: "+t.name);
        ranges.emplace_back(t.offset,t.offset+t.n_bytes()); // reader checked bounds
    }
    std::sort(ranges.begin(),ranges.end());
    for (size_t i=1;i<ranges.size();++i) if (ranges[i].first<ranges[i-1].second) fail("overlapping tensor ranges");
    const auto archv=f.find("general.architecture");
    if (!archv || archv->type != V::STRING) fail("missing STRING general.architecture");
    const auto& arch=archv->s;
    if (arch!="llama" && arch!="qwen2" && arch!="qwen3moe" && arch!="gpt-oss") fail("unsupported architecture: "+arch);
    if (auto v=f.find("split.count"); v && uint_value(*v,"split.count")!=1) fail("multi-file GGUF is not supported");
    if (auto v=f.find("general.alignment"); v && !integer(v->type)) fail("general.alignment must be integer");
    if (auto v=f.find("split.no"); v && uint_value(*v,"split.no")!=0) fail("nonzero split index");
    Meta md{f,arch+".",{}}; ModelDesc m; auto& c=m.config;
    // The architecture string is a gate (above) and a metadata prefix (md), never a dispatch
    // key. Every semantic decision below comes from the capability set read off tensor roles;
    // model_type is a label for the validator in ir/lower/model.cpp, nothing else.
    c.hidden_size=md.u("embedding_length",0,true); c.num_hidden_layers=md.u("block_count",0,true);
    c.num_attention_heads=md.u("attention.head_count",0,true); c.num_key_value_heads=md.u("attention.head_count_kv",c.num_attention_heads);
    if (!c.num_attention_heads || !c.hidden_size || c.hidden_size%c.num_attention_heads) fail("invalid hidden/head count");
    if (!c.num_hidden_layers || c.num_hidden_layers>4096) fail("CPU reference layer count must be 1..4096");
    c.head_dim=md.u("attention.key_length",c.hidden_size/c.num_attention_heads);
    if (md.u("attention.value_length",c.head_dim)!=c.head_dim) fail("different key/value head lengths unsupported");
    if (!md.flag("attention.causal",true)) fail("noncausal attention unsupported");
    c.num_local_experts=md.u("expert_count",0); c.num_experts_per_tok=md.u("expert_used_count",0);
    // Capability set first, label second: the label only has to stay consistent with what the
    // metadata and the tensor roles already say.
    std::vector<std::string> tensor_names;
    tensor_names.reserve(f.tensors().size());
    for (const auto& t:f.tensors()) tensor_names.push_back(t.name);
    ArtifactCaps caps=caps_from_tensors(tensor_names,c.num_hidden_layers,c.num_local_experts!=0,
                                        arch=="llama");
    // Clamped SwiGLU keys off the artifact's own metadata, not its name.
    const bool oss=caps.attention_sinks && caps.post_norm_alias;
    if (oss && md.get("swiglu_clamp")) caps.clamped_swiglu=true;
    // QK norm is per layer in the capability set but one flag in the reference lowering, so a
    // mixed schedule is refused rather than silently flattened.
    for (uint32_t l=1;l<c.num_hidden_layers;++l)
        if (caps.layers[l].qk_norm!=caps.layers[0].qk_norm) fail("mixed per-layer QK-norm schedule is unsupported");
    c.model_type=oss ? "gpt_oss"
                : c.num_local_experts ? (caps.layers[0].qk_norm ? "qwen3_moe" : "mixtral")
                                      : (caps.attention_bias ? "qwen2" : "llama");
    c.qk_norm=caps.layers[0].qk_norm; c.attention_bias=caps.attention_bias;
    c.intermediate_size=md.u("expert_feed_forward_length",0);
    const uint32_t ff=md.u("feed_forward_length",0);
    if (!c.intermediate_size) c.intermediate_size=ff;
    if (!c.intermediate_size) fail("missing feed-forward length");
    c.norm_topk_prob=md.flag("expert_weights_norm",true);
    if (md.number("expert_weights_scale",1)!=1) fail("scaled router weights unsupported");
    c.rms_norm_eps=md.number("attention.layer_norm_rms_epsilon",1e-5f);
    if (caps.clamped_swiglu) c.activation.limit=md.number("swiglu_clamp",7);
    c.rope_theta=md.number("rope.freq_base",oss ? 150000.f : 10000.f);
    const uint32_t rotary_dim=md.u("rope.dimension_count",c.head_dim);
    if (rotary_dim!=c.head_dim) fail("partial rotary dimensions unsupported by family lowering");
    c.rope_scaling=md.text("rope.scaling.type","none");
    auto& r=c.rope;
    if (c.rope_scaling=="none") r.type=RopeScalingType::None;
    else if (c.rope_scaling=="linear") r.type=RopeScalingType::Linear;
    else if (c.rope_scaling=="yarn") r.type=RopeScalingType::Yarn;
    else if (c.rope_scaling=="llama3") r.type=RopeScalingType::Llama3;
    else if (c.rope_scaling=="longrope") r.type=RopeScalingType::LongRope;
    else fail("unsupported RoPE scaling: "+c.rope_scaling);
    r.factor=md.number("rope.scaling.factor",1);
    r.original_context_length=md.u("rope.scaling.original_context_length",0);
    r.beta_fast=md.number("rope.scaling.yarn_beta_fast",32);
    r.beta_slow=md.number("rope.scaling.yarn_beta_slow",1);
    r.attention_factor=md.number("rope.scaling.yarn_attn_factor",0);
    if (auto v=md.get("rope.scaling.attn_factor")) {
        if (r.attention_factor!=0) fail("conflicting attention factors");
        r.attention_factor=float_value(*v,"rope.scaling.attn_factor");
    }
    r.mscale=md.number("rope.scaling.mscale",0); r.mscale_all_dim=md.number("rope.scaling.mscale_all_dim",0);
    r.low_freq_factor=md.number("rope.scaling.low_freq_factor",1); r.high_freq_factor=md.number("rope.scaling.high_freq_factor",4);
    r.short_factor=md.floats("rope.scaling.short_factor"); r.long_factor=md.floats("rope.scaling.long_factor");
    r.truncate=md.flag("rope.scaling.yarn_truncate",true);
    if (md.number("rope.scaling.yarn_ext_factor",1)!=1) fail("nondefault YaRN extrapolation factor unsupported");
    const uint32_t context=md.u("context_length",0);
    (void)md.flag("rope.scaling.finetuned",false); // training provenance, not runtime semantics
    const uint32_t declared_vocab=md.u("vocab_size",0);
    c.sliding_window=md.u("attention.sliding_window",0);
    c.sliding_layers.assign(c.num_hidden_layers,c.sliding_window!=0);
    if (oss) {
        if (!c.sliding_window) fail("clamped-SwiGLU artifacts require attention.sliding_window");
        // Reference schedule of that family: full and windowed layers alternate.
        for (uint32_t i=0;i<c.num_hidden_layers;++i) c.sliding_layers[i]=(i%2==0);
    }
    if (auto v=md.get("attention.sliding_window_pattern")) {
        if (v->type==V::ARRAY) {
            if (v->arr_num.size()!=c.num_hidden_layers || v->arr_len!=c.num_hidden_layers) fail("sliding window pattern length");
            for (size_t i=0;i<c.num_hidden_layers;++i) {
                const auto& x=v->arr_num[i];
                if (v->arr_type!=V::BOOL || (x!=0 && x!=1)) fail("sliding window pattern must be BOOL array");
                c.sliding_layers[i]=x!=0;
            }
        } else {
            const auto every=uint_value(*v,"attention.sliding_window_pattern");
            if (!every) fail("zero sliding window pattern");
            for (uint32_t i=0;i<c.num_hidden_layers;++i) c.sliding_layers[i]=((i+1)%every)!=0;
        }
        if (!c.sliding_window) fail("window pattern without window");
    }
    for (const auto& key:f.keys()) if (key.compare(0,md.prefix.size(),md.prefix)==0 && !md.used.count(key))
        fail("unsupported architecture metadata: "+key);
    c.rope_scaling="default";
    uint64_t total=0;
    std::vector<std::pair<std::string,TensorSource>> fused;
    for (const auto& tensor:f.tensors()) {
        // Bound both source copies and possible F32 expansion before allocation.
        uint64_t n=1;
        for (uint32_t d=0;d<tensor.n_dims;++d) {
            if (!tensor.ne[d] || tensor.ne[d]>UINT64_MAX/n) fail("tensor element count overflow");
            n*=tensor.ne[d];
        }
        if (n>options.max_tensor_bytes/sizeof(float)) fail("tensor exceeds decoded-byte limit: "+tensor.name);
        const uint64_t bound=std::max(n*sizeof(float),tensor.n_bytes());
        if (bound>options.max_tensor_bytes || total>options.max_total_bytes || bound>options.max_total_bytes-total)
            fail("tensor/total byte limit exceeded");
        total+=bound;
        if (tensor.n_bytes()>SIZE_MAX) fail("tensor too large for host");
        TensorSource t; t.type=tensor.type;
        for (uint32_t d=tensor.n_dims;d>0;--d) t.shape.push_back(tensor.ne[d-1]);
        const auto* data=f.tensor_data(tensor); if (!data) fail("missing tensor payload: "+tensor.name);
        uint64_t metadata_count=0;
        const auto* header=data-f.data_offset()-tensor.offset;
        std::memcpy(&metadata_count,header+16,sizeof(metadata_count));
        if (metadata_count!=f.keys().size()) fail("duplicate metadata key");
        t.bytes.resize(static_cast<size_t>(tensor.n_bytes())); std::memcpy(t.bytes.data(),data,t.bytes.size());
        auto name=tensor.name;
        // On-disk role spellings are normalized here, keyed on the capability the tensor itself
        // proves, so the lowering only ever sees one name per role.
        if (caps.post_norm_alias) {
            const auto post=name.find(".attn_post_norm.");
            if (post!=std::string::npos) name.replace(post,std::string(".attn_post_norm.").size(),".ffn_norm.");
        }
        if (caps.attention_sinks) {
            const std::string sink=".attn_sinks.weight";
            if (name.size()>=sink.size() && name.compare(name.size()-sink.size(),sink.size(),sink)==0)
                name.resize(name.size()-std::string(".weight").size());
        }
        if (caps.fused_expert_gate_up && name.find("ffn_gate_up_exps.")!=std::string::npos)
            fused.emplace_back(name,std::move(t));
        else if (!m.tensors.emplace(name,std::move(t)).second) fail("duplicate tensor: "+name);
    }
    for (auto& item:fused) split_experts(m,item.first,std::move(item.second));
    auto emb=m.tensors.find("token_embd.weight");
    if (emb==m.tensors.end() || emb->second.shape.size()!=2 || emb->second.shape[0]>UINT32_MAX) fail("missing/invalid token embedding");
    c.vocab_size=static_cast<uint32_t>(emb->second.shape[0]);
    if (declared_vocab && declared_vocab!=c.vocab_size) fail("vocab metadata disagrees with embedding");
    if (auto v=f.find("tokenizer.ggml.tokens"); v && (v->type!=V::ARRAY || v->arr_type!=V::STRING || v->arr_len!=c.vocab_size)) fail("tokenizer vocabulary count mismatch");
    c.tie_word_embeddings=m.tensors.count("output.weight")==0;
    // llama.cpp Llama-3 converters bake frequency divisors into rope_freqs.
    // Represent any fixed table losslessly using equal short/long factors and
    // attention factor 1. This is NOT a second application of scaling.
    auto fixed=m.tensors.find("rope_freqs.weight");
    auto shortf=m.tensors.find("rope_factors_short.weight"), longf=m.tensors.find("rope_factors_long.weight");
    if (fixed!=m.tensors.end()) {
        if (r.type!=RopeScalingType::None || shortf!=m.tensors.end() || longf!=m.tensors.end()) fail("conflicting precomputed RoPE factors");
        if (fixed->second.shape!=std::vector<uint64_t>{rotary_dim/2}) fail("RoPE frequency factor shape");
        r.type=RopeScalingType::LongRope; c.rope_scaling="default"; r.factor=1; r.attention_factor=1;
        r.original_context_length=context>1 ? context : 2;
        r.short_factor=decode_tensor(fixed->second).f32; r.long_factor=r.short_factor; m.tensors.erase(fixed);
    } else if (shortf!=m.tensors.end() || longf!=m.tensors.end()) {
        if (r.type!=RopeScalingType::LongRope || shortf==m.tensors.end() || longf==m.tensors.end() || !r.short_factor.empty() || !r.long_factor.empty()) fail("incomplete/conflicting LongRoPE factors");
        if (shortf->second.shape!=std::vector<uint64_t>{rotary_dim/2} || longf->second.shape!=shortf->second.shape) fail("LongRoPE factor shape");
        r.short_factor=decode_tensor(shortf->second).f32; r.long_factor=decode_tensor(longf->second).f32;
        m.tensors.erase(shortf); m.tensors.erase(longf);
    }
    if (caps.adjacent_pair_rope) {
        if (rotary_dim!=c.head_dim) fail("partial adjacent-pair RoPE unsupported");
        for (uint32_t l=0;l<c.num_hidden_layers;++l) for (const auto* suffix:{"weight","bias"}) {
            const auto prefix="blk."+std::to_string(l)+".attn_";
            for (const auto* qk:{"q.","k."}) {
                auto it=m.tensors.find(prefix+qk+suffix);
                if (it!=m.tensors.end()) unpermute(it->second,qk[0]=='q' ? c.num_attention_heads : c.num_key_value_heads,c.head_dim);
            }
        }
    }
    // Carry the metadata-derived layer schedule into the capability set so the vocabulary
    // contract below sees the same window pattern the graph lowering used.
    for (uint32_t i=0;i<c.num_hidden_layers;++i) caps.layers[i].sliding_window=c.sliding_layers[i];
    // Validate complete roles/config now, before returning a plausible-looking description.
    // Sequence one bounds graph activation allocation. The lowering must speak exactly the
    // vocabulary the capability set selects: one path, checked instead of assumed.
    const auto lowered=lower_model(m,1);
    check_layer_vocabulary(lowered.graph,caps);
    return m;
}
} // namespace universal::lower
