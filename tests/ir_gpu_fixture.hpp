// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/lower/model.hpp"
#include <cmath>
#include <cstring>
#include <algorithm>
#include <stdexcept>
namespace universal::gpu::test {
struct Fixture { Graph graph; CpuBindings bindings; ValueId logits; };
inline Fixture fp32_dense() {
    GraphBuilder b; CpuBindings bindings;
    auto x=b.value("x",DType::F32,{3,8},Storage::Input);
    std::vector<float> input(24); for(size_t i=0;i<input.size();++i) input[i]=.2f*std::sin(float(i+1));
    bindings.emplace(x,CpuTensor::floats({3,8},input));
    auto weight=[&](const std::string& name,Dims shape,bool norm=false) {
        std::vector<float> f(element_count(shape));
        for(size_t i=0;i<f.size();++i) f[i]=norm?1.f:.125f*std::cos(float(i+name.size()));
        // Build both Dims from iterators, not by copying `shape`: GCC 13 -O3 reports a
        // -Warray-bounds false positive on the inlined copy of a one-element vector.
        auto id=b.weight(name,Dims(shape.begin(),shape.end()));
        bindings.emplace(id,CpuTensor::floats(std::move(shape),std::move(f))); return id;
    };
    auto norm=weight("norm",{8},true), gate=weight("gate",{12,8}), up=weight("up",{12,8});
    auto down=weight("down",{8,12}), output=weight("output",{7,8});
    auto n=b.value("normalized",DType::F32,{3,8}), g=b.value("gate_out",DType::F32,{3,12});
    auto u=b.value("up_out",DType::F32,{3,12}), act=b.value("act",DType::F32,{3,12});
    auto d=b.value("down_out",DType::F32,{3,8}), r=b.value("residual",DType::F32,{3,8});
    auto logits=b.value("logits",DType::F32,{3,7});
    b.node(OpKind::RMSNorm,{x,norm},{n},NormAttrs{1e-5f});
    b.node(OpKind::Linear,{n,gate},{g}); b.node(OpKind::Linear,{n,up},{u});
    b.node(OpKind::ActMul,{g,u},{act}); b.node(OpKind::Linear,{act,down},{d});
    b.node(OpKind::ResidualAdd,{x,d},{r}); b.node(OpKind::Linear,{r,output},{logits});
    return {b.finish({logits}),std::move(bindings),logits};
}
inline lower::Lowered dense() {
    lower::ModelDesc m; auto& c=m.config;
    c.model_type="llama"; c.hidden_size=8; c.intermediate_size=12; c.num_hidden_layers=1;
    c.num_attention_heads=2; c.num_key_value_heads=1; c.head_dim=4; c.vocab_size=7;
    c.rope_theta=10000; c.rms_norm_eps=1e-5f;
    auto weight=[&](const std::string& name,Dims shape,bool norm=false) {
        std::vector<float> f(element_count(shape));
        for (size_t i=0;i<f.size();++i) f[i]=norm?1.f:0.125f*std::sin(float(i+name.size()));
        lower::TensorSource t; t.type=0; t.shape=shape; t.bytes.resize(f.size()*4);
        std::memcpy(t.bytes.data(),f.data(),t.bytes.size()); m.tensors.emplace(name,std::move(t));
    };
    weight("token_embd.weight",{7,8}); weight("output_norm.weight",{8},true); weight("output.weight",{7,8});
    weight("blk.0.attn_norm.weight",{8},true); weight("blk.0.attn_q.weight",{8,8});
    weight("blk.0.attn_k.weight",{4,8}); weight("blk.0.attn_v.weight",{4,8});
    weight("blk.0.attn_output.weight",{8,8}); weight("blk.0.ffn_norm.weight",{8},true);
    weight("blk.0.ffn_gate.weight",{12,8}); weight("blk.0.ffn_up.weight",{12,8}); weight("blk.0.ffn_down.weight",{8,12});
    return lower::lower_model(m,3);
}
inline CpuBindings inputs(const lower::Lowered& l) {
    auto b=l.weights;
    const auto count=l.graph.values[l.tokens].shape[0];
    std::vector<uint32_t> tokens(count),positions(count);
    for (size_t i=0;i<count;++i) { tokens[i]=uint32_t(i%l.graph.values[l.logits].shape[1]); positions[i]=uint32_t(i); }
    b.emplace(l.tokens,CpuTensor::integers({count},tokens));
    b.emplace(l.positions,CpuTensor::integers({count},positions)); return b;
}
inline double error(const CpuTensor& a,const CpuTensor& b) {
    if(a.dtype!=b.dtype || a.shape!=b.shape) throw std::runtime_error("output type/shape mismatch");
    double e=0;
    for(size_t i=0;i<a.f32.size();++i) {
        if(!std::isfinite(a.f32[i]) || !std::isfinite(b.f32[i])) throw std::runtime_error("nonfinite output");
        e=std::max(e,std::abs(double(a.f32[i])-b.f32[i]));
    }
    if(a.u32!=b.u32) throw std::runtime_error("index mismatch");
    return e;
}
} // namespace universal::gpu::test
