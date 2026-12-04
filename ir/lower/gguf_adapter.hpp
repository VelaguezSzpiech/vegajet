// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ir/lower/model.hpp"
#include <cstdint>
#include <string>
#include <vector>

namespace universal::lower {
// Single-file GGUF v2/v3, little endian. Owns copied tensor payloads; the mapping
// is released before return. Intended for bounded CPU reference runs, not GPU
// placement or loading an arbitrarily large model. Unknown semantics fail closed.
struct GgufLoadOptions {
    uint64_t max_tensor_bytes = 1ull << 30;
    uint64_t max_total_bytes = 2ull << 30;
};

// The typed op vocabulary of one layer, selected by capability bits only. Every family goes
// through this one function: dense GQA, routed MoE and GDN hybrids differ in which bits are
// set, never in which code path runs. This is the contract the lowering is checked against.
struct LayerShape {
    bool recurrent_mixer = false;   // linear attention / gated delta instead of attention
    bool latent_attention = false;  // absorbed MLA instead of plain GQA
    bool qk_norm = false;
    bool routed_ffn = false;
    bool shared_expert = false;
    bool sliding_window = false;
    bool attention_sinks = false;
};
std::vector<OpKind> layer_op_kinds(const LayerShape&);

// Capability set of an artifact, resolved from tensor roles and numeric metadata. No field is
// an architecture name: the architecture string stays a label for the validator in
// ir/lower/model.cpp and never selects a branch in the lowering.
struct ArtifactCaps {
    bool attention_bias = false;
    bool clamped_swiglu = false;
    bool attention_sinks = false;
    bool fused_expert_gate_up = false;
    bool post_norm_alias = false;
    // On-disk convention of the reference converter: rotary pairs stored adjacent instead of
    // split-half. It reorders one weight row and cannot change which ops are emitted.
    bool adjacent_pair_rope = false;
    std::vector<LayerShape> layers;
};

// Derives the capability set from tensor role names. "routed" comes from the expert-count
// metadata; "converter_permutes_qk" is the converter convention above, not model semantics.
ArtifactCaps caps_from_tensors(const std::vector<std::string>& names, uint32_t layers, bool routed,
                               bool converter_permutes_qk);

inline std::vector<OpKind> layer_op_kinds(const LayerShape& s) {
    std::vector<OpKind> kinds{OpKind::RMSNorm};
    if (s.recurrent_mixer) {
        kinds.push_back(OpKind::SSMRecurrence);
    } else {
        kinds.push_back(OpKind::Linear); // fused q/k/v projection
        if (s.qk_norm) kinds.push_back(OpKind::QKNorm);
        kinds.push_back(OpKind::RoPE);
        if (!s.latent_attention) kinds.push_back(OpKind::PagedKVWrite);
        kinds.push_back(s.latent_attention ? OpKind::AttentionMLA : OpKind::AttentionGQA);
    }
    kinds.push_back(OpKind::ResidualAdd);
    kinds.push_back(OpKind::RMSNorm);
    if (s.routed_ffn) {
        kinds.push_back(OpKind::MoERouter);
        if (s.shared_expert) kinds.push_back(OpKind::Linear);
        kinds.push_back(OpKind::ExpertLinear);
        kinds.push_back(OpKind::ActMul);
        kinds.push_back(OpKind::ExpertLinear);
        kinds.push_back(OpKind::ExpertCombine);
    } else {
        kinds.push_back(OpKind::Linear);
        kinds.push_back(OpKind::ActMul);
        kinds.push_back(OpKind::Linear);
    }
    kinds.push_back(OpKind::ResidualAdd);
    return kinds;
}

ModelDesc load_gguf(const std::string& path, const GgufLoadOptions& = {});
} // namespace universal::lower
