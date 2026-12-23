// SPDX-License-Identifier: AGPL-3.0-only
// DeepSeek-V4.1-Flash-1214 safetensors name map: every tensor name of the checkpoint -> (scope, layer, role, group).
// Model-specific by design (this is the one place the 1214 spelling lives); the model-agnostic core only sees roles.
//
//   layers.N.attn.*        wq_a wq_b wkv wo_a wo_b q_norm kv_norm attn_sink  compressor.{wkv,wgate,norm}
//                          indexer.{wq_b,wk,k_norm,weights_proj}
//   layers.N.ffn.*         gate.{weight,bias,bias_vl}  experts.E.w{1,2,3}  shared_experts.w{1,2,3}
//   layers.N.{attn_norm,ffn_norm}.weight   layers.N.hc_{attn,ffn}_{fn,base,scale}
//   layers.N.engram.*      embed wkv q_weight k_weight
//   mtp.K.*                the same block tensors plus main_proj main_norm norm markov_head.* confidence_head.*
//   embed.weight head.weight norm.weight; vision / aligner / image_* are multimodal and carry no decode work.
// A `.scale` tensor is the E8M0 block-scale companion of the weight with the same stem.
#pragma once

#include <cstdint>
#include <string>

namespace vegajet::ds41 {

enum class Group : uint8_t {
    Unknown = 0, Attn, Compressor, Indexer, Router, Routed, Shared, Hc, Engram, Norm, Embed, Head, Mtp, Vision
};
const char* group_name(Group g);

struct Name {
    Group group = Group::Unknown;
    int layer = -1;        // backbone layer; -1 for global tensors and MTP blocks
    int mtp = -1;          // mtp.K block index, -1 otherwise
    int expert = -1;       // routed expert index (experts.E.*), -1 otherwise
    bool scale = false;    // `.scale` companion of `role`
    std::string role;      // canonical role ("attn_q_a.weight", "/output.weight", ...); empty only for Unknown
};

// False when the spelling is not part of the 1214 checkpoint (Name::group stays Unknown).
bool classify(const std::string& hf_name, Name& out);

// Inverse for the weight/scale lookup of one block: scope is "layers.N." or "mtp.K."; empty when the role has no
// per-block spelling.
std::string hf_name_of(const std::string& scope, const std::string& role, int expert = -1);

}  // namespace vegajet::ds41
