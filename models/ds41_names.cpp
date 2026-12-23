// SPDX-License-Identifier: AGPL-3.0-only
#include "models/ds41_names.hpp"

#include <cstdlib>
#include <cstring>

namespace vegajet::ds41 {
namespace {

struct Row { const char* suffix; const char* role; Group g; };

// Block-relative spellings, shared by backbone layers and MTP blocks.
const Row kBlock[] = {
    {"attn.wq_a.weight", "attn_q_a.weight", Group::Attn},
    {"attn.q_norm.weight", "attn_q_a_norm.weight", Group::Norm},
    {"attn.wq_b.weight", "attn_q_b.weight", Group::Attn},
    {"attn.wkv.weight", "attn_kv.weight", Group::Attn},
    {"attn.kv_norm.weight", "attn_kv_norm.weight", Group::Norm},
    {"attn.wo_a.weight", "attn_o_a.weight", Group::Attn},
    {"attn.wo_b.weight", "attn_o_b.weight", Group::Attn},
    {"attn.attn_sink", "attn_sinks.weight", Group::Attn},
    {"attn.compressor.wkv.weight", "attn_comp_kv.weight", Group::Compressor},
    {"attn.compressor.wgate.weight", "attn_comp_gate.weight", Group::Compressor},
    {"attn.compressor.norm.weight", "attn_comp_norm.weight", Group::Norm},
    {"attn.compressor.ape", "attn_comp_ape.weight", Group::Compressor},
    {"attn.indexer.wq_b.weight", "indexer.attn_q_b.weight", Group::Indexer},
    {"attn.indexer.wk.weight", "indexer.attn_k.weight", Group::Indexer},
    {"attn.indexer.k_norm.weight", "indexer.k_norm.weight", Group::Norm},
    {"attn.indexer.weights_proj.weight", "indexer.proj.weight", Group::Indexer},
    {"attn_norm.weight", "attn_norm.weight", Group::Norm},
    {"ffn_norm.weight", "ffn_norm.weight", Group::Norm},
    {"ffn.gate.weight", "ffn_gate_inp.weight", Group::Router},
    {"ffn.gate.bias", "exp_probs_b.bias", Group::Router},
    {"ffn.gate.bias_vl", "exp_probs_b_vl.bias", Group::Router},
    {"ffn.shared_experts.w1.weight", "ffn_gate_shexp.weight", Group::Shared},
    {"ffn.shared_experts.w2.weight", "ffn_down_shexp.weight", Group::Shared},
    {"ffn.shared_experts.w3.weight", "ffn_up_shexp.weight", Group::Shared},
    {"hc_attn_fn", "hc_attn_fn.weight", Group::Hc},
    {"hc_attn_base", "hc_attn_base.weight", Group::Hc},
    {"hc_attn_scale", "hc_attn_scale.weight", Group::Hc},
    {"hc_ffn_fn", "hc_ffn_fn.weight", Group::Hc},
    {"hc_ffn_base", "hc_ffn_base.weight", Group::Hc},
    {"hc_ffn_scale", "hc_ffn_scale.weight", Group::Hc},
    {"engram.embed.weight", "engram_embed.weight", Group::Engram},
    {"engram.wkv.weight", "engram_kv.weight", Group::Engram},
    {"engram.q_weight", "engram_q.weight", Group::Engram},
    {"engram.k_weight", "engram_k.weight", Group::Engram},
};
// Routed expert w1 / w2 / w3 are gate / down / up (Expert.forward: w2(silu(w1 x) * w3 x)).
const Row kExpert[] = {
    {"w1.weight", "ffn_gate_exps.weight", Group::Routed},
    {"w2.weight", "ffn_down_exps.weight", Group::Routed},
    {"w3.weight", "ffn_up_exps.weight", Group::Routed},
};
// MTP-only (DSpark) tensors, mtp.K.<suffix>.
const Row kMtp[] = {
    {"main_proj.weight", "mtp_main_proj.weight", Group::Mtp},
    {"main_norm.weight", "mtp_main_norm.weight", Group::Mtp},
    {"norm.weight", "mtp_norm.weight", Group::Mtp},
    {"markov_head.embed.weight", "mtp_markov_embed.weight", Group::Mtp},
    {"markov_head.head.weight", "mtp_markov_head.weight", Group::Mtp},
    {"confidence_head.proj.weight", "mtp_confidence.weight", Group::Mtp},
};
const Row kGlobal[] = {
    {"embed.weight", "/token_embd.weight", Group::Embed},
    {"head.weight", "/output.weight", Group::Head},
    {"norm.weight", "/output_norm.weight", Group::Norm},
};

bool ends_with(const std::string& s, const char* t) {
    const size_t n = std::strlen(t);
    return s.size() >= n && s.compare(s.size() - n, n, t) == 0;
}
bool starts_with(const std::string& s, const char* t) { return s.rfind(t, 0) == 0; }

// "<digits>." prefix -> number, rest; false when there are no digits or no dot.
bool take_index(const std::string& s, size_t from, int* idx, size_t* next) {
    size_t j = from;
    while (j < s.size() && s[j] >= '0' && s[j] <= '9') ++j;
    if (j == from || j >= s.size() || s[j] != '.') return false;
    *idx = std::atoi(s.substr(from, j - from).c_str());
    *next = j + 1;
    return true;
}

bool match_rows(const std::string& rest, const Row* rows, size_t n, Name& out) {
    // `.scale` companion: the weight's stem + ".scale" (the stored suffix ends in ".weight")
    for (size_t i = 0; i < n; ++i) {
        if (rest == rows[i].suffix) { out.group = rows[i].g; out.role = rows[i].role; return true; }
        const std::string sfx = rows[i].suffix;
        if (ends_with(sfx, ".weight") && rest == sfx.substr(0, sfx.size() - 7) + ".scale") {
            out.group = rows[i].g; out.role = rows[i].role; out.scale = true; return true;
        }
    }
    return false;
}

}  // namespace

const char* group_name(Group g) {
    switch (g) {
        case Group::Attn: return "attn"; case Group::Compressor: return "compressor"; case Group::Indexer: return "indexer";
        case Group::Router: return "router"; case Group::Routed: return "routed"; case Group::Shared: return "shared";
        case Group::Hc: return "hc"; case Group::Engram: return "engram"; case Group::Norm: return "norm";
        case Group::Embed: return "embed"; case Group::Head: return "head"; case Group::Mtp: return "mtp";
        case Group::Vision: return "vision"; default: return "unknown";
    }
}

bool classify(const std::string& n, Name& out) {
    out = Name{};
    if (starts_with(n, "vision.") || starts_with(n, "aligner.") || starts_with(n, "image_")) {
        out.group = Group::Vision;
        out.role = "vision";
        return true;
    }
    for (const Row& r : kGlobal)
        if (n == r.suffix) { out.group = r.g; out.role = r.role; return true; }
    int idx = 0;
    size_t next = 0;
    std::string rest;
    if (starts_with(n, "layers.") && take_index(n, 7, &idx, &next)) { out.layer = idx; rest = n.substr(next); }
    else if (starts_with(n, "mtp.") && take_index(n, 4, &idx, &next)) { out.mtp = idx; rest = n.substr(next); }
    else return false;
    // routed experts: ffn.experts.E.wX.(weight|scale)
    if (starts_with(rest, "ffn.experts.")) {
        int e = 0;
        size_t nx = 0;
        if (!take_index(rest, 12, &e, &nx)) return false;
        if (!match_rows(rest.substr(nx), kExpert, sizeof kExpert / sizeof *kExpert, out)) return false;
        out.expert = e;
        return true;
    }
    if (match_rows(rest, kBlock, sizeof kBlock / sizeof *kBlock, out)) return true;
    if (out.mtp >= 0 && match_rows(rest, kMtp, sizeof kMtp / sizeof *kMtp, out)) return true;
    return false;
}

std::string hf_name_of(const std::string& scope, const std::string& role, int expert) {
    if (expert >= 0) {
        for (const Row& r : kExpert)
            if (role == r.role) return scope + "ffn.experts." + std::to_string(expert) + "." + r.suffix;
        return {};
    }
    for (const Row& r : kBlock) if (role == r.role) return scope + r.suffix;
    for (const Row& r : kMtp) if (role == r.role) return scope + r.suffix;
    return {};
}

}  // namespace vegajet::ds41
