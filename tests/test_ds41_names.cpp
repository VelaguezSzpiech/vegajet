// SPDX-License-Identifier: AGPL-3.0-only
// 1214 loader name map: representative names of every family, the scale companions, and names that must NOT match.
#include "models/ds41_names.hpp"

#include <cstdio>
#include <cstdlib>

using namespace vegajet::ds41;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static Name cls(const char* n, bool* ok = nullptr) {
    Name r;
    const bool k = classify(n, r);
    if (ok) *ok = k;
    return r;
}

int main() {
    Name n = cls("layers.7.attn.wq_a.weight");
    CHECK(n.group == Group::Attn && n.layer == 7 && n.role == "attn_q_a.weight" && !n.scale);
    n = cls("layers.7.attn.wq_a.scale");
    CHECK(n.group == Group::Attn && n.scale && n.role == "attn_q_a.weight");
    n = cls("layers.39.ffn.experts.383.w2.weight");
    CHECK(n.group == Group::Routed && n.layer == 39 && n.expert == 383 && n.role == "ffn_down_exps.weight");
    n = cls("layers.0.ffn.experts.0.w1.scale");
    CHECK(n.group == Group::Routed && n.scale && n.role == "ffn_gate_exps.weight");
    n = cls("layers.3.ffn.experts.5.w3.weight");
    CHECK(n.role == "ffn_up_exps.weight");
    n = cls("layers.2.ffn.shared_experts.w1.weight");
    CHECK(n.group == Group::Shared && n.role == "ffn_gate_shexp.weight");
    n = cls("layers.2.ffn.gate.bias_vl");
    CHECK(n.group == Group::Router && n.role == "exp_probs_b_vl.bias");
    n = cls("layers.2.attn.compressor.wgate.weight");
    CHECK(n.group == Group::Compressor && n.role == "attn_comp_gate.weight");
    n = cls("layers.20.attn.indexer.weights_proj.weight");
    CHECK(n.group == Group::Indexer && n.role == "indexer.proj.weight");
    n = cls("layers.20.attn.indexer.k_norm.weight");
    CHECK(n.group == Group::Norm);
    n = cls("layers.1.hc_attn_fn");
    CHECK(n.group == Group::Hc && n.role == "hc_attn_fn.weight");
    n = cls("layers.14.engram.embed.weight");
    CHECK(n.group == Group::Engram && n.role == "engram_embed.weight");
    n = cls("layers.14.engram.embed.scale");
    CHECK(n.scale && n.role == "engram_embed.weight");
    n = cls("mtp.1.ffn.experts.9.w1.weight");
    CHECK(n.group == Group::Routed && n.mtp == 1 && n.layer == -1 && n.expert == 9);
    n = cls("mtp.0.main_proj.weight");
    CHECK(n.group == Group::Mtp && n.mtp == 0 && n.role == "mtp_main_proj.weight");
    n = cls("mtp.2.markov_head.head.weight");
    CHECK(n.role == "mtp_markov_head.weight");
    n = cls("embed.weight");
    CHECK(n.group == Group::Embed && n.role == "/token_embd.weight");
    n = cls("head.weight");
    CHECK(n.group == Group::Head && n.role == "/output.weight");
    n = cls("norm.weight");
    CHECK(n.group == Group::Norm && n.role == "/output_norm.weight");
    n = cls("vision.blocks.3.attn.qkv.weight");
    CHECK(n.group == Group::Vision);
    n = cls("aligner.w1.bias");
    CHECK(n.group == Group::Vision);
    bool ok = true;
    cls("layers.7.attn.wq_a.scales", &ok);  // lookalike
    CHECK(!ok);
    cls("layers.x.attn.wq_a.weight", &ok);
    CHECK(!ok);
    cls("layers.7.ffn.experts.9.w4.weight", &ok);
    CHECK(!ok);
    cls("model.layers.7.self_attn.q_proj.weight", &ok);  // another checkpoint's spelling
    CHECK(!ok);
    // inverse
    CHECK(hf_name_of("layers.4.", "attn_o_a.weight") == "layers.4.attn.wo_a.weight");
    CHECK(hf_name_of("mtp.1.", "ffn_down_exps.weight", 7) == "mtp.1.ffn.experts.7.w2.weight");
    CHECK(hf_name_of("layers.4.", "nope.weight").empty());
    if (fails) return 1;
    std::puts("test_ds41_names: OK");
    return 0;
}
