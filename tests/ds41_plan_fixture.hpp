// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/vm_lower_ds41.hpp"
#include "ops/kernels/vj_ds41_hc_mega.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <cstring>

namespace ds41_plan_test {
using namespace vegajet;
using namespace vmplan;
namespace mg = vjhcmega;
inline constexpr auto recipe = Ds41Recipe::DTrunkW4;

inline Ds41Spec fixture() {
    Ds41Spec s;
    s.cfg.n_layers = 40;
    s.cfg.norm_eps = 1e-20;
    s.hidden = mg::kDim; s.heads = 64; s.head_dim = 512; s.rope = 64;
    s.q_lora = 1280; s.o_lora = 1024; s.o_groups = 8; s.window = 128;
    s.hc = mg::kHc; s.hc_iters = mg::kIters; s.hc_eps = 1e-6f;
    s.top_k = 6; s.n_experts = 384; s.vocab = 129280;
    s.norm_topk_prob = true; s.swiglu_limit = 10.0f; s.route_scale = 1.5f;
    const auto tensor = [](uint64_t r, uint64_t c, const char* dtype = "F32") {
        return Ds41Tensor{r, c, r * c * (std::strcmp(dtype, "F32") == 0 ? 4u : 1u), dtype};
    };
    s.global = {{"/output_norm.weight", tensor(1, s.hidden)},
                {"/output.weight", tensor(s.vocab, s.hidden, "F8_E4M3")}};
    for (int id = 0; id < 40; ++id) {
        Ds41LayerSpec l;
        l.id = id;
        l.experts_present = s.n_experts;
        l.expert[0] = l.expert[2] = tensor(2048, s.hidden, "I8");
        l.expert[1] = tensor(s.hidden, 2048, "I8");
        l.t = {{"attn_q_a.weight", tensor(s.q_lora, s.hidden, "F8_E4M3")},
               {"attn_kv.weight", tensor(s.head_dim, s.hidden, "F8_E4M3")},
               {"attn_q_b.weight", tensor(s.heads * s.head_dim, s.q_lora, "F8_E4M3")},
               {"attn_o_a.weight", tensor(s.o_groups * s.o_lora, s.head_dim * s.heads / s.o_groups, "F8_E4M3")},
               {"attn_o_b.weight", tensor(s.hidden, s.o_groups * s.o_lora, "F8_E4M3")},
               {"attn_norm.weight", tensor(1, s.hidden)}, {"attn_q_a_norm.weight", tensor(1, s.q_lora)},
               {"attn_kv_norm.weight", tensor(1, s.head_dim)}, {"ffn_norm.weight", tensor(1, s.hidden)},
               {"attn_sinks.weight", tensor(1, s.heads)},
               {"ffn_gate_inp.weight", tensor(s.n_experts, s.hidden)}, {"exp_probs_b.bias", tensor(1, s.n_experts)},
               {"ffn_gate_shexp.weight", tensor(2048, s.hidden, "F8_E4M3")},
               {"ffn_up_shexp.weight", tensor(2048, s.hidden, "F8_E4M3")},
               {"ffn_down_shexp.weight", tensor(s.hidden, 2048, "F8_E4M3")},
               {"hc_attn_fn.weight", tensor(24, 4 * s.hidden)}, {"hc_ffn_fn.weight", tensor(24, 4 * s.hidden)},
               {"hc_attn_scale.weight", tensor(1, 3)}, {"hc_ffn_scale.weight", tensor(1, 3)}};
        s.layers.push_back(l);
        s.selection_backbone.push_back(id);
    }
    auto& t = s.toggles;
    t.hc_fused = t.woa_tp3 = t.trunk_gemv = t.fuse_qkv = t.rms_quant = true;
    return s;
}

inline int count(const TokenPlan& p, const char* tag) {
    return static_cast<int>(std::count_if(p.launches.begin(), p.launches.end(),
                                          [&](const Launch& l) { return l.tag == tag; }));
}

inline void audit(const Ds41Spec& s, const TokenPlan& p) {
    const auto rep = analyze_ds41(s, p, recipe, 3, 160);
    if (!p.complete() || rep.bad_descriptors || rep.generic_fallbacks) {
        std::fprintf(stderr, "bad_descriptors=%u generic_fallbacks=%u\n", rep.bad_descriptors, rep.generic_fallbacks);
        for (const auto& m : p.missing) std::fprintf(stderr, "missing: %s\n", m.capability.c_str());
        for (const auto& l : rep.layers)
            if (l.layer == 0)
                for (const auto& problem : l.problems) std::fprintf(stderr, "%s\n", problem.c_str());
    }
    VJ_CHECK(p.complete() && rep.bad_descriptors == 0 && rep.generic_fallbacks == 0);
}

}  // namespace ds41_plan_test
