// SPDX-License-Identifier: AGPL-3.0-only
// Sigmoid expert router with a selection bias (DeepSeek-V3 style; hy_v4_flash expert_gating_func = 2), shared by the
// VM kernels (ops/kernels/vj_universal_vm.hip, MoeRouterTopK with the SigmoidRouter flag) and their CPU tests.
// Ported from llama.cpp src/llama-graph.cpp build_moe_ffn:
//   probs     = sigmoid(logits)                         (ggml_sigmoid)
//   selection = probs + exp_probs_b                     (bias only steers the choice; probs stay unbiased)
//   ids       = top-k of selection, descending          (ggml_argsort_top_k; ties -> the lower expert id)
//   w_j       = probs[ids_j]
//   norm_w:     w_j /= max(sum_j w_j, 6.103515625e-5)   (the F16-min clamp; no expert_weights_norm_eps key)
//   w_scale:    w_j *= expert_weights_scale             (when != 0 and != 1)
#pragma once

#include "ops/kernels/vj_vm_math.hpp"

namespace vegajet::vmmath {

constexpr float kRouterNormClamp = 6.103515625e-5f;

VJ_HD float router_sigmoid(float x) { return sigmoid(x); }

// One token. ids[k], w[k] out; bias may be null. Scores are recomputed per pass (no scratch: E can be 256).
VJ_HD void router_sigmoid_topk(const float* logits, const float* bias, uint32_t experts, uint32_t k, bool norm,
                                      float scale, uint32_t* ids, float* w) {
    if (k > experts) k = experts;
    for (uint32_t j = 0; j < k; ++j) {
        uint32_t best = 0;
        float bv = -INFINITY;
        bool found = false;
        for (uint32_t e = 0; e < experts; ++e) {
            bool used = false;
            for (uint32_t q = 0; q < j; ++q) used = used || ids[q] == e;
            if (used) continue;
            const float s = router_sigmoid(logits[e]) + (bias ? bias[e] : 0.0f);
            if (!found || s > bv) {
                bv = s;
                best = e;
                found = true;
            }
        }
        ids[j] = best;
    }
    float sum = 0.0f;
    for (uint32_t j = 0; j < k; ++j) {
        w[j] = router_sigmoid(logits[ids[j]]);
        sum += w[j];
    }
    if (norm) {
        const float d = sum < kRouterNormClamp ? kRouterNormClamp : sum;
        for (uint32_t j = 0; j < k; ++j) w[j] = w[j] / d;
    }
    if (scale != 0.0f && scale != 1.0f)
        for (uint32_t j = 0; j < k; ++j) w[j] = w[j] * scale;
}

}  // namespace vegajet::vmmath
