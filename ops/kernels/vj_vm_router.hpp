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

// Group-limited selection (GroupLimitedRouter; llama.cpp build_moe_ffn with n_expert_groups > 1, DeepSeek-V3 /
// bailingmoe3): the E experts form `groups` contiguous groups of E / groups; a group's score is the sum of its two
// largest selection values (sigmoid + bias); the `used` best groups (ties -> the lower group) stay eligible, the rest
// are masked to -inf; then the plain top-k / norm / scale above runs over the eligible experts only. Writes eligible[e]
// (E bytes, 1 = in a kept group); false when the grouping is malformed (E % groups, used == 0, used >= groups, or a
// group of fewer than 2 experts), matching llama.cpp's load-time asserts.
VJ_HD bool router_group_mask(const float* logits, const float* bias, uint32_t experts, uint32_t groups, uint32_t used,
                             uint8_t* eligible) {
    if (groups < 2 || used == 0 || used >= groups || experts % groups) return false;
    const uint32_t per = experts / groups;
    if (per < 2) return false;
    for (uint32_t e = 0; e < experts; ++e) eligible[e] = 0;
    for (uint32_t pick = 0; pick < used; ++pick) {
        uint32_t best = groups;
        float bv = -INFINITY;
        for (uint32_t gi = 0; gi < groups; ++gi) {
            if (eligible[gi * per]) continue;  // already kept
            float t1 = -INFINITY, t2 = -INFINITY;
            for (uint32_t e = gi * per; e < (gi + 1) * per; ++e) {
                const float s = router_sigmoid(logits[e]) + (bias ? bias[e] : 0.0f);
                if (s > t1) { t2 = t1; t1 = s; }
                else if (s > t2) t2 = s;
            }
            const float score = t1 + t2;
            if (best == groups || score > bv) { bv = score; best = gi; }
        }
        for (uint32_t e = best * per; e < (best + 1) * per; ++e) eligible[e] = 1;
    }
    return true;
}
// The full group-limited router for one token: router_group_mask, then top-k over the eligible experts (selection
// order and ties as router_sigmoid_topk), weights from the unbiased sigmoid, norm and scale. `eligible` is E bytes of
// caller scratch. false (ids / w untouched) when the grouping is malformed or fewer than k experts stay eligible.
VJ_HD bool router_sigmoid_group_topk(const float* logits, const float* bias, uint32_t experts, uint32_t groups,
                                     uint32_t used, uint32_t k, bool norm, float scale, uint8_t* eligible,
                                     uint32_t* ids, float* w) {
    if (!router_group_mask(logits, bias, experts, groups, used, eligible)) return false;
    if (k > (experts / groups) * used) return false;
    for (uint32_t j = 0; j < k; ++j) {
        uint32_t best = experts;
        float bv = -INFINITY;
        for (uint32_t e = 0; e < experts; ++e) {
            if (!eligible[e]) continue;
            bool taken = false;
            for (uint32_t q = 0; q < j; ++q) taken = taken || ids[q] == e;
            if (taken) continue;
            const float s = router_sigmoid(logits[e]) + (bias ? bias[e] : 0.0f);
            if (best == experts || s > bv) { bv = s; best = e; }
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
    return true;
}

}  // namespace vegajet::vmmath
