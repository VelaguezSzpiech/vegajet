// SPDX-License-Identifier: AGPL-3.0-only
// bailingmoe3 (Ling-3.2-Air) group-limited sigmoid top-8 MoE router for gfx906.
//
// Exact port of llama.cpp src/llama-graph.cpp build_moe_ffn with n_expert_groups = 8, n_group_used = 4,
// gating = SIGMOID (expert_gating_func = 2), exp_probs_b, norm_w = true, w_scale = 2.5:
//   p      = sigmoid(logit)                          ggml_sigmoid: 1/(1+expf(-x))
//   sel    = p + exp_probs_b                         ggml_add (fp32); p stays unbiased for the weights
//   gscore = sum of the top-2 sel of each 64-expert group   (argsort_top_k(2) + get_rows + sum_rows;
//            sum_rows accumulates in double and rounds once -> (float)((double)a + (double)b))
//   groups = top-4 gscore; experts of the other 4 groups are set to -inf
//   ids    = top-8 of the masked sel (descending)
//   w_j    = p[ids_j]; w_j /= max((float)(double-sum_j w_j), 6.103515625e-5); w_j *= 2.5
// Tie-breaking: ggml sorts with std::sort (not stable), so ties are implementation-defined there; this
// kernel fixes the VegaJet rule (vj_vm_router.hpp): equal keys -> the LOWER index wins, both for groups and
// experts. Group scores are tie-order independent (a tie in the top-2 values gives the same sum).
//
// Mapping: one work-group of 512 threads per token (grid.x = M tokens); wave w == expert group w, lane ==
// expert inside the group. Top-2 / top-8 are wave64 butterfly arg-max reductions on (value, index) with
// the index tie-break, so every lane converges to the same winner; 2 work-group barriers in total.
// No global->LDS loads, no atomics, no fences.
#include "vj_ling_common.hiph"

namespace {

using vjling::RouterArgs;

struct Cand { float v; uint32_t i; float p; };

// Wave64 arg-max on (v desc, i asc); p rides along. All lanes return the same winner.
VJ_DEV Cand wave_argmax(Cand c) {
#define VJ_ARGMAX_STEP(M)                                                       \
    {                                                                           \
        const float    ov = vjling::xor_f32<M>(c.v);                            \
        const uint32_t oi = vjling::xor_u32<M>(c.i);                            \
        const float    op = vjling::xor_f32<M>(c.p);                            \
        const bool take = (ov > c.v) || (ov == c.v && oi < c.i);                \
        c.v = take ? ov : c.v; c.i = take ? oi : c.i; c.p = take ? op : c.p;    \
    }
    VJ_ARGMAX_STEP(32) VJ_ARGMAX_STEP(16) VJ_ARGMAX_STEP(8)
    VJ_ARGMAX_STEP(4)  VJ_ARGMAX_STEP(2)  VJ_ARGMAX_STEP(1)
#undef VJ_ARGMAX_STEP
    return c;
}

}  // namespace

extern "C" __global__ __launch_bounds__(512, 2)
void vj_ling_group_router_top8_kernel(const RouterArgs a) {
    using namespace vjling;
    __shared__ float    s_gscore[kRouterGroups];
    __shared__ float    s_cv[kRouterGroups * kRouterTopK];
    __shared__ uint32_t s_ci[kRouterGroups * kRouterTopK];
    __shared__ float    s_cp[kRouterGroups * kRouterTopK];

    const uint32_t tok  = blockIdx.x;
    const uint32_t e    = threadIdx.x;       // expert id 0..511
    const uint32_t grp  = e >> 6;            // == wave
    const uint32_t lane = e & 63u;

    const float x = a.logits[static_cast<uint64_t>(tok) * a.logit_stride + e];
    const float p = sigmoid_ref(x);
    const float sel = a.bias ? p + a.bias[e] : p;

    // ---- group score: top-2 of the group's selection values, summed in double ----
    Cand c{sel, e, p};
    const Cand t1 = wave_argmax(c);
    c.v = (e == t1.i) ? -INFINITY : sel;
    const Cand t2 = wave_argmax(c);
    if (lane == 0u) s_gscore[grp] = static_cast<float>(static_cast<double>(t1.v) + static_cast<double>(t2.v));
    __syncthreads();

    // ---- group selection: rank = #groups that beat this one (higher score, or equal and lower index) ----
    const float my = s_gscore[grp];
    uint32_t rank = 0;
    #pragma unroll
    for (uint32_t g = 0; g < kRouterGroups; ++g) {
        const float o = s_gscore[g];
        rank += (o > my || (o == my && g < grp)) ? 1u : 0u;
    }

    // ---- per selected group: local top-8 (8 butterfly rounds); others publish empty candidates ----
    if (rank < kRouterGroupUsed) {
        c = Cand{sel, e, p};
        #pragma unroll 1
        for (uint32_t j = 0; j < kRouterTopK; ++j) {
            const Cand b = wave_argmax(c);
            if (lane == j) { s_cv[grp * 8u + j] = b.v; s_ci[grp * 8u + j] = b.i; s_cp[grp * 8u + j] = b.p; }
            if (e == b.i) c.v = -INFINITY;
        }
    } else if (lane < kRouterTopK) {
        s_cv[grp * 8u + lane] = -INFINITY; s_ci[grp * 8u + lane] = 0xFFFFFFFFu; s_cp[grp * 8u + lane] = 0.0f;
    }
    __syncthreads();

    // ---- wave 0: merge the 64 candidates into the final top-8, weights in selection order ----
    if (grp == 0u) {
        c = Cand{s_cv[lane], s_ci[lane], s_cp[lane]};
        double   sum  = 0.0;                     // ggml_vec_sum_f32: ggml_float accumulation, in order
        uint32_t mine_i = 0;
        float    mine_p = 0.0f;
        #pragma unroll 1
        for (uint32_t j = 0; j < kRouterTopK; ++j) {
            const Cand b = wave_argmax(c);
            sum += static_cast<double>(b.p);
            if (lane == j) { mine_i = b.i; mine_p = b.p; }
            if (c.i == b.i) c.v = -INFINITY;
        }
        if (lane < kRouterTopK) {
            float w = mine_p;
            if (a.norm_w) {
                float s = static_cast<float>(sum);
                s = s < 6.103515625e-5f ? 6.103515625e-5f : s;    // ggml_clamp(sum, F16 min, inf)
                w = w / s;                                        // ggml_div
            }
            if (a.w_scale != 0.0f && a.w_scale != 1.0f) w = w * a.w_scale;   // ggml_scale
            a.ids[static_cast<uint64_t>(tok) * kRouterTopK + lane]     = static_cast<int32_t>(mine_i);
            a.weights[static_cast<uint64_t>(tok) * kRouterTopK + lane] = w;
        }
    }
}
