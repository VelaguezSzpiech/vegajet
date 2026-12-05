// SPDX-License-Identifier: AGPL-3.0-only
#include "core/rope_table.hpp"

#include <algorithm>
#include <cmath>

namespace vegajet::blueprint {
namespace {

// (float)M_PI, spelled out: M_PI is not defined under a strict -std=c++17.
constexpr float kPi = 3.14159265358979323846f;

bool scaling_none(const Dims& d) { return d.rope_scaling_type.empty() || d.rope_scaling_type == "none"; }

// llama-context.cpp: a "none" scaling never scales (freq_scale is forced to 1); otherwise the stored factor divides.
float freq_scale(const Dims& d) { return scaling_none(d) || d.rope_scale <= 0.0f ? 1.0f : 1.0f / d.rope_scale; }

// llama-context.cpp: a negative <arch>.rope.scaling.yarn_ext_factor means "not set": 1 for yarn, 0 otherwise.
float ext_factor(const Dims& d) {
    if (d.yarn_ext_factor >= 0.0f) return d.yarn_ext_factor;
    return d.rope_scaling_type == "yarn" ? 1.0f : 0.0f;
}

// ggml.c ggml_rope_yarn_corr_dim: solving n_rot = 2pi * x * base^((2 * max_pos_emb) / n_dims) for x.
float yarn_corr_dim(int n_dims, int n_ctx_orig, float n_rot, float base) {
    return n_dims * std::log(n_ctx_orig / (n_rot * 2.0f * kPi)) / (2.0f * std::log(base));
}

// ggml.c ggml_rope_yarn_corr_dims with truncate = false (llama.cpp never sets the rope op's truncate flag).
void yarn_corr_dims(int n_dims, int n_ctx_orig, float base, float beta_fast, float beta_slow, float dims[2]) {
    const float start = yarn_corr_dim(n_dims, n_ctx_orig, beta_fast, base);
    const float end = yarn_corr_dim(n_dims, n_ctx_orig, beta_slow, base);
    dims[0] = std::max(0.0f, start);
    dims[1] = std::min(static_cast<float>(n_dims - 1), end);
}

// ggml-cpu/ops.cpp rope_yarn_ramp. i0 is the even head index, so i0 / 2 is the pair index (integer division).
float yarn_ramp(float low, float high, int i0) {
    const float y = (i0 / 2 - low) / std::max(0.001f, high - low);
    return 1.0f - std::min(1.0f, std::max(0.0f, y));
}

// llama-model.cpp get_yarn_attn_factor's get_mscale with mscale == 1 (rope_yarn_log_multiplier is not modelled).
float mscale_of(float scale) { return scale <= 1.0f ? 1.0f : 0.1f * std::log(scale) + 1.0f; }

}  // namespace

uint32_t rope_rot_dims(const Dims& d, uint32_t head_dim) {
    uint32_t rot = d.rope_dims ? d.rope_dims : head_dim;
    if (head_dim && rot > head_dim) rot = head_dim;  // a rotary width wider than the head cannot be built
    return rot;
}

std::vector<float> rope_inv_freq(const Dims& d, uint32_t head_dim) {
    std::vector<float> out;
    const uint32_t rot = rope_rot_dims(d, head_dim);
    if (rot < 2 || rot % 2) return out;  // ggml asserts an even rotary width of at least 2
    const uint32_t pairs = rot / 2;
    const float base = d.rope_base > 0.0f ? d.rope_base : 10000.0f;
    const float theta_scale = std::pow(base, -2.0f / static_cast<float>(rot));
    const float fs = freq_scale(d);
    // YaRN needs the train context for its correction range. Without <arch>.rope.scaling.original_context_length the
    // mix is undefined (llama.cpp falls back to n_ctx_train, which Dims does not carry), so the table stays plain.
    const float ext = d.rope_orig_ctx ? ext_factor(d) : 0.0f;
    float corr[2] = {0.0f, 0.0f};
    if (ext != 0.0f)
        yarn_corr_dims(static_cast<int>(rot), static_cast<int>(d.rope_orig_ctx), base, d.yarn_beta_fast,
                       d.yarn_beta_slow, corr);
    out.reserve(pairs);
    float theta = 1.0f;  // ggml starts this at the token position and multiplies it by theta_scale per pair
    for (uint32_t p = 0; p < pairs; ++p) {
        float invf = theta;
        if (ext != 0.0f) {
            const float ramp_mix = yarn_ramp(corr[0], corr[1], static_cast<int>(2 * p)) * ext;
            invf = fs * invf * (1.0f - ramp_mix) + invf * ramp_mix;
        } else {
            invf *= fs;
        }
        out.push_back(invf);
        theta *= theta_scale;
    }
    return out;
}

float rope_mscale(const Dims& d, uint32_t) {
    const float attn = d.rope_attn_factor > 0.0f ? d.rope_attn_factor : 1.0f;      // <arch>.rope.scaling.attn_factor
    const float yarn_attn = d.yarn_attn_factor > 0.0f ? d.yarn_attn_factor : 1.0f;  // <arch>.rope.scaling.yarn_attn_factor
    // llama-model.cpp get_yarn_attn_factor REPLACES the magnitude with get_mscale(1/freq_scale) when the mix is on
    // (the file's yarn_attn_factor is dropped), and llama-context.cpp divides out exactly the
    // (1 + 0.1*log(1/freq_scale)) ggml re-applies, leaving get_mscale(rope_scale); rope.scaling.attn_factor still
    // multiplies on top. With the mix off the magnitude is yarn_attn_factor * rope.scaling.attn_factor.
    // Gate on rope_orig_ctx like the table: both stand or fall with the YaRN correction range.
    if (ext_factor(d) != 0.0f && d.rope_orig_ctx)
        return attn * mscale_of(d.rope_scale > 0.0f ? d.rope_scale : 1.0f);
    return attn * yarn_attn;
}

}  // namespace vegajet::blueprint
