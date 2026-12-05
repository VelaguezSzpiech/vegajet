// SPDX-License-Identifier: AGPL-3.0-only
// RoPE inverse-frequency table: the per-pair theta multipliers ggml's rope op builds, from the blueprint's
// <arch>.rope.* metadata. A kernel that computes angle = position * inv_freq[p] and then sincos() consumes this.
//
// ggml (ggml/src/ggml-cpu/ops.cpp ggml_compute_forward_rope_f32 + ggml_rope_cache_init) keeps one angle per rotated
// pair: theta starts at the token position and is multiplied by theta_scale = freq_base^(-2/n_rot) for every pair;
// rope_yarn() then mixes the extrapolated angle with the interpolated one for YaRN. So the table is
//   none    exact: inv_freq[p] = freq_base^(-2p/rot)
//   linear  exact: inv_freq[p] = freq_base^(-2p/rot) / rope.scaling.factor (llama-context.cpp forces freq_scale = 1
//                  when the scaling type is none, so only a stored factor divides)
//   yarn    exact for the ANGLE: inv_freq[p] = fs*i*(1-ramp_mix) + i*ramp_mix with i = freq_base^(-2p/rot),
//                  fs = 1/rope.scaling.factor, ramp_mix = rope_yarn_ramp(corr_dims, 2p) * ext_factor and corr_dims
//                  from ggml_rope_yarn_corr_dims(..., truncate = false); llama.cpp never sets the op's truncate flag.
//
// Deliberately not in the table:
//   * YaRN's magnitude (mscale). ggml multiplies cos/sin by attn_factor * (1 + 0.1*log(1/freq_scale)) and
//     llama-context.cpp pre-divides exactly that, so the net cos/sin scale is rope_mscale() - see there. A kernel
//     doing only angle = position * inv_freq[p]; sincos(...) ignores it: exact for none/linear (scale 1) and for any
//     model without rope.scaling.*, and short by rope_mscale() for yarn with the extrapolation mix on.
//   * mRoPE section tables (<arch>.rope.dimension_sections, qwen4exp stores [11,11,10,0]): rotation over several
//     position ids, which this engine does not build (it is a text-only, single-position decoder).
//   * Per-layer bases (<arch>.rope.freq_base_swa on hy_v4_flash) and stored freq-factor tensors (rope_freqs,
//     rope_factors_long/short). Dims carries one base, so a model mixing bases needs one table per base.
#pragma once

#include "models/model_blueprints.hpp"

#include <cstdint>
#include <vector>

namespace vegajet::blueprint {

// Rotary width per head: dims.rope_dims, or head_dim when <arch>.rope.dimension_count is absent (0 = full rotary).
// head_dim is the width the model actually rotates (attention.key_length, or key_length_mla for absorbed MLA);
// pass 0 when it is unknown and only rope_dims is meaningful.
uint32_t rope_rot_dims(const Dims& d, uint32_t head_dim);

// rot_dims/2 inverse frequencies, pair p rotating head dims 2p and 2p+1. Empty when the rotary width is odd or
// below 2 (ggml asserts both). Layers with Description::no_rope[L] set skip the rotation altogether.
std::vector<float> rope_inv_freq(const Dims& d, uint32_t head_dim);

// The cos/sin magnitude llama.cpp ends up applying after llama-context.cpp and get_yarn_attn_factor:
//   mix off (ext_factor 0):  rope.scaling.attn_factor * rope.scaling.yarn_attn_factor
//   mix on  (ext_factor != 0, rope_orig_ctx set): rope.scaling.attn_factor * get_mscale(rope_scale), the file's
//                            yarn_attn_factor dropped, mscale taken as 1 (rope.scaling.yarn_log_multiplier ignored)
// 1.0 for none/linear and for every shipped fixture. The GPU kernel does not apply it today.
float rope_mscale(const Dims& d, uint32_t head_dim);

}  // namespace vegajet::blueprint
