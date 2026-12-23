// SPDX-License-Identifier: AGPL-3.0-only
// vj_gemv_q8_fused: VJ_Q8_DP4A multi-segment GEMV with fused q8 activation quantization.
// ABI and semantics: ops/gemv_q8_fused.hpp. One dispatch replaces (quantize + N GEMVs that share an input).
#include <hip/hip_runtime.h>
#include <cstdint>

#include "ops/gemv_q8_fused.hpp"

#include "ops/kernels/vj_gemv_q8_body.hiph"

extern "C" __global__ __launch_bounds__(256) void vj_gemv_q8_fused(GemvQ8FusedKA k) {
    gemv_q8_body<false, false>(k, blockIdx.x, blockIdx.y, nullptr);
}

// Same product, y = relu(16 tanh(y / 16))^2 (scale and accumulate are ignored).
extern "C" __global__ __launch_bounds__(256) void vj_gemv_q8_fused_act(GemvQ8FusedKA k) {
    gemv_q8_body<false, true>(k, blockIdx.x, blockIdx.y, nullptr);
}

// x is rows of heads of 64 values that still need RMSNorm(eps 1e-5) times onorm[64 h + j] (the output of
// vj_m5n_gdp_step4): applied while quantizing, no separate launch. K must be a multiple of 64.
extern "C" __global__ __launch_bounds__(256) void vj_gemv_q8_fused_hnorm(GemvQ8FusedKA k, uint64_t onorm) {
    gemv_q8_body<true, false>(k, blockIdx.x, blockIdx.y, VJ_GLOBAL_PTR(const float, onorm));
}
