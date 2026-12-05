// SPDX-License-Identifier: AGPL-3.0-only
// HY4 (hy_v4_flash) gated-softmax kpool and Engram injection math, shared by the VM kernels
// (ops/kernels/vj_universal_vm.hip) and their CPU tests. Ported from llama.cpp src/models/hy-v4-flash.cpp:
//   kpool  build_pool_select (:715): every indexer cache row is [value(dim) | gate(dim)], both linear in the normed
//          indexer key. A pool of kpool consecutive cells has key[c] = sum_m softmax_m(gate[m][c] + ape[m][c]) *
//          value[m][c] (per-channel softmax over the members, ggml_soft_max: max-subtracted), then RMS-norm with
//          indexer_compressor_norm and partial RoPE at the pool's first position (the following QkNormRopeKv op).
//          The token sees the complete pools before its own; its own (partial) pool is always kept (select_tail)
//          and the top-k picks min(n_pool, top_k / kpool - select_tail) pools (IndexerTopK keep / tail).
//   Engram build_engram (:457): rows [n_cols][head_dim] gathered by the host hash; each row RMS-normed (eps
//          1.1920929e-07) x engram_lookup_norm x valid; kv = engram_kv @ rows + engram_kv_b, viewed [hc + 1][D]:
//          key rows 0..hc-1, value row hc; per stream c: dot = sum_i rms(x_c)_i rms(key_c)_i gate_w[c][i] / sqrt(D),
//          gate_c = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)) (sign(0) = +1); signal = rms(value) x pre_gamma;
//          x_c += any x signal x (gate_c + hc_scale[c]) with any = step(sum valid).
#pragma once

#include "ops/kernels/vj_vm_math.hpp"

namespace vegajet::vmmath {

constexpr float kEngramEps = 1.1920929e-07f;

// Pooled key channel c of the pool whose first cell row is `first` (rows are 2*dim floats: value | gate).
VJ_HD float kpool_gate_channel(const float* cache, const float* ape, uint32_t dim, uint32_t kpool, uint64_t first,
                               uint32_t c) {
    float mx = -3.402823466e38f;
    for (uint32_t m = 0; m < kpool; ++m) mx = fmaxf(mx, cache[(first + m) * 2ull * dim + dim + c] + ape[uint64_t(m) * dim + c]);
    float den = 0.0f, num = 0.0f;
    for (uint32_t m = 0; m < kpool; ++m) {
        const float p = expf(cache[(first + m) * 2ull * dim + dim + c] + ape[uint64_t(m) * dim + c] - mx);
        den += p;
        num += p * cache[(first + m) * 2ull * dim + c];
    }
    return num / den;
}

// copysign gate of build_engram (sign(0) = +1, unlike ple_gate where 0 maps to 0)
VJ_HD float engram_gate(float dot_scaled) {
    const float mag = sqrtf(fmaxf(fabsf(dot_scaled), 1e-6f));
    return sigmoid(dot_scaled < 0.0f ? -mag : mag);
}

}  // namespace vegajet::vmmath
