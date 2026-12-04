// SPDX-License-Identifier: AGPL-3.0-only
// Kernarg ABI of ops/kernels/vj_qwen4exp.hip (Qwen4Exp decode kernels). Shared by device code and the host runner
// (models/qwen4exp/qwen4exp_gpu.cpp); every struct is passed by value, all pointers are GPU VAs.
#pragma once
#include <cstdint>

namespace vegajet::qwen4exp_gpu {

constexpr uint32_t kTypeF32 = 0, kTypeF16 = 1, kTypeQ8_0 = 8, kTypeBF16 = 30;  // GGML type ids
constexpr uint32_t kMaxAttnCells = 8192;  // v1 decode attention keeps all scores in LDS

struct GemvKA {
    uint64_t w, x, y, ids;      // ids: int32 expert ids per slot (0 = use row0)
    uint64_t row0;              // first weight row when ids == 0
    uint32_t rows, cols, type, row_bytes;
    uint32_t x_stride, y_stride; // floats between slots
    uint32_t accumulate;
    float scale;
};
struct RmsKA { uint64_t x, y, w; uint32_t n, w_stride; float eps; uint32_t pad; };
struct ScaleSiluKA { uint64_t x; uint32_t n, n_silu; float scale; uint32_t pad; };
struct HcMixOutKA { uint64_t xn, gate, out; uint32_t E, hc; };
struct HcCombineKA { uint64_t res, out, inject; uint32_t E, hc; };
struct GdnConvKA { uint64_t x, state, w, out; uint32_t C, pad; };
struct GdnStepKA {
    uint64_t conv, ba, dt, a, state, z, norm_w, out;
    uint32_t nk, nv;
    float eps;
    uint32_t pad;
};
struct AttnPrepKA {
    uint64_t qf, kc, vc, q_norm, k_norm, q, gate, kcache, vcache;
    uint32_t n_head, n_head_kv, head_dim, n_rot, cell, pos;
    float rope_base, eps;
};
struct AttnKA {
    uint64_t q, gate, kcache, vcache, out;
    uint32_t n_head, n_head_kv, head_dim, n_cells;
    float scale;
    uint32_t pad;
};
struct RouterKA { uint64_t logits, ids, weights; uint32_t n_expert, n_used; };
struct SwigluKA { uint64_t g, u; uint32_t n, pad; };
struct MoeCombineKA { uint64_t d, weights, sd, sg, out; uint32_t E, n_used; };
struct PlePostKA {
    uint64_t key, value, res, nkey, nquery, nconv, conv_w, hist;
    uint32_t E, hc, K, dil;
    float eps;
    uint32_t pad;
};

} // namespace vegajet::qwen4exp_gpu
