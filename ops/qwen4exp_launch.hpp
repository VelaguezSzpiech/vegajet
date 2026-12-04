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
    uint32_t m;                  // ids == 0: tokens per wave (1..4), weights read once; x/y advance by x/y_stride
    uint32_t x_group;            // ids != 0: slots sharing one x vector (x = x + (slot / x_group) * x_stride)
};
struct RmsKA { uint64_t x, y, w; uint32_t n, w_stride; float eps; uint32_t w_mod; };  // w row = g % w_mod (0: g)
struct ScaleSiluKA { uint64_t x; uint32_t n, n_silu; float scale; uint32_t row; };  // silu if i % row < n_silu
struct HcMixOutKA { uint64_t xn, gate, out; uint32_t E, hc, m, pad; };
struct HcCombineKA { uint64_t res, out, inject; uint32_t E, hc, m, inj_stride; };
// rec (optional): FP32 rollback records, state after token t (t < m - 1) at rec + t * 3 * C
struct GdnConvKA { uint64_t x, state, w, out, rec; uint32_t C, m, x_stride, pad; };
// rec (optional): FP32 rollback records, state after token t (t < m - 1) at rec + t * nv * 128 * 128
struct GdnStepKA {
    uint64_t conv, ba, dt, a, state, z, norm_w, out, rec;
    uint32_t nk, nv;
    float eps;
    uint32_t m, conv_stride, ba_stride, z_stride, out_stride;
};
// AttnPrep / Attn: grid.y = token t (pos/cell/n_cells + t); per-token buffers are dense ([t][...])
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
struct RouterKA { uint64_t logits, ids, weights; uint32_t n_expert, n_used; };  // grid = tokens
struct SwigluKA { uint64_t g, u; uint32_t n, pad; };
struct MoeCombineKA { uint64_t d, weights, sd, sg, out; uint32_t E, n_used, m, pad; };
// rec (optional): history after token t (t < m - 1) at rec + t * (K - 1) * dil * hc * E
struct PlePostKA {
    uint64_t key, value, res, nkey, nquery, nconv, conv_w, hist, rec;
    uint32_t E, hc, K, dil;
    float eps;
    uint32_t m;
};
// out[t] = {argmax id (lowest on ties), value} of row t; grid = rows
struct ArgmaxKA { uint64_t x, out; uint32_t n, stride; };
constexpr uint32_t kMaxVerify = 4;  // tokens per trunk pass (MTP verify K + 1 <= 4)

} // namespace vegajet::qwen4exp_gpu
