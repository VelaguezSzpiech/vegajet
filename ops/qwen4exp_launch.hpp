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
// fused HC mixer (vj_q4x_hc_pre / vj_q4x_hc_post); rows = down_inject rows, li row stride = rows
struct HcRmsqKA { uint64_t res, normw, xn, xq, xd; uint32_t E, H; float eps; uint32_t pad; };
struct HcDownKA { uint64_t xq, xd, wq, wd, li; uint32_t D, rows, nsilu, m; float scale; uint32_t pad; };
struct HcPostKA { uint64_t li, wq, wd, xn, out; uint32_t E, li_stride, K, m; };
struct HcCombineKA { uint64_t res, out, inject; uint32_t E, hc, m, inj_stride; };
// rec (optional): FP32 rollback records, state after token t (t < m - 1) at rec + t * 3 * C
struct GdnConvKA { uint64_t x, state, w, out, rec; uint32_t C, m, x_stride, pad; };
// rec (optional): FP32 rollback records, state after token t (t < m - 1) at rec + t * nv * 128 * 128
struct GdnStepKA {
    uint64_t conv, ba, dt, a, state, z, norm_w, out, rec;
    uint32_t nk, nv;
    float eps;
    uint32_t m, conv_stride, ba_stride, z_stride, out_stride;
    uint32_t pad;
    uint64_t q8q, q8d;  // optional (0 = off): also store out as q8 blocks (vj_q4x_quant_q8 layout, K = out_stride)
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
    uint64_t q8q, q8d;  // optional (0 = off): also store out as q8 blocks (K = n_head * head_dim)
    uint32_t gqa, kv_off;  // TP head mapping (pad = q_off); gqa 0 = all heads local
};
// fused MoE front (vj_q4x_moe_a / vj_q4x_moe_b)
struct MoeAKA { uint64_t cur, xq, xd, rw, rl, shw, sg; uint32_t E, ne, m, quant_wgs, router_wgs, pad; };
struct MoeBKA {
    uint64_t rl, ids, wts, xq, xd, gq, gd, uq, ud, g, u, gsq, gsd, usq, usd, gs, us;
    uint32_t E, ff, fs, ne, nu, m, routed_wgs, pad;
};
// vj_q4x_tp_ar: tx[r] = peer r's RX bank for this rank, rx[r] = this rank's RX bank written by r, pfl/lfl flags
struct TpArKA { uint64_t x, out, tx[4], rx[4], pfl[4], lfl[4]; uint32_t n, m, epoch, rank, nranks, pad; };
// persistent super-kernels (vj_q4x_super_gdn / _moe): one recorded dispatch = one 256 B step
struct SuperStep { uint32_t op, gx, gy, pad; uint8_t ka[240]; };
static_assert(sizeof(SuperStep) == 256, "SuperStep layout");
struct SuperKA {
    uint64_t steps, bar, bar_base;
    uint32_t nsteps, wgs, epoch_base, pad;
    uint64_t prof;  // VJ_Q4_SUPER_PROF: this launch's nsteps + 1 stamp slots (step starts, kernel end); 0 = off
};
constexpr uint64_t kSuperProfCap = 1ull << 22;  // stamp slots per rank
constexpr uint64_t kSuperArSlotBytes = 2ull * 1048576ull;  // = kfd::kArSlotBytes (ping-pong AllReduce bank)
struct BarProbeKA { uint64_t bar, sink; uint32_t n, wgs, base, sleep; };  // vj_q4x_bar_probe
struct PleGatherKA { uint64_t table, rows, out; uint32_t row_lo, row_hi, dim, heads; };  // vj_q4x_ple_gather
// vj_q4x_draft_embed (MTP chained drafts, one workgroup): picks[j] = *amax (the previous draft's {id, val}); if emb,
// out[0..dim) = dequant of Q8_0 row amax->id of table (rows < n_rows; GGUF block layout: f16 d + 32 int8) exactly as
// the host embed (d * q, non-finite scale -> 0).
struct DraftEmbedKA { uint64_t table, amax, out, picks; uint32_t n_rows, dim, j, emb; };
struct RouterKA { uint64_t logits, ids, weights; uint32_t n_expert, n_used; };  // grid = tokens
struct SwigluKA { uint64_t g, u; uint32_t n, pad; uint64_t q8q, q8d; };  // q8q/q8d optional: flat q8 blocks of g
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
struct ArgmaxPartKA { uint64_t x, part; uint32_t n, stride, chunk, pad; };  // vj_q4x_argmax_part
struct ArgmaxRedKA { uint64_t part, out; uint32_t parts, pad; };            // vj_q4x_argmax_reduce
constexpr uint32_t kMaxVerify = 4;  // tokens per trunk pass (MTP verify K + 1 <= 4)

// q8 activations for the DP4A path: rows of K floats (x + r * x_stride) -> int8 (q + r * q_stride bytes) and one
// f32 scale per 32 (d + r * d_stride), ggml quantize_row_q8_0_ref rounding (d = f16(amax / 127), q = round(x / d)).
// Grid: (ceil(K / 256), rows), 256 threads: a half-wave per block of 32.
struct QuantQ8KA { uint64_t x, q, d; uint32_t K, rows, x_stride, q_stride, d_stride, pad; };
// VJ_Q8_DP4A GEMV: planar int8 rows (wq, row-major, cols bytes per row) + f16 scales per 32 (wd) against q8
// activations. Lanes per row = min(64, cols / 16) (several rows per wave for small K). Slot / token addressing
// as GemvKA: ids != 0 -> expert rows, x row = slot / x_group; ids == 0 && m > 1 -> m tokens per wave.
struct GemvQ8KA {
    uint64_t wq, wd, xq, xd, y, ids;
    uint32_t rows, cols, xq_stride, xd_stride, y_stride, m, x_group, accumulate;
    float scale;
    uint32_t pad;
};

struct BwKA {  // vj_q4x_bw_read (--hbm-probe)
    uint64_t base, out, bytes;
    uint32_t mode, unroll, row_bytes, pitch;
};

struct StampKA {
    uint64_t buf;
    uint32_t idx, pad;
};

} // namespace vegajet::qwen4exp_gpu
