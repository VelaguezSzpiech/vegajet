// SPDX-License-Identifier: AGPL-3.0-only
// Kernarg ABI of the Ling-3.2-Air opt-in W4 straight-line MLA kernels (ops/kernels/vj_ling_mla_w4.hip).
//
// One by-value struct serves all four phase kernels (VJ_LING_W4_MLA_STRAIGHT=1, default ON under
// VEGAJET_DENSE_W4=1). Each dispatch fills the fields its kernel reads; the struct is a multiple of 8 bytes so
// the implicit block starts at kernarg_bytes.
//
// Weight encodings:
//   * dense projections (attn_q / attn_kv_a_mqa / attn_gate / attn_output): VJ_Q4_DOT8 images as uploaded by
//     VEGAJET_DENSE_W4=1 (nibble plane plane0 = rows * cols / 2, FP16 scales plane1 = rows * cols/32 * 2);
//   * attn_k_b / attn_v_b: compact FP16 rows (rows * cols * 2 B), replacing the FP32 image.
// Activations are the usual Q8_1 pair staged in LDS (permuted SoA for the XOR-8 Q4 dot).
#pragma once

#include <cstddef>
#include <cstdint>

namespace vjling {
namespace straight {

struct alignas(8) MlaW4Proj {
    uint64_t w = 0;      // VJ_Q4_DOT8 nibble plane of this row slice
    uint64_t ws = 0;     // FP16 block-scale plane of this row slice
    uint64_t y = 0;      // FP32 output [rows]
    uint32_t rows = 0;   // rows in this slice
    uint32_t cols = 0;   // reduction width (multiple of 32)
};
static_assert(sizeof(MlaW4Proj) == 32, "MlaW4Proj ABI size");

struct alignas(8) MlaW4Args {
    // ---- phase A: vj_ling_mla_proj_w4 -- fold + RMSNorm + Q8_1 staging + q_n / q_p / kvl / kpe / gate ----
    uint64_t hidden = 0;                 // [d] running residual (or the folded row when delta is null)
    uint64_t delta = 0;                  // [d] previous block output, or 0
    uint64_t hout = 0;                   // [d] fold destination, or 0
    uint64_t gate = 0;                   // attn_norm gamma [d]
    MlaW4Proj proj[5] = {};              // q_n, q_p, kvl, kpe, gate rows
    uint32_t d = 0;                      // == 2560 on Ling-3.2-Air
    uint32_t pos = 0;                    // token position (patched per token; phases B and C read it)
    float eps = 0.0f;                    // attention.layer_norm_rms_epsilon
    uint32_t pad0 = 0;

    // ---- phase B: vj_ling_mla_post_w4 -- kv RMSNorm + RoPE + KV store + MlaAbsorb (FP16 k_b) ----
    // Phase B occupies exactly 128 bytes (offsets 208..335), which phase D never reads. When a sharded
    // vj_ling_mla_out_w4 launch needs the inline BAR0 AllReduce, that 128-byte window overlays a
    // vegajet::vmar::ArTileDesc (phase D treats kv_norm_gamma..pad3 as that descriptor; all zero means
    // no AllReduce, the replicated Ling plan). MlaW4Args stays 480 B, so the .hsaco is ABI-identical.
    uint64_t kv_norm_gamma = 0;          // [kv_lora]
    uint64_t kvl = 0;                    // [kv_lora] raw kv_a projection
    uint64_t kvn = 0;                    // [kv_lora] normalized latent (written)
    uint64_t qn = 0;                     // [heads][nope] q_nope projection
    uint64_t qp = 0;                     // [heads][rope] q_rope projection (rotated in place)
    uint64_t kpe = 0;                    // [rope] shared rotary key (rotated in place)
    uint64_t qa = 0;                     // [heads][kv_lora] absorbed query (written)
    uint64_t kb = 0;                     // attn_k_b FP16 [heads * kv_lora][nope]
    uint64_t rope_invf = 0;              // float[rope/2] inverse frequencies
    uint64_t cache_k = 0;                // FP16 latent cache [ctx][kv_lora]
    uint64_t cache_v = 0;                // FP16 rot-key cache [ctx][rope]
    uint64_t page_table = 0;             // u32 page table [pages]
    uint32_t kv_lora = 0;
    uint32_t rope = 0;
    uint32_t nope = 0;
    uint32_t heads = 0;
    uint32_t page_tokens = 0;
    uint32_t pad1 = 0, pad2 = 0, pad3 = 0;

    // ---- phase C: vj_ling_mla_latent_w4 -- absorbed LatentAttention (FP16 value up-projection) ----
    uint64_t lat_query = 0;              // [heads][kv_lora] qa
    uint64_t lat_rot_query = 0;          // [heads][rope] qp
    uint64_t lat_latent = 0;             // FP16 cache_k
    uint64_t lat_rot_key = 0;            // FP16 cache_v
    uint64_t lat_vb = 0;                 // attn_v_b FP16 [heads * out_dim][kv_lora]
    uint64_t lat_out = 0;                // [heads * out_dim] FP32
    uint64_t lat_ws = 0;                 // Split-KV workspace (240 x 5376 B + 136 x 128 B barriers)
    uint32_t lat_heads = 0;
    uint32_t lat_rank = 0;
    uint32_t lat_rot_dim = 0;
    uint32_t lat_out_dim = 0;
    uint32_t lat_pad = 0;
    float lat_scale = 0.0f;

    // ---- phase D: vj_ling_mla_out_w4 -- GatedNorm O*sigmoid(gt) -> Q8_1 + attn_output Q4 GEMV ----
    uint64_t o_va = 0;                   // [heads * v_head_dim] LatentAttention output
    uint64_t gt_va = 0;                  // [heads] per-head gate
    uint64_t attn_out_w = 0;             // attn_output Q4 nibble plane [rows][cols/2]
    uint64_t attn_out_ws = 0;            // attn_output FP16 scales [rows][cols/32]
    uint64_t attn_out_y = 0;             // [rows] block output
    uint32_t attn_out_rows = 0;
    uint32_t attn_out_cols = 0;          // heads * v_head_dim
    uint32_t v_head_dim = 0;
    uint32_t pad4 = 0;

    uint64_t status = 0;                 // IoBlock status word (bit 1 = wait timeout), or 0
};
static_assert(sizeof(MlaW4Args) % 8 == 0, "MlaW4Args must be a multiple of 8 bytes");

// M-token verify form (VEGAJET_LING_VERIFY=2..6): the four straight-line W4 MLA kernels of ops/kernels/vj_ling_verify_m.hip.
// Token m of every per-token arena value starts at its M = 1 address + m * (its width); weights, KV caches, the page
// table, the RoPE table and the Split-KV workspace stay shared. `pos` is token 0's position: phases B and C run
// positions pos .. pos+M-1, and LatentAttention token m attends causally to positions 0 .. pos+m.
struct alignas(8) MlaW4MArgs {
    MlaW4Args p;      //   0  (480 B)
    uint32_t  M;      // 480  tokens in this verify batch (2..6)
    uint32_t  pad;    // 484
};
static_assert(sizeof(MlaW4Args) == 480 && offsetof(MlaW4Args, pos) == 196, "MlaW4Args layout");
static_assert(offsetof(MlaW4Args, lat_query) - offsetof(MlaW4Args, kv_norm_gamma) == 128,
              "phase B window overlays one ArTileDesc for vj_ling_mla_out_w4");
static_assert(sizeof(MlaW4MArgs) == 488 && offsetof(MlaW4MArgs, M) == 480, "MlaW4MArgs ABI");

// Split-KV workspace geometry of the M = 1 LatentAttention kernel (also used by vj_vm_mla_block): 240 slots of
// [acc(512) | mx | den] FP32 followed by 136 per-head barrier lines (counter and sense on separate 64 B lines).
constexpr uint64_t kMlaW4SplitSlotBytes = 528ull * 4ull;
constexpr uint64_t kMlaW4SplitDataBytes = 240ull * kMlaW4SplitSlotBytes;
constexpr uint64_t kMlaW4SplitBarBytes  = 136ull * 128ull;

constexpr uint32_t kMaxKvW4 = 512u;
constexpr uint32_t kMaxRopeW4 = 64u;
constexpr uint32_t kMaxAttrW4 = 4096u;

inline uint32_t mla_proj_grid(uint32_t max_rows) {
    const uint32_t groups = (max_rows + 7u) / 8u;
    return groups < 240u ? (groups ? groups : 1u) : 240u;
}
inline uint32_t mla_post_grid(uint32_t heads, uint32_t kv_lora) {
    const uint64_t rows = static_cast<uint64_t>(heads) * kv_lora;
    const uint64_t groups = (rows + 7u) / 8u;
    return groups < 240u ? static_cast<uint32_t>(groups ? groups : 1u) : 240u;
}
inline uint32_t mla_out_grid(uint32_t rows) {
    const uint32_t groups = (rows + 7u) / 8u;
    return groups < 240u ? (groups ? groups : 1u) : 240u;
}

}  // namespace straight
}  // namespace vjling
