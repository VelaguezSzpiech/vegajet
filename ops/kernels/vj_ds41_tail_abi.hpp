// SPDX-License-Identifier: AGPL-3.0-only
// ABI of the opt-in VJ_DS41_SHARD_ENGRAM_AND_TAIL=1 fused non-core tail launches
// (ops/kernels/vj_ds41_tail_fused.hip, object vj_ds41_tail_fused.hsaco):
//   vj_ds41_idx_front_fused : indexer.attn_q_b + indexer.proj + optional compressor value/gate projections
//                             in one heterogeneous persistent GEMV launch.
//   vj_ds41_idx_tail_fused  : optional pool -> quant -> indexer.attn_k -> k_norm -> rope -> fp4(ikey/cmp)
//                             followed by fp4(iq) -> idx_score -> idx_select_fast in one 64-WG launch.
#pragma once

#include <stdint.h>
#include <stddef.h>

namespace vegajet::vjds41tail {

// Fixed scratch partition inside the existing 65,536 B dual-Split-K scratch block. Only the proj and compressor
// rows are narrow enough to need Split-K; the q_b rows run full-row tiles. All counters are self-reset by the last
// split arrival, exactly like vj_ds41_trunk_gemv_sk.
inline constexpr uint32_t kProjPartialsOff = 0u;          // [rows_proj <= 32][chunks <= 8] f32 = 1,024 B
inline constexpr uint32_t kProjCountersOff = 1024u;       // [ceil(rows_proj/8) <= 4] u32 = 16 B
inline constexpr uint32_t kCkvPartialsOff  = 2048u;       // [rows_ckv <= 512][chunks <= 8] f32 = 16,384 B
inline constexpr uint32_t kCkvCountersOff  = 18432u;      // [ceil(rows_ckv/8) <= 64] u32 = 256 B
inline constexpr uint32_t kCgatePartialsOff = 20480u;     // [rows_cgate <= 512][chunks <= 8] f32 = 16,384 B
inline constexpr uint32_t kCgateCountersOff = 36864u;     // [ceil(rows_cgate/8) <= 64] u32 = 256 B
inline constexpr uint32_t kFrontScratchBytes = 40960u;
inline constexpr uint32_t kFrontMaxWgs = 360u;

// Scale planes are derived from each weight pointer and its row/column geometry (plane 0 = rows * cols for Q8,
// rows * cols/2 for the q_b W4A4 image), and the narrow row/split fields are packed to keep the by-value kernarg
// inside the kernel's scalar-register budget (zero SGPR/VGPR spills at <=40 VGPR).
struct alignas(16) IdxFrontArgs {
    uint64_t w_qb = 0, x_qb = 0, xs_qb = 0, y_qb = 0;
    uint64_t w_proj = 0, x_hid = 0, xs_hid = 0, y_proj = 0;
    uint64_t w_ckv = 0, y_ckv = 0;
    uint64_t w_cgate = 0, y_cgate = 0;
    uint64_t scratch = 0;
    uint32_t cols_qb = 0, cols_hid = 0;
    // rows_pack0 = rows_qb | rows_proj << 16; rows_pack1 = rows_ckv | rows_cgate << 16 (zero = no gate).
    uint32_t rows_pack0 = 0, rows_pack1 = 0;
    // split_pack = split_proj | split_ckv << 4 | split_cgate << 8 | chunks_hid << 12.
    uint32_t split_pack = 0, reserved = 0;
};
static_assert(sizeof(IdxFrontArgs) == 128, "IdxFrontArgs ABI size");
static_assert(offsetof(IdxFrontArgs, scratch) == 96, "IdxFrontArgs scratch offset");

// The 64-WG fused tail launch. The first four phased ops are present only when has_pool != 0:
//   Pool -> QuantizeF32(Q8) -> GemvQ8Dp4a(indexer.attn_k) -> RmsF32(indexer.k_norm)
// followed by the indexer source tail:
//   fp4(iq) -> score over ikey_src -> select_fast.
// ikey_base/cmp_base are per-token row pointers patched by the engine as kind-3 Ps41PosPatch rows
// (base + (pos / ratio) * stride); pos and n are patched as kind-0 and kind-1 respectively.
struct alignas(16) IdxTailArgs {
    uint64_t cv = 0, cg = 0, norm_w = 0, pool = 0, lat = 0;   // lat = cln
    uint64_t clq = 0, cls = 0, ik = 0, ikn = 0;
    uint64_t w_ak = 0, ws_ak = 0;
    uint64_t k_norm = 0, rope_table = 0;
    uint64_t ikey_base = 0, cmp_base = 0;
    uint64_t iq = 0, iw = 0, iqf = 0, score = 0;
    uint64_t ikey_src = 0, sel = 0, cand_mask = 0;
    uint64_t bar = 0, status = 0;
    uint32_t ikey_stride = 0, cmp_stride = 0;
    uint32_t ratio = 0, pos = 0;
    uint32_t pool_dim = 0;
    uint32_t idx_heads = 0, idx_dim = 0, n_max = 0, n = 0;
    uint32_t rows_ak = 0, cols_ak = 0;
    uint32_t flags = 0, block_size = 0, topk_blocks = 0;
    uint32_t has_pool = 0, has_index = 0, has_gate = 0;
    float eps = 0.0f;
    uint32_t reserved = 0;
};
static_assert(sizeof(IdxTailArgs) == 272, "IdxTailArgs ABI size");
static_assert(offsetof(IdxTailArgs, ikey_base) == 104, "IdxTailArgs ikey_base offset");
static_assert(offsetof(IdxTailArgs, cmp_base) == 112, "IdxTailArgs cmp_base offset");
static_assert(offsetof(IdxTailArgs, ratio) == 200, "IdxTailArgs ratio offset");
static_assert(offsetof(IdxTailArgs, pos) == 204, "IdxTailArgs pos offset");
static_assert(offsetof(IdxTailArgs, n) == 224, "IdxTailArgs n offset");

inline constexpr uint32_t kTailBarBytes = 128u;
inline constexpr uint32_t kTailThreads = 256u;
inline constexpr uint32_t kTailGrid = 64u;
inline constexpr uint32_t kIdxKeyCap = 4096u;

}  // namespace vegajet::vjds41tail
