// SPDX-License-Identifier: AGPL-3.0-only
// Host + device ABI of the DS-style sparse MLA attention kernels (gfx906).
//
//   vj_mla_splitkv       deterministic 7-WG Split-KV MLA for the decode path (one query, heads x 7 WGs)
//   vj_mla_flash_prefill tiled causal Flash-MLA prefill (8 queries of one head per WG, shared window stream)
//
// Geometry: head_dim = 512, rope = last 64 dims, at most 128 window rows + 512 compressed rows = 640.
// Cache row formats are documented in vj_mla_attn_common.hpp. Every code object takes exactly 24 B of
// explicit kernargs so hidden_block_count_x sits at +24 (host kernarg_bytes = 24).
#pragma once
#include <cstddef>
#include <cstdint>

namespace vjmla_abi {

constexpr uint32_t kD = 512u;
constexpr uint32_t kRopeDim = 64u;
constexpr uint32_t kMaxWin = 128u;
constexpr uint32_t kMaxCmp = 512u;
constexpr uint32_t kMaxRows = 640u;
constexpr uint32_t kWinRowBytes = 528u;
constexpr uint32_t kCmpRowBytes = 288u;

// ---- Split-KV workspace layout (op.ptr2 analogue), deterministic per-head handoff -----------------
constexpr uint32_t kMaxHeads = 64u;
constexpr uint32_t kSplitWph = 7u;                        // 7 workgroups per head
constexpr uint32_t kSplitSlots = kMaxHeads * kSplitWph;   // 448
constexpr uint32_t kSlotFloats = 528u;                    // acc[512] | mx | den | pad[14]
constexpr uint32_t kSlotBytes = kSlotFloats * 4u;         // 2112 B (64 B aligned)
constexpr uint32_t kSplitDataBytes = kSplitSlots * kSlotBytes;
constexpr uint32_t kBarLineBytes = 128u;                  // counter at +0, sense at +64
constexpr uint32_t kBarLines = kMaxHeads;
constexpr uint32_t kSplitBarBytes = kBarLines * kBarLineBytes;
constexpr uint32_t kSplitWsBytes = kSplitDataBytes + kSplitBarBytes;  // 954,368 B
constexpr uint32_t kSplitThreads = 64u;                   // one wave per workgroup

struct alignas(8) SplitArgs {
    uint64_t desc;
    uint32_t wph;     // splits per head (1..7); grid.x must be heads * wph
    uint32_t flags;   // reserved, 0
    uint64_t status;
};
static_assert(sizeof(SplitArgs) == 24 && offsetof(SplitArgs, status) == 16, "split MLA 24 B kernarg ABI");

struct alignas(16) SplitDesc {
    uint64_t q;         // f32 [heads][512] post-RoPE query, head stride 512*4
    uint64_t win_kv;    // window cache base, rows of 528 B
    uint64_t cmp_kv;    // compressed cache base, rows of 288 B
    uint64_t win_idx;   // i32 [n_win] window row ids (-1 = skip)
    uint64_t cmp_idx;   // i32 [n_cmp] compressed row ids (-1 = skip)
    uint64_t sink;      // f32 [heads], 0 = no sink
    uint64_t rope;      // f32 [64] = {cos, sin} x 32 for the inverse RoPE at this position
    uint64_t out_q;     // u8 [heads][512] E4M3 codes, head stride 512
    uint64_t out_s;     // u8 [heads][16]  E8M0 scales, head stride 16
    uint64_t ws;        // workspace of kSplitWsBytes; 0 -> single-WG direct path (wph must be 1)
    uint32_t heads, d, rope_dim, n_win, n_cmp;
    uint32_t win_stride, cmp_stride;  // bytes per cache row (>= 528 / 288)
    float sm_scale;     // softmax_scale = 1/sqrt(512)
    uint32_t flags;
    uint32_t reserved[3];
};
static_assert(sizeof(SplitDesc) == 128 && offsetof(SplitDesc, sm_scale) == 108, "SplitDesc ABI");

// ---- Flash prefill ---------------------------------------------------------------------------------
constexpr uint32_t kPreQueries = 8u;      // one query per wave of the 512-thread WG
constexpr uint32_t kPreThreads = 512u;
constexpr uint32_t kPreWinChunk = 4u;     // window rows staged into LDS per chunk
constexpr uint32_t kPreMaxSpan = 136u;    // 128 window + 7 (queries tile) + 1
constexpr uint32_t kPreLdsBytes = kPreWinChunk * kD * 4u;  // 8,192 B

struct alignas(8) FlashArgs {
    uint64_t desc;
    uint32_t M;       // query tokens in this chunk
    uint32_t pos0;    // position of token 0 (informational; lists already carry the positions)
    uint64_t status;
};
static_assert(sizeof(FlashArgs) == 24 && offsetof(FlashArgs, status) == 16, "flash MLA 24 B kernarg ABI");

struct alignas(16) FlashDesc {
    uint64_t q;            // f32 [M][heads][512] post-RoPE query, token stride q_st
    uint64_t win_kv;       // window cache rows, 528 B
    uint64_t cmp_kv;       // compressed cache rows, 288 B
    uint64_t win_span_idx; // i32 [n_tiles][span] window slot ids, oldest -> newest
    uint64_t win_lo;       // u32 [M] first valid span index of each query
    uint64_t win_hi;       // u32 [M] one past the last valid span index of each query
    uint64_t cmp_idx;      // i32 [M][n_cmp] compressed row ids in selection order, -1 = skip
    uint64_t sink;         // f32 [heads], 0 = none
    uint64_t rope;         // f32 [M][64] = {cos, sin} x 32 per query (inverse RoPE of dims 448..511)
    uint64_t out_q;        // u8 [M][heads][512] E4M3 codes, token stride oq_st, head stride 512
    uint64_t out_s;        // u8 [M][heads][16]  E8M0 scales, token stride os_st, head stride 16
    uint32_t heads, n_tiles, span, n_cmp;
    uint32_t q_st, oq_st, os_st;   // per-token byte strides
    uint32_t d, rope_dim;
    float sm_scale;
    uint32_t flags;
    uint32_t reserved[3];
};
static_assert(sizeof(FlashDesc) == 144 && offsetof(FlashDesc, sm_scale) == 124, "FlashDesc ABI");

// ---- host shape checks (fail closed; the kernel repeats them) --------------------------------------
inline bool split_desc_ok(const SplitDesc& d, uint32_t wph) {
    if (d.heads == 0u || d.heads > kMaxHeads) return false;
    if (d.d != kD || d.rope_dim != kRopeDim) return false;
    if (d.n_win > kMaxWin || d.n_cmp > kMaxCmp) return false;
    if (d.n_win + d.n_cmp > kMaxRows) return false;
    if (d.win_stride < kWinRowBytes || d.cmp_stride < kCmpRowBytes) return false;
    if (wph == 0u || wph > kSplitWph) return false;
    if (wph > 1u && d.ws == 0u) return false;
    if (!d.q || !d.win_kv || !d.cmp_kv || !d.win_idx || !d.cmp_idx || !d.rope || !d.out_q || !d.out_s) return false;
    return true;
}
inline bool flash_desc_ok(const FlashDesc& d, uint32_t M) {
    if (M == 0u || M > 4096u) return false;
    if (d.heads == 0u || d.heads > kMaxHeads) return false;
    if (d.d != kD || d.rope_dim != kRopeDim) return false;
    if (d.span == 0u || d.span > kPreMaxSpan) return false;
    if (d.n_tiles != (M + kPreQueries - 1u) / kPreQueries) return false;
    if (d.n_cmp > kMaxCmp) return false;
    if (d.q_st < d.heads * kD * 4u || d.oq_st < d.heads * kD || d.os_st < d.heads * 16u) return false;
    if (!d.q || !d.win_kv || !d.cmp_kv || !d.win_span_idx || !d.win_lo || !d.win_hi || !d.cmp_idx || !d.rope ||
        !d.out_q || !d.out_s)
        return false;
    return true;
}

}  // namespace vjmla_abi
