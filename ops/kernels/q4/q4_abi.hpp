// SPDX-License-Identifier: AGPL-3.0-only
// Qwen4-35B-A3B engine ABI: model geometry, TP sharding, weight formats (Q8_G32, Q4_G32),
// and host/device kernel argument structs for gfx906 (AMD MI50).
#pragma once
#include <cstdlib>
#include <stdint.h>
#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"

namespace vegajet::q4 {

// Weight quantization formats (group size 32).
// Q8_G32: wq[N, K] int8 (1 B/elem), wd[N, K/32] fp16 (2 B/32 elems) -> 1.0625 B/elem.
// Q4_G32: symmetric int4 in [-8, +7], stored as offset-binary u4 = q + 8 in [0, 15].
//   Within each 8-weight block (4 bytes = 1 uint32_t p):
//     byte b (b=0..3) = ((q[b+4]+8) << 4) | (q[b]+8)
//   so (p & 0x0F0F0F0Fu) holds [q[0]+8..q[3]+8] and ((p>>4) & 0x0F0F0F0Fu) holds [q[4]+8..q[7]+8],
//   aligning directly with contiguous int8x4 activation dwords for v_dot4_i32_i8.
//   Subtracting 8 * sum_{j=0..31} x_q[j] once per group recovers exact signed int4 dot products.
//   wq[N, K/2] uint8 (0.5 B/elem), wd[N, K/32] fp16 (2 B/32 elems) -> 0.5625 B/elem.
enum WFormat : uint32_t {
    kWFmtQ8  = 0u,
    kWFmtQ4  = 1u,
    kWFmtQ4K = 2u, // lossless repacked GGML Q4_K (wq[N,K/2] + wd[N,K/32] half2(d,-m))
    kWFmtQ5K = 3u, // lossless repacked GGML Q5_K (wq[N,K/2] + wh[N,K/8] + wd[N,K/32] half2(d,-m))
    kWFmtQ6K = 4u, // lossless repacked GGML Q6_K (wq[N,K/2] + wh[N,K/4] + wd[N,K/32] half2(d0,d1))
    kWFmtBF16 = 5u,
};

// Default Qwen4-35B-A3B hyperparameters (verified from config.json & bf16_tensors.json).
constexpr uint32_t kD = 2048u;
constexpr uint32_t kHc = 4u;
constexpr uint32_t kHcDim = kD * kHc;          // 8192
constexpr uint32_t kHcLr = 256u;
constexpr uint32_t kLayers = 40u;
constexpr uint32_t kFullInterval = 4u;         // layers 3, 7, ..., 39 are full attention
constexpr uint32_t kPleLayer = 1u;             // 0-indexed layer 1 (layers.1.ple.*), before layer 1's first HC mixer

// Linear attention (Gated DeltaNet)
constexpr uint32_t kLinKHeads = 16u;
constexpr uint32_t kLinVHeads = 32u;           // 2 V heads per QK head (hk = hv >> 1)
constexpr uint32_t kLinHeadDim = 128u;
constexpr uint32_t kLinKeyDim = kLinKHeads * kLinHeadDim;    // 2048
constexpr uint32_t kLinValDim = kLinVHeads * kLinHeadDim;    // 4096
constexpr uint32_t kLinConvDim = 2u * kLinKeyDim + kLinValDim; // 8192
constexpr uint32_t kLinConvK = 4u;

// Full attention + QSA block-sparse indexer
constexpr uint32_t kFullQHeads = 16u;
constexpr uint32_t kFullKVHeads = 2u;          // 8 Q heads per KV head (hkv = hq >> 3)
constexpr uint32_t kFullHeadDim = 256u;
constexpr uint32_t kRopeDim = 64u;             // partial_rotary_factor = 0.25 -> 64 dims (32 NeoX pairs)
constexpr float kRopeTheta = 10000000.0f;
constexpr uint32_t kIdxQHeads = 4u;
// Compressed attention cache (VJ_Q4_CACHE_PACKED): each vector is followed by its fp16 scale(s).
constexpr uint32_t kPackKey = 260u;    // 256 x int8, scale, 2 free bytes; per position and K/V head
constexpr uint32_t kPackValue = 144u;  // 256 x int4 (even channel in the low half), 8 scales, one per 32 channels
constexpr uint32_t kPackIdx = 132u;    // 128 x int8, scale, 2 free bytes; per block of 4 positions
constexpr uint32_t kMaxPrefill = 128u;
// Preserve up to three keys from an open pool block across an unaligned chunk.
constexpr uint32_t kRawRing = 256u;
constexpr uint32_t kIdxDim = 128u;
constexpr uint32_t kIdxPool = 4u;              // indexer_compress_ratio
static_assert(!(kRawRing & (kRawRing - 1u)) && kRawRing >= kMaxPrefill + kIdxPool - 1u);
constexpr uint32_t kIdxBudget = 2048u;         // 512 blocks * 4 tokens
constexpr uint32_t kIdxMaxBlocks = kIdxBudget / kIdxPool; // 512

// PLE n-gram embedding (layer 1)
constexpr uint32_t kPleNgram = 3u;
constexpr uint32_t kPleHeadsPerNgram = 8u;
constexpr uint32_t kPleHeads = (kPleNgram - 1u) * kPleHeadsPerNgram; // 16
constexpr uint32_t kPleHeadDim = 128u;
constexpr uint32_t kPleDim = kPleHeads * kPleHeadDim; // 2048
constexpr uint32_t kPleConvK = 4u;
constexpr uint32_t kPleConvDil = 3u;
constexpr uint32_t kQ4MaxCheck = 8; // trunk input plus up to seven proposals
constexpr uint32_t kPleConvHist = (kPleConvK - 1u) * kPleConvDil; // 9

// MoE + Shared Expert
constexpr uint32_t kNumExperts = 256u;
constexpr uint32_t kTopK = 8u;
constexpr uint32_t kFfExp = 512u;
constexpr uint32_t kFfShared = 512u;

// Vocab & norms
constexpr uint32_t kVocab = 248320u;
constexpr float kRmsEps = 1e-6f;
constexpr uint32_t kEosToken = 248044u;

// Runtime limits (prefill chunk strictly <= 32 per COMMON.md UPDATE 1 safety rule).
constexpr uint32_t kMaxBatch = 32u;
constexpr uint32_t kMaxMtpDepth = 4u;
constexpr uint32_t kMaxRanks = 3u;

// Per-rank TP shard descriptor (works uniformly for ranks=1 and ranks=3).
struct ShardSpec {
    uint32_t rank = 0u;
    uint32_t ranks = 1u;
    // Linear attention: shard QK heads (6/5/5) => V heads = 2*qk (12/10/10)
    uint32_t lin_qk0 = 0u, lin_qk = kLinKHeads;
    uint32_t lin_v0 = 0u, lin_v = kLinVHeads;
    // Full attention: shard Q heads (6/5/5); 2 KV heads + 4-head indexer replicated
    uint32_t full_q0 = 0u, full_q = kFullQHeads;
    uint32_t kv0 = 0u, kv = kFullKVHeads;  // K/V heads whose cache this card keeps
    // MoE + Shared expert: shard FF dim in multiples of 32 (192/160/160)
    uint32_t ff0 = 0u, ff = kFfExp;
    // LM head: shard vocab in multiples of 32 (82784/82784/82752)
    uint32_t voc0 = 0u, voc = kVocab;
};

inline ShardSpec make_shard(uint32_t rank, uint32_t ranks, uint32_t vocab = kVocab) {
    ShardSpec s{};
    s.rank = rank;
    s.ranks = ranks;
    if (ranks == 1u) {
        s.voc = vocab;
        return s;
    }
    // ranks == 3: rank 0 gets the slightly larger slice (placed on PCIe x16 card)
    constexpr uint32_t qk_n[3] = {6u, 5u, 5u};
    constexpr uint32_t qk_o[3] = {0u, 6u, 11u};
    constexpr uint32_t q_n[3]  = {6u, 5u, 5u};
    constexpr uint32_t q_o[3]  = {0u, 6u, 11u};
    constexpr uint32_t ff_n[3] = {192u, 160u, 160u};
    constexpr uint32_t ff_o[3] = {0u, 192u, 352u};
    s.lin_qk0 = qk_o[rank]; s.lin_qk = qk_n[rank];
    s.lin_v0  = qk_o[rank] * 2u; s.lin_v = qk_n[rank] * 2u;
    s.full_q0 = q_o[rank];  s.full_q = q_n[rank];
    s.ff0     = ff_o[rank]; s.ff     = ff_n[rank];
    // VJ_Q4_KV_SPLIT: cards 0 and 2 take 8 query heads with one K/V head each, so the attention cache of a card halves. Card 1 has no
    // full attention and takes the big share of everything else.
    if (std::getenv("VJ_Q4_KV_SPLIT")) {
        constexpr uint32_t n[3] = {5u, 6u, 5u}, o[3] = {0u, 5u, 11u};
        s.lin_qk0 = o[rank]; s.lin_qk = n[rank];
        s.lin_v0 = o[rank] * 2u; s.lin_v = n[rank] * 2u;
        s.ff0 = o[rank] * 32u; s.ff = n[rank] * 32u;
        s.full_q0 = rank == 0u ? 0u : 8u; s.full_q = rank == 1u ? 0u : 8u;
        s.kv0 = rank == 2u ? 1u : 0u; s.kv = rank == 1u ? 0u : 1u;
    }
    const uint32_t v_chunk = ((vocab / 3u) + 31u) & ~31u;
    s.voc0 = rank * v_chunk;
    s.voc  = (rank == 2u) ? (vocab - s.voc0) : v_chunk;
    return s;
}

// Quantized activation buffer layout for M rows of width K (multiple of 32):
//   xq: int8_t[M * K]
//   xd: float[M * (K/32)]     (scale per 32-elem group)
//   xs: int32_t[M * (K/32)]   (sum of 32 int8 elements per group, for Q4_G32 +8 bias removal)
struct QActView {
    uint64_t xq;
    uint64_t xd;
    uint64_t xs;
};

// Epilogue flags for GEMV/GEMM kernels
enum GemvFlags : uint32_t {
    kGemvNone        = 0u,
    kGemvScaleQuarter = 1u << 0, // multiply output by 0.25 (HC down/inject)
    kGemvSilu        = 1u << 1, // SiLU activation
    kGemvAdd         = 1u << 2, // y += out instead of y = out
};

// Generic quantized GEMV/GEMM kernel args (supports Q8_G32 and Q4_G32, M=1..32).
struct GemvKA {
    uint64_t wq;       // [rows, K] int8 (Q8) or [rows, K/2] uint8 (Q4)
    uint64_t wd;       // [rows, K/32] uint16_t (fp16 scales)
    uint64_t xq;       // [M, x_stride] int8_t
    uint64_t xd;       // [M, x_stride/32] float
    uint64_t xs;       // [M, x_stride/32] int32_t (group sums, read only when fmt == kWFmtQ4)
    uint64_t y;        // [M, y_stride] float
    uint32_t rows;
    uint32_t cols;     // K, multiple of 32
    uint32_t M;        // active rows 1..32
    uint32_t x_stride; // in elements (>= cols, multiple of 32)
    uint32_t y_stride; // in floats (>= rows)
    uint32_t fmt;      // WFormat
    uint32_t flags;    // GemvFlags
    uint32_t rg;       // output rows per wave-slot per WG
};

// Multi-segment merged GEMV launch (up to 4 sibling projections sharing inputs).
constexpr uint32_t kMaxSegs = 4u;
struct GemvSeg {
    uint64_t wq;
    uint64_t wd;
    uint64_t y;
    uint32_t rows;
    uint32_t y_stride;
    uint32_t fmt;
    uint32_t flags;
    uint32_t wg_end;   // prefix sum of workgroups
    uint32_t rg;
};
struct GemvSetKA {
    GemvSeg seg[kMaxSegs];
    uint64_t xq;
    uint64_t xd;
    uint64_t xs;
    uint32_t cols;
    uint32_t M;
    uint32_t x_stride;
    uint32_t n_segs;
};

// Grouped RMSNorm + Q8 activation quantize (also computes int32 group sums xs for Q4_G32).
// Used for HC pre-mix (4 streams of 2048 -> xn[8192] + Q8), plain vector quantize, and MTP norms.
struct NormQ8KA {
    uint64_t x;        // [M, x_stride] float (input)
    uint64_t w;        // [total_dim] float (norm gamma; 0 = skip norm, quantize only)
    uint64_t y_f32;    // [M, total_dim] float (optional fp32 output; 0 = skip)
    uint64_t xq;       // [M, total_dim] int8_t
    uint64_t xd;       // [M, total_dim/32] float
    uint64_t xs;       // [M, total_dim/32] int32_t
    uint32_t M;
    uint32_t x_stride; // stride in floats
    uint32_t group_dim;// elements per RMSNorm group (e.g. 2048 for HC, 8192 for MTP hnorm)
    uint32_t n_groups; // groups per row (e.g. 4 for HC, 1 for plain)
    float eps;
    uint32_t pad0;
};

// Fused HC post-down epilogue + HC up GEMV + sigmoid gate * xn + stream mean + Q8 quantize!
// Step A (hc_down_epilogue): takes raw down_inject[M, 260]:
//   lo[0..255] = silu(raw[0..255] * 0.25) -> quantize to lo_xq/xd/xs
//   inject[0..3] = 2 * sigmoid(raw[256..259] * 0.25)
struct HcDownEpiKA {
    uint64_t raw;      // [M, 260] float (output of merged down_inject GEMV)
    uint64_t lo_xq;    // [M, 256] int8_t
    uint64_t lo_xd;    // [M, 8] float
    uint64_t lo_xs;    // [M, 8] int32_t
    uint64_t inject;   // [M, 4] float (0 for final head mixer)
    uint32_t M;
    uint32_t raw_stride;
};

// Fused HC down epilogue + HC up + gate + stream mean + Q8 quantize!
// Reads raw down_inject[M, raw_stride] directly (eliminates vj_q4_hc_down_epi launch!),
// quantizes silu(raw[0..255]*0.25) in LDS, writes inject[M, 4] = 2*sigmoid(raw[256..259]*0.25) from WG 0,
// and streams w_up[8192, 256] ONCE across up to TM=4 rows in batched mode!
struct HcUpMixKA {
    uint64_t wq;       // w_up [8192, 256]
    uint64_t wd;       // [8192, 8] fp16
    uint64_t raw;      // [M, raw_stride] float (raw output of down_inject GEMV!)
    uint64_t inject;   // [M, 4] float (0 for final head mixer)
    uint64_t xn;       // [M, 8192] float
    uint64_t out_f32;  // [M, 2048] float (optional, 0 to skip)
    uint64_t out_xq;   // [M, 2048] int8_t
    uint64_t out_xd;   // [M, 64] float
    uint64_t out_xs;   // [M, 64] int32_t
    uint32_t M;
    uint32_t raw_stride;
    uint32_t fmt;      // WFormat of w_up
    uint32_t pad0;
};

// HC combine: res_hc[m, s, j] += block_out[m, j] * inject[m, s]
// Optional fused next-site grouped RMSNorm + Q8 quantize!
struct HcCombineKA {
    uint64_t res_hc;   // [M, 8192] float (in/out)
    uint64_t block_out;// [M, 2048] float
    uint64_t inject;   // [M, 4] float
    uint64_t next_norm;// [8192] float (optional; if non-zero, also writes next_xn + Q8)
    uint64_t next_xn;  // [M, 8192] float
    uint64_t next_xq;  // [M, 8192] int8_t
    uint64_t next_xd;  // [M, 256] float
    uint64_t next_xs;  // [M, 256] int32_t
    uint32_t M;
    float eps;
};

// Linear attention (Gated DeltaNet) fused Conv1d + L2Norm + GDN Recurrence + Gated RMSNorm + Q8 quantize.
// Supports arbitrary multi-chat / prefill batch where each row m belongs to sequence seq_ids[m].
// For rows sharing a seq_id (e.g. prefill chunk or MTP verify), runs sequentially in token order per seq!
// Word of pend_n after `keep` rows of a verify step were accepted; `old` is the word that step ran with.
inline constexpr uint32_t pend_after(uint32_t old, uint32_t keep) { return keep > 1u ? (keep - 1u) | ((old & 256u) ^ 256u) : 0u; }

struct LinAttnStepKA {
    uint64_t qkv;        // [M, conv_dim_local] float (raw Q|K|V proj output)
    uint64_t z;          // [M, val_dim_local] float (sigmoid output gate)
    uint64_t alpha;      // [M, v_heads_local] float
    uint64_t beta_in;    // [M, v_heads_local] float
    uint64_t conv_w;     // [conv_dim_local, 4] float
    uint64_t dt_bias;    // [v_heads_local] float
    uint64_t ssm_a;      // [v_heads_local] float (-exp(A_log))
    uint64_t ssm_norm;   // [128] float
    uint64_t conv_state; // [max_seqs, 3, conv_dim_local] float (in/out)
    uint64_t ssm_state;  // [max_seqs, v_heads_local, 128, 128] float (in/out)
    uint64_t out_xq;     // [M, val_dim_local] int8_t
    uint64_t out_xd;     // [M, val_dim_local/32] float
    uint64_t out_xs;     // [M, val_dim_local/32] int32_t
    uint64_t seq_ids;    // [M] uint32_t (which chat slot each row belongs to)
    uint64_t seq_starts; // [n_seqs + 1] uint32_t
    uint64_t positions;  // [M] uint32_t (for 4-slot race-free conv ring!)
    // Exact zero-copy MTP replay/rollback buffers (optional: 0 when not using MTP verify)
    uint64_t conv_snap;  // [max_seqs, 3 + kQ4MaxCheck, conv_dim_local] float
    // Two banks of kQ4MaxCheck rows per chat: a verify step still replays the last round's rows while it stores its own.
    uint64_t pend_k;     // [max_seqs, 2, kQ4MaxCheck, qk_heads*128] float
    uint64_t pend_v;     // [max_seqs, 2, kQ4MaxCheck, v_heads*128] float
    uint64_t pend_gb;    // [max_seqs, 2, kQ4MaxCheck, 2*v_heads] float ([decay, beta] per head)
    uint64_t pend_n;     // [max_seqs] uint32_t: bits 0..7 accepted drafts awaiting replay (0..7), bit 8 the bank that holds them
    uint32_t M;
    uint32_t qk_heads;   // local QK heads (16 for ranks=1, 6/5/5 for ranks=3)
    uint32_t v_heads;    // local V heads (32 for ranks=1, 12/10/10 for ranks=3)
    uint32_t conv_dim;   // 2*qk_heads*128 + v_heads*128
    uint32_t qkv_stride;
    uint32_t z_stride;
    float eps;
    uint32_t n_seqs;     // number of distinct sequences in batch
    uint32_t verify_mode;// 0 = normal commit all, 1 = commit t=0 only & save t=1..K to pend_*
    uint32_t pad0;
};

// Full attention Q/K prep + KV cache store + Indexer K pool & cache store.
struct FullPrepKA {
    uint64_t q_gate;     // [M, q_heads_local * 512] float (in/out: Q normed+rotated in place)
    uint64_t k_in;       // [M, 512] float (2 KV heads x 256)
    uint64_t v_in;       // [M, 512] float (2 KV heads x 256)
    uint64_t idx_qk;     // [M, 640] float (4*128 Q | 128 K_raw)
    uint64_t q_norm;     // [256] float
    uint64_t k_norm;     // [256] float
    uint64_t idx_q_norm; // [128] float
    uint64_t idx_k_norm; // [128] float
    uint64_t k_cache;    // [max_seqs, max_seq, 2, 256] uint16_t (fp16)
    uint64_t v_cache;    // [max_seqs, max_seq, 2, 256] uint16_t (fp16)
    uint64_t idx_k_raw;  // [max_seqs, max_seq, 128] uint16_t (fp16)
    uint64_t idx_k_pool; // [max_seqs, max_seq/4, 128] uint16_t (fp16)
    uint64_t seq_ids;    // [M] uint32_t
    uint64_t positions;  // [M] uint32_t
    uint32_t M;
    uint32_t q_heads;    // local Q heads (16 or 6/5/5)
    uint32_t max_seq;
    float eps;
    uint32_t kv_n;       // compressed cache only: K/V heads in k_in, v_in and the cache
    uint32_t pad0;
};

// Full GQA + QSA sparse attention kernel + sigmoid(gate) + Q8 quantize.
struct FullAttnKA {
    uint64_t q_gate;     // [M, q_heads_local * 512] float (Q normed+rotated, gate raw)
    uint64_t idx_qk;     // [M, 640] float (idx_q normed+rotated in first 512 floats)
    uint64_t k_cache;    // [max_seqs, max_seq, 2, 256] uint16_t (fp16)
    uint64_t v_cache;    // [max_seqs, max_seq, 2, 256] uint16_t (fp16)
    uint64_t idx_k_pool; // [max_seqs, max_seq/4, 128] uint16_t (fp16)
    uint64_t top_blocks; // [M, idx_max_blocks] uint32_t (scratch selected block indices when sparse)
    uint64_t out_xq;     // [M, q_heads_local * 256] int8_t
    uint64_t out_xd;     // [M, q_heads_local * 8] float
    uint64_t out_xs;     // [M, q_heads_local * 8] int32_t
    uint64_t seq_ids;    // [M] uint32_t
    uint64_t positions;  // [M] uint32_t
    uint32_t M;
    uint32_t q_heads;    // local Q heads
    uint32_t q_head0;    // global offset of first local Q head (for kv_head = (q_head0+h)>>3)
    uint32_t max_seq;
    uint32_t idx_budget; // 2048 (configurable for unit tests!)
    uint32_t pad0;
    uint32_t kv0, kv_n;  // compressed cache only: first K/V head in the cache and their number
};

// Short verify/draft batches can distribute the dense score pass across
// the context. Allow three trailing keys beyond the last complete block.
constexpr uint32_t kDenseScoreStride = kIdxBudget + kIdxPool;
constexpr uint32_t kDenseScoreGroups = 32;
struct DenseAttnKA {
    FullAttnKA attn;
    uint64_t scores; // [M<=4, q_heads, kDenseScoreStride] f32
};

// Attention in two launches for any number of rows: scores of all visible keys, then values in kAttnParts partial sums.
// Which part a key belongs to depends only on its place in the list, so every batch size gives the same bits.
constexpr uint32_t kAttnParts = 32;
// Long QSA is a separate build, never selected by the installed launcher.
#ifdef VJ_Q4_LONG_QSA
constexpr uint32_t kQsaMaxBlocks = 131072; // indexed 4-token blocks; 524288 tokens
#define VJ_Q4_QSA_SYMBOL(name) name##_qsa512k_v1
#else
constexpr uint32_t kQsaMaxBlocks = 65536u; // ordinary 262144-token ABI
#define VJ_Q4_QSA_SYMBOL(name) name
#endif
#define VJ_Q4_STRING_IMPL(name) #name
#define VJ_Q4_STRING(name) VJ_Q4_STRING_IMPL(name)
#define VJ_Q4_QSA_NAME(name) VJ_Q4_STRING(VJ_Q4_QSA_SYMBOL(name))
constexpr uint32_t kQsaLdsBlocks = 8192;   // the old one-launch selection keeps its scores in LDS
struct AttnSplitKA {
    FullAttnKA attn;
    uint64_t scores;  // [M, q_heads, kDenseScoreStride] f32
    uint64_t partial; // [M, q_heads, kAttnParts, 256] f32
    uint64_t done;    // [M, q_heads] u32, zero before the first launch, reset by the last group
};

// Router (exact BF16/FP32) logits + shared expert scalar gate, followed by softmax(256) + top-8 + renormalize.
struct RouterLogitsKA {
    uint64_t w_router;   // [n_experts, 2048] uint16_t bf16 or float f32
    uint64_t w_sh_gate;  // [2048] float
    uint64_t x;          // [M, 2048] float
    uint64_t logits;     // [M, n_experts] float
    uint64_t sh_gate;    // [M] float
    uint32_t M;
    uint32_t n_experts;
    uint32_t is_f32;     // 0 = BF16 router weights, 1 = F32 router weights (UD-Q4_K_XL)
    uint32_t pad0;
};

struct RouterTopkKA {
    uint64_t logits;     // [M, n_experts] float
    uint64_t top_idx;    // [M, top_k] uint32_t
    uint64_t top_w;      // [M, top_k] float
    uint32_t M;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t pad0;
};

struct RouterFusedKA {
    uint64_t w_router;   // [n_experts, 2048] f32 or bf16
    uint64_t w_sh_gate;  // [2048] float
    uint64_t x;          // [M, 2048] float
    uint64_t logits;     // [M, n_experts] float (L2-hot scratch)
    uint64_t sh_gate;    // [M] float
    uint64_t top_idx;    // [M, top_k] uint32_t
    uint64_t top_w;      // [M, top_k] float
    uint64_t done_cnt;   // [1] uint32_t (zeroed initially, self-resets to 0!)
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t is_f32;
    uint32_t M;          // active rows (1 for m1, 1..4 for m4)
};

struct RouterPlanKA {
    RouterFusedKA router;
    uint64_t tasks, n_tasks;
};

// MoE Gate+Up GEMV + SiLU(gate)*up + Q8 quantize (also handles shared expert as slot 8!).
struct MoeUpKA {
    uint64_t exp_wq;     // [256, 2*ff, 2048] (Q8 or Q4)
    uint64_t exp_wd;     // [256, 2*ff, 64] fp16
    uint64_t sh_wq;      // [2*ff, 2048] (Q8 or Q4)
    uint64_t sh_wd;      // [2*ff, 64] fp16
    uint64_t xq;         // [M, 2048] int8_t
    uint64_t xd;         // [M, 64] float
    uint64_t xs;         // [M, 64] int32_t
    uint64_t top_idx;    // [M, 8] uint32_t
    uint64_t h_xq;       // [M, 9, ff] int8_t  (slots 0..7 = top-8 experts, slot 8 = shared)
    uint64_t h_xd;       // [M, 9, ff/32] float
    uint64_t h_xs;       // [M, 9, ff/32] int32_t
    uint32_t M;
    uint32_t ff;         // local FF dim (512 or 192/160/160)
    uint32_t exp_fmt;    // WFormat for experts
    uint32_t sh_fmt;     // WFormat for shared expert
};

// MoE Down + Shared Down + Weighted Sum across slots 0..8 -> block_out[M, 2048]!
struct MoeDownKA {
    uint64_t exp_wq;     // [256, 2048, ff] (Q8 or Q4)
    uint64_t exp_wd;     // [256, 2048, ff/32] fp16
    uint64_t sh_wq;      // [2048, ff] (Q8 or Q4)
    uint64_t sh_wd;      // [2048, ff/32] fp16
    uint64_t h_xq;       // [M, 9, ff] int8_t
    uint64_t h_xd;       // [M, 9, ff/32] float
    uint64_t h_xs;       // [M, 9, ff/32] int32_t
    uint64_t top_idx;    // [M, 8] uint32_t
    uint64_t top_w;      // [M, 8] float
    uint64_t sh_gate;    // [M] float
    uint64_t out;        // [M, 2048] float
    uint32_t M;
    uint32_t ff;
    uint32_t exp_fmt;
    uint32_t sh_fmt;
};

// PLE block (layer 1): takes pre-projected key[M, 8192], val[M, 2048] + res_hc[M, 8192],
// computes grouped norms, signed-sqrt sigmoid gate, dilated depthwise conv1d (k=4, dil=3), SiLU, and updates res_hc!
struct PleMixKA {
    uint64_t res_hc;     // [M, 8192] float (in/out)
    uint64_t key;        // [M, 8192] float
    uint64_t val;        // [M, 2048] float
    uint64_t norm_key;   // [8192] float
    uint64_t norm_query; // [8192] float
    uint64_t norm_conv;  // [8192] float
    uint64_t conv_w;     // [8192, 4] float
    uint64_t conv_hist;  // [max_seqs, 9, 8192] float (in/out)
    uint64_t conv_snap;  // optional [max_seqs, kPleConvHist + kQ4MaxCheck, 8192] float for MTP verify rollback
    uint64_t seq_ids;    // [M] uint32_t
    uint64_t seq_starts; // [n_seqs + 1] uint32_t
    uint32_t M;
    uint32_t n_seqs;
    float eps;
    uint32_t verify_mode;
};

struct PleSplitKA {
    PleMixKA mix;
    uint64_t gates; // [M, kHc, 2] float: gate, inverse RMS
};

struct ConvRollbackKA {
    uint64_t dst;        // conv_state [max_seqs, keep_len (or 4 if ring), dim]
    uint64_t snap;       // conv_snap  [max_seqs, keep_len + kQ4MaxCheck, dim]
    uint32_t sid;
    uint32_t keep;       // 1..4 (offset into snap)
    uint32_t keep_len;   // 3 (linear ring) or 9 (PLE shift)
    uint32_t dim;        // conv_dim_local or 8192
    uint32_t ring_pos_next; // 0xFFFFFFFFu for linear shift (PLE), else pos0 + keep for 4-slot ring!
    uint32_t pad0;
};

// Optional raw producer epilogue: two remote banks for this rank and tag.
struct ProducerCells {
    uint64_t* peer0;
    uint64_t* peer1;
    uint32_t tag;
    uint32_t pad;
};
struct SendOutKA { GemvKA gemv; ProducerCells cells; };

// Collects the hidden rows for a draft step over several chats from the output of the last step.
struct RowGatherKA {
    uint64_t res;        // [32, dim] f32 output of the last step
    uint64_t dst;        // [M, dim] f32
    uint64_t rows;       // [M] uint32_t: rows of res
    uint32_t dim, pad0;
};

// Opt-in exchange trace follows the 64-byte sticky status line. One
// record per wave: tag, entry, poll start, tags ready, end (25 MHz ticks).
constexpr uint32_t kArTraceTags = 128, kArTraceRows = 6, kArTraceWords = 5;
constexpr uint32_t kArTraceStride = kArTraceRows * 16 * kArTraceWords;

// Self-validating BAR0 cells + HC combine + next-site grouped RMSNorm/Q8.
// Grid: (4, M, 1), block: 256 threads.
struct ArHcCombineKA {
    vegajet::m5n::AllreduceKA ar;
    HcCombineKA hc;
};

// LM Head fused GEMV + 64-WG top-2 argmax (returns local top-1 id, top-1 val, top-2 val per row M).
struct LmHeadKA {
    uint64_t wq;         // [voc_local, 2048] (Q8 or Q4)
    uint64_t wd;         // [voc_local, 64] fp16
    uint64_t xq;         // [M, 2048] int8_t
    uint64_t xd;         // [M, 64] float
    uint64_t xs;         // [M, 64] int32_t
    uint64_t part_val1;  // [M, 64] float
    uint64_t part_idx1;  // [M, 64] uint32_t
    uint64_t part_val2;  // [M, 64] float
    uint64_t out_logits; // optional [M, voc_local] float (0 in greedy mode)
    uint32_t M;
    uint32_t voc_local;
    uint32_t voc_offset;
    uint32_t fmt;
};

struct ArgmaxFinalKA {
    uint64_t part_val1;  // [M, 64] float
    uint64_t part_idx1;  // [M, 64] uint32_t
    uint64_t part_val2;  // [M, 64] float
    uint64_t out_id;     // [M] uint32_t
    uint64_t out_val1;   // [M] float
    uint64_t out_margin; // [M] float (val1 - val2, for MTP DraftGate)
    uint32_t M;
    uint32_t n_parts;    // 64
    uint32_t return_second; // write exact second score instead of margin for compact drafts
};

// MTP input prep: e_norm = rmsnorm(tok_embd, enorm), h_norm = rmsnorm(h_prev, hnorm) [1 group of 8192],
// quantizes e_norm[M, 2048] and h_norm[M, 4, 2048] for fc_embedding & fc_hidden.
struct MtpAddStreamsKA {
    uint64_t e_proj;     // [M, 2048] float (fc_embedding @ e_norm)
    uint64_t h_proj;     // [M * 4, 2048] float (fc_hidden @ h_norm[s])
    uint64_t res_hc;     // [M, 8192] float (out: stream s = e_proj + h_proj[s])
    uint32_t M;
    uint32_t pad0;
};

// K-quant & BF16 kernel argument structs for lossless UD-Q4_K_XL execution.
struct GemvKKA {
    uint64_t wq;       // [rows, K/2] uint8 (Q4K/Q5K/Q6K) or [rows, K] uint16 (BF16)
    uint64_t wh;       // [rows, K/8] uint32 (Q5K) or [rows, K/4] uint2 (Q6K) or 0
    uint64_t wd;       // [rows, K/32] uint32 half2(d,-m) or half2(d0,d1)
    uint64_t xq;       // [M, x_stride] int8_t (or float x for BF16)
    uint64_t xd;       // [M, x_stride/32] float
    uint64_t xs;       // [M, x_stride/32] int32_t packed (lo16, hi16)
    uint64_t y;        // [M, y_stride] float
    uint32_t rows;
    uint32_t cols;
    uint32_t M;
    uint32_t x_stride;
    uint32_t y_stride;
    uint32_t flags;
    uint32_t rg;
    uint32_t pad0;
};

struct HcUpMixKKA {
    uint64_t wq;       // [8192, 128] uint8 (Q5K)
    uint64_t wh;       // [8192, 32] uint8 (8 uint32/row)
    uint64_t wd;       // [8192, 8] uint32 half2(d,-m)
    uint64_t raw;      // [M, raw_stride] float
    uint64_t inject;   // [M, 4] float (0 for final head mixer)
    uint64_t xn;
    uint64_t out_f32;
    uint64_t out_xq;
    uint64_t out_xd;
    uint64_t out_xs;
    uint32_t M;
    uint32_t raw_stride;
};

struct MoeUpKKA {
    uint64_t exp_wq;
    uint64_t exp_wh;   // 0 for Q4K
    uint64_t exp_wd;   // uint32 half2(d,-m)
    uint64_t sh_wq;
    uint64_t sh_wh;    // 0 for Q8
    uint64_t sh_wd;
    uint64_t xq;
    uint64_t xd;
    uint64_t xs;
    uint64_t top_idx;
    uint64_t h_xq;
    uint64_t h_xd;
    uint64_t h_xs;
    uint32_t M;
    uint32_t ff;
    uint32_t exp_fmt;  // kWFmtQ4K or kWFmtQ5K
    uint32_t sh_fmt;   // kWFmtQ8 or kWFmtQ5K
};

struct MoeDownKKA {
    uint64_t exp_wq;
    uint64_t exp_wh;
    uint64_t exp_wd;
    uint64_t sh_wq;
    uint64_t sh_wh;
    uint64_t sh_wd;
    uint64_t h_xq;
    uint64_t h_xd;
    uint64_t h_xs;
    uint64_t top_idx;
    uint64_t top_w;
    uint64_t sh_gate;
    uint64_t out;
    uint32_t M;
    uint32_t ff;
    uint32_t exp_fmt;  // kWFmtQ5K or kWFmtQ6K
    uint32_t sh_fmt;   // kWFmtQ8 or kWFmtQ5K
};
struct SendDownKA { MoeDownKKA down; ProducerCells cells; };

struct LmHeadQ6KKA {
    uint64_t wq;       // [voc_local, 1024] uint8
    uint64_t wh;       // [voc_local, 512] uint8 (64 uint2 per row)
    uint64_t wd;       // [voc_local, 64] uint32 half2(d0, d1)
    uint64_t xq;       // [M, 2048] int8_t
    uint64_t xd;       // [M, 64] float
    uint64_t xs;       // [M, 64] int32_t packed (lo16, hi16)
    uint64_t part_val1;
    uint64_t part_idx1;
    uint64_t part_val2;
    uint64_t out_logits;
    uint32_t M;
    uint32_t voc_local;
    uint32_t voc_offset;
    uint32_t pad0;
};

// Grouped-by-expert MoE task descriptor (16 bytes, for M >= 2 multi-chat & prefill!).
struct MoeTask {
    uint32_t expert_id; // 0..255 or 0xFFFFu for shared expert
    uint8_t count;      // 1..4 tokens sharing this expert weight load
    uint8_t m[4];       // batch row indices
    uint8_t slot[4];    // slot indices 0..7 (routed) or 8 (shared)
    uint8_t pad[3];
};

struct MoePlanKA {
    uint64_t top_idx;   // [M, top_k] uint32_t
    uint64_t tasks;     // [max_tasks] MoeTask (out)
    uint64_t n_tasks;   // [1] uint32_t (out)
    uint32_t M;
    uint32_t n_experts;
    uint32_t top_k;
    uint32_t pad0;
};

struct MoeGrpUpKA {
    uint64_t exp_wq, exp_wh, exp_wd;
    uint64_t sh_wq, sh_wh, sh_wd;
    uint64_t xq, xd, xs;
    uint64_t tasks;     // [max_tasks] MoeTask
    uint64_t n_tasks;   // [1] uint32_t
    uint64_t h_xq, h_xd, h_xs;
    uint32_t ff;
    uint32_t single_pass; // f32 output: 4 rather than 8 FF columns/group
};

struct MoeGrpDownKA {
    uint64_t exp_wq, exp_wh, exp_wd;
    uint64_t sh_wq, sh_wh, sh_wd;
    uint64_t h_xq, h_xd, h_xs;
    uint64_t top_w;     // [M, 8] float
    uint64_t sh_gate;   // [M] float
    uint64_t tasks;     // [max_tasks] MoeTask
    uint64_t n_tasks;   // [1] uint32_t
    uint64_t slot_out;  // [M, 9, 2048] float (zero atomics!)
    uint32_t ff;
    uint32_t pad0;
};

struct MoeReduceKA {
    uint64_t slot_out;   // [M, 9, 2048] float, each slot without its weight
    uint64_t out;        // [M, 2048] float
    uint64_t top_w;      // [M, 8] float
    uint64_t sh_gate;    // [M] float, weight of slot 8
    uint32_t M;
    uint32_t pad0;
};

// Merged launch of one site (vj_q4_tp3_fused.hip).
// Raw, normalized input and inject storage already belong to the preceding stages.
struct SiteUpKA {
    uint64_t wq, wd;
    uint64_t mixed, xq, xd, xs;
};

struct OutArHcDownKA {
    // Stage 1: Q8 out GEMV [2048, K_in]
    uint64_t out_wq;
    uint64_t out_wd;
    uint64_t in_xq;
    uint64_t in_xd;
    uint32_t K_in;
    uint32_t pad0;
    // Stage 2: BAR0 AR + HC combine + next-site norm/Q8
    vegajet::m5n::AllreduceKA ar;
    HcCombineKA hc;
    // Stage 3: Next-site hc_down_inject [hc_down_rows, 8192] Q8 (skip if hc_down_rows == 0)
    uint64_t dn_wq;
    uint64_t dn_wd;
    uint64_t dn_y;
    uint32_t hc_down_rows;
    // Monotonic L2 grid barriers (2 u32 words: bar[0] for 60-WG sync, bar[1] for 4-WG AR sync)
    uint64_t bar_ptr;
    uint32_t bar60_base; // base counter before this launch (stage1 sync = +60, stage2 sync = +120)
    uint32_t bar4_base;  // base counter for 4-WG sync (+4)
    SiteUpKA up;         // after third grid sync (+180)
};

struct MoeDnArHcDownKA {
    // Stage 1: MoE + Shared Down (reads L2-hot float h_f32[9, ff] from moe.h_xq!)
    MoeDownKKA moe;
    // Stage 2: BAR0 AR + HC combine + next-site norm/Q8
    vegajet::m5n::AllreduceKA ar;
    HcCombineKA hc;
    // Stage 3: Next-site hc_down_inject [hc_down_rows, 8192] Q8 (skip if hc_down_rows == 0)
    uint64_t dn_wq;
    uint64_t dn_wd;
    uint64_t dn_y;
    uint32_t hc_down_rows;
    uint64_t bar_ptr;
    uint32_t bar60_base;
    uint32_t bar4_base;
    SiteUpKA up;
};


}  // namespace vegajet::q4
