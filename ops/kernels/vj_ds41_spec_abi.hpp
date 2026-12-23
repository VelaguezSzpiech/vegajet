// Kernarg ABI structures for the DS41 kernel family (byte-identical to the arch spec header).
#pragma once
#include <stddef.h>
#include <stdint.h>
namespace vjds41spec {
// Byte-identical to vmar::ArTileDesc (vj_vm_ar.hpp). Use the engine's type when integrating.
struct alignas(16) ArTileDesc {
    uint64_t partial, out, peer_rx[4], peer_flag[4], rx, flag;
    uint32_t me, n, rows, tile_rows, epoch, reserved[3];
};
static_assert(sizeof(ArTileDesc) == 128 && offsetof(ArTileDesc, me) == 96, "ArTileDesc");

constexpr uint32_t kTopK = 6, kSlots = 7, kTileRows = 88;  // 59 tiles at 5120 rows
struct alignas(16) K7GuArgs {            // kernel 1a, grid = kSlots * (inter/32) work-groups of 512
    uint64_t gate_img, up_img;           // routed Q3 row-interleaved images, expert 0
    uint64_t expert_stride;              // bytes between experts, 64-bit on purpose
    uint64_t sh_gate_img, sh_up_img;     // shared expert, W4 row-interleaved
    uint64_t xq, xs, xsum;               // Q8 codes [dim], scale [dim/32] f32, block sum [dim/32] i32
    uint64_t idx;                        // i32 local expert id [topk]
    uint64_t eaq, eas, easum;            // out: [slot][inter] stripe-permuted i8, [slot][inter/32] f32 / i32
    uint64_t status;
    uint32_t dim, inter, q3_stride, w4_stride, experts;
    float swiglu_limit;                  // must be > 0 for DS41; 0 is an error, not "no clamp"
};
static_assert(sizeof(K7GuArgs) == 128 && offsetof(K7GuArgs, dim) == 104, "K7GuArgs");

// Fused k7_gu (VJ_DS41_K7_FUSE_Q=1): one launch quantises fr[dim] (fp32) into the work-group's LDS staging and
// runs gate / up / SwiGLU / Q8, eliminating the standalone k7_quant launch and its Q8 HBM round-trip.
struct alignas(16) K7GuFusedArgs {
    uint64_t gate_img, up_img;
    uint64_t expert_stride;
    uint64_t sh_gate_img, sh_up_img;
    uint64_t x;                          // fr fp32 [dim]
    uint64_t idx;                        // i32 local expert id [topk]
    uint64_t eaq, eas, easum;            // out: [slot][inter] permuted i8, [slot][inter/32] f32 / i32
    uint64_t status;
    uint32_t dim, inter, q3_stride, w4_stride, experts;
    float swiglu_limit;
};
static_assert(sizeof(K7GuFusedArgs) == 112 && offsetof(K7GuFusedArgs, dim) == 88, "K7GuFusedArgs");

// Hybrid VJ_Q2_DOT8 k7 gate/up (ops/kernels/vj_ds41_k7_q2.hip, VJ_DS41_HYBRID_Q2_LAYERS): slots 0..5 routed Q2
// against Sub4Activation (xq, xs); slot 6 shared W4 against the Q8 activation (sh_xq, sh_xs, sh_xsum).
// K7Q2Args::flags bits.  The fused bit reuses xq as the fp32 `fr` input and quantises the
// activation directly into the work-group's LDS, exactly like K7GuFusedArgs; xs/sh_x* are then unused.
constexpr uint32_t kK7Q2SharedLast = 1u << 0;
constexpr uint32_t kK7Q2FuseQ = 1u << 1;
struct alignas(16) K7Q2Args {
    uint64_t gate_img, up_img;            // routed VJ_Q2_DOT8 row-interleaved images, expert 0
    uint64_t expert_stride;               // bytes between routed expert slabs
    uint64_t sh_gate_img, sh_up_img;      // shared expert W4 row-interleaved images (slot 6)
    uint64_t xq, xs;                      // Sub4 input, or fp32 fr in kK7Q2FuseQ mode
    uint64_t sh_xq, sh_xs, sh_xsum;       // shared Q8 activation (unused in kK7Q2FuseQ mode)
    uint64_t idx;                         // i32 expert id [slots] (-1 = inactive tail slot)
    uint64_t eaq, eas, easum;             // out: Q8 [slots][inter], f32 / i32 [slots][inter/32]
    uint64_t status;                      // sticky error word (optional; 0 = none)
    uint32_t dim, inter, q2_stride, w4_stride, experts, slots, flags, pad;
    float swiglu_limit;                   // > 0 required by DS41
    uint32_t pad2;
};
static_assert(sizeof(K7Q2Args) == 160 && offsetof(K7Q2Args, dim) == 120 &&
              offsetof(K7Q2Args, swiglu_limit) == 152, "K7Q2Args ABI");

struct alignas(16) K7QuantArgs {         // kernel 0 (VJ_DS41_K7_MOE activation producer), grid = ceil(dim / 32 / 8) work-groups of 256
    uint64_t x;                          // fp32 [dim]
    uint64_t xq, xs, xsum;               // out: i8 [dim], f32 [dim/32], i32 [dim/32]
    uint64_t status;
    uint32_t dim, pad;
};
static_assert(sizeof(K7QuantArgs) == 48 && offsetof(K7QuantArgs, dim) == 40, "K7QuantArgs");

// Fast FFN norm + router logits (ops/kernels/vj_ds41_router_gemv.hip, VJ_DS41_ROUTER_GEMV=1): one launch per k7 layer
// replaces RmsF32(ffn_norm) + GemvF32(ffn_gate_inp). 240 work-groups of 256 threads (w_fmt 0 = fp32, 1 = bf16 image).
struct alignas(16) RouterGemvArgs {
    uint64_t x, gamma, w;                // fc fp32 [dim], ffn_norm fp32 [dim], router weights [rows][dim] bf16/f32
    uint64_t fr, lg;                     // out: fr fp32 [dim] (k7_quant), lg fp32 [rows] (router top-k)
    uint64_t status;
    uint32_t dim, rows, w_fmt, pad;
};
static_assert(sizeof(RouterGemvArgs) == 64 && offsetof(RouterGemvArgs, dim) == 48 && offsetof(RouterGemvArgs, w_fmt) == 56,
              "RouterGemvArgs");

// Raw FFN router logits (vj_ds41_router_logits, VJ_DS41_ZERO_VM_BLOCKS=1): replaces the bytecode GemvF32 on the
// already-normalised fp32 fr [dim] -> lg [rows] pair left in vj_vm_ffn_block when the fused mHC pre/boundary launch
// already owns the RMSNorm. Exact VM gemv_bf16 / gemv_f32 arithmetic and reduction orders. 48 B by-value kernarg.
// flags bit 0: fp32 fast (VEGAJET_FAST_DOT8=1) reduction order; ignored for the lossless bf16 image (w_fmt 1).
struct alignas(16) RouterLogitsArgs {
    uint64_t x, w, y, status;            // 0: fr fp32 [dim], router weights [rows][dim] bf16/f32, lg fp32 [rows], status
    uint32_t dim, rows, w_fmt, flags;    // 32: dim, rows, 1 = bf16 image else f32, bit0 = fp32 fast order
};
static_assert(sizeof(RouterLogitsArgs) == 48 && offsetof(RouterLogitsArgs, dim) == 32 &&
              offsetof(RouterLogitsArgs, w_fmt) == 40 && offsetof(RouterLogitsArgs, flags) == 44,
              "RouterLogitsArgs");

// Raw logits + Sol R3/K6. Only the already-normalised fr is read; no legacy router_fused RMS or selector.
struct alignas(16) RouterLogitsR3K6Args {
    RouterLogitsArgs logits;
    uint64_t bias, ids, wt, k_eff, count;  // count: rank-local, initially zero, self-reset on completion
    float gate_temp, route_scale, top_p;
    int32_t top_k, min_k, renorm_after_top_p;  // effective cap; output stride is always six
};
static_assert(sizeof(RouterLogitsR3K6Args) == 112 && offsetof(RouterLogitsR3K6Args, count) == 80 &&
              offsetof(RouterLogitsR3K6Args, gate_temp) == 88, "RouterLogitsR3K6Args");

// Compact launch geometry, with identical per-row FMA chains to the split 240-WG logits kernel for R3/K6.
inline constexpr uint32_t router_logits_r3k6_wgs(uint32_t rows, uint32_t dim, bool bf16, bool fast) {
    const uint32_t per_wg = bf16 ? 4u : !fast ? 8u : dim < 256u ? 4u : 1u;
    return (rows + per_wg - 1u) / per_wg;
}

// Single-pass fused router (ops/kernels/vj_ds41_router_fused.hip, VJ_DS41_ROUTER_FUSED=1): one launch per k7 layer
// replaces vj_ds41_router_gemv + vj_router_r{R}k{K}. Grid = rows work-groups of 256 threads; the last-arriving
// work-group elects itself through count[0] (zeroed by setup / reset_sequence and self-reset every launch) and runs
// the wave64 DPP bitonic Top-6 over lg.
struct alignas(16) RouterFusedArgs {
    uint64_t x, gamma, w, bias;          // 0: fc fp32 [dim], ffn_norm fp32 [dim], router weights [rows][dim], bias [rows]
    uint64_t fr, lg;                     // 32: fp32 [dim] (k7_quant input), logits fp32 [rows] (L2 hand-off)
    uint64_t ids, wt;                    // 48: i32 [slot_stride], f32 [slot_stride]
    uint64_t count, status;              // 64: arrival counter u32 (self-reset), sticky error word
    uint32_t dim, rows, top_k, slot_stride;  // 80
    uint32_t w_fmt, pad;                 // 96: 0 = f32, 1 = lossless bf16 image
    float gate_temp, route_scale;        // 104
    float top_p; int32_t min_k;          // 112
    int32_t renorm_after_top_p, max_experts;  // 120: max_experts 0/6 = full top_k, 1..5 hard cap (tail slots id=-1/w=0)
};
static_assert(sizeof(RouterFusedArgs) == 128 && offsetof(RouterFusedArgs, fr) == 32 &&
              offsetof(RouterFusedArgs, ids) == 48 && offsetof(RouterFusedArgs, count) == 64 &&
              offsetof(RouterFusedArgs, dim) == 80 && offsetof(RouterFusedArgs, w_fmt) == 96 &&
              offsetof(RouterFusedArgs, gate_temp) == 104 && offsetof(RouterFusedArgs, top_p) == 112 &&
              offsetof(RouterFusedArgs, renorm_after_top_p) == 120, "RouterFusedArgs");

struct alignas(16) K7DownArgs {          // kernel 1b, grid = ceil(ar.rows / ar.tile_rows) work-groups of 1024
    uint64_t down_img, expert_stride, sh_down_img;
    uint64_t eaq, eas, easum, idx, w;    // w: f32 [topk], already normalised and route-scaled
    uint64_t status;
    uint32_t inter, q3_stride, w4_stride, experts, flags, pad;
    ArTileDesc ar;
    uint64_t hc, post, comb;             // optional VJ_DS41_K7_HC_POST=1 epilogue: hc f32 [4][dim] in place, post [4], comb [16]
};
static_assert(sizeof(K7DownArgs) == 256 && offsetof(K7DownArgs, ar) == 96 && offsetof(K7DownArgs, hc) == 224, "K7DownArgs");

// Fused FFN->Attn boundary (VJ_DS41_FUSE_ATTN_BOUNDARY=1, ops/kernels/vj_ds41_hc_attn_boundary_fused.hip): one launch
// owns k7_down's down+combine+FP16-wire BAR0 AllReduce, the FFN hc_post residual update, and the next layer's Attn
// hc_pre (HcNorm + 24-mix GEMV + Sinkhorn + collapse + RMSNorm + Q8 activation image). 256 B by-value kernarg; the six
// per-card BAR0 pointers live in a static peer table. Layout is duplicated byte-identically in vj_ds41_k7_moe.hip.
struct alignas(16) K7AttnBoundaryArgs {
    uint64_t down_img, expert_stride, sh_down_img;
    uint64_t eaq, eas, easum, idx, w;
    uint64_t status;
    uint64_t ar_out;
    uint64_t peer_tbl;
    uint64_t hc, post, comb;
    uint64_t hc_fn, hc_scale, hc_base;
    uint64_t pre_in, norm_w;
    uint64_t pre_out, post_out, comb_out;
    uint64_t yq8, yq8s;
    uint64_t scratch;
    uint32_t inter, q3_stride, w4_stride, experts;
    uint32_t me, nranks, epoch, tile_rows;
    uint32_t dim, iters, flags, pad;
    float hc_eps, norm_eps;
};
static_assert(sizeof(K7AttnBoundaryArgs) == 256 && offsetof(K7AttnBoundaryArgs, epoch) == 224 &&
              offsetof(K7AttnBoundaryArgs, scratch) == 192 && offsetof(K7AttnBoundaryArgs, dim) == 232 &&
              offsetof(K7AttnBoundaryArgs, hc_eps) == 248, "K7AttnBoundaryArgs");

struct alignas(16) RmsQuantArgs {        // vj_ds41_rms_quant: 1 work-group of 256 threads (4 waves), one fp32 row
    uint64_t x;                          // fp32 [cols] input
    uint64_t w;                          // fp32 [cols] norm weights
    uint64_t out;                        // fp32 [cols] output (optional in mode 1: Q8-only attn_norm)
    uint64_t q;                          // mode 0: packed signed int4 (cols/2 B); mode 1: signed int8 (cols B)
    uint64_t sc;                         // mode 0: float2{scale, scale * sum(codes)} / 32; mode 1: float / 32
    uint32_t cols;                       // 40: multiple of 32, <= 8192
    uint32_t mode;                       // 44: 0 = Sub4 int4, 1 = Canonical Q8_1, 2 = fp32 only
    float eps;                           // 48: rms epsilon (1e-20 for DS41)
    uint32_t pad;                        // 52: reserved (0)
    uint64_t reserved;                   // 56: reserved (0)
};
static_assert(sizeof(RmsQuantArgs) == 64 && offsetof(RmsQuantArgs, cols) == 40 &&
              offsetof(RmsQuantArgs, mode) == 44 && offsetof(RmsQuantArgs, eps) == 48, "RmsQuantArgs");
// Batched independent RoPE-tail tasks (ops/kernels/vj_ds41_csa.hip, VJ_DS41_ROPE_FUSE=1): one launch rotates
// up to kRopeMultiMax independent [rows_i][dim_i] fp32 tensors in place. Each task carries its own pointer,
// inv_freq table, rows, dim, position and sign; the host patches pos[i] before every token.
inline constexpr uint32_t kRopeMultiMax = 5;
struct alignas(16) RopeMultiArgs {
    uint64_t x[kRopeMultiMax];
    uint64_t table[kRopeMultiMax];
    uint32_t rows[kRopeMultiMax];
    uint32_t dim[kRopeMultiMax];
    uint32_t pos[kRopeMultiMax];
    int32_t sign[kRopeMultiMax];
    uint32_t n;
    uint32_t pad[3];
};
static_assert(sizeof(RopeMultiArgs) == 176 && offsetof(RopeMultiArgs, rows) == 80 && offsetof(RopeMultiArgs, dim) == 100 &&
              offsetof(RopeMultiArgs, pos) == 120 && offsetof(RopeMultiArgs, sign) == 140 && offsetof(RopeMultiArgs, n) == 160,
              "RopeMultiArgs");
// Fused batched RoPE-tail + fp32->bf16 ring write (ops/kernels/vj_ds41_csa.hip, vj_ds41_rope_ring_fused,
// VJ_DS41_FUSE_ROPE_RING=1): the same independent rope tasks as RopeMultiArgs, where task `ring_task` also feeds the
// ring write of the fp32 [m][D] row image into `ring_dst` (window / chunk layout selected by fmt and ring_slots).
// The ring work-groups apply the task's RoPE tail rotation to that source row and quantise/store it in one pass.
struct alignas(16) RopeRingFusedArgs {
    RopeMultiArgs rope;          // 0: independent rope_tail tasks (including ring_task)
    uint64_t ring_dst;           // 176: ring / chunk destination image
    uint32_t m, D;               // 184, 188: ring rows and row width (D % 32 == 0, D >= 64)
    uint32_t start_pos;          // 192: first token position for slot = pos % ring_slots
    uint32_t ring_slots;         // 196: 0 = chunk buffer (row index = t), else ring slots
    uint32_t fmt;                // 200: 0 = bf16, 1 = fp8 e4m3 ++ e8m0
    uint32_t ring_task;          // 204: index in rope of the row task fused with the ring write
};
static_assert(sizeof(RopeRingFusedArgs) == 208 && offsetof(RopeRingFusedArgs, rope) == 0 &&
              offsetof(RopeRingFusedArgs, ring_dst) == 176 && offsetof(RopeRingFusedArgs, m) == 184 &&
              offsetof(RopeRingFusedArgs, start_pos) == 192 && offsetof(RopeRingFusedArgs, ring_task) == 204,
              "RopeRingFusedArgs");

// W4A4 wq_b + Q RoPE, with independent KV/side workgroups reusing the ring ABI.
// rope.rope.table[ring_task] and start_pos are also the Q RoPE frequency table and position.
struct alignas(16) AttnChainArgs {
    uint64_t w, ws, x, xs, qh;
    uint32_t rows, cols;
    RopeRingFusedArgs ring;
};
static_assert(sizeof(AttnChainArgs) == 256 && offsetof(AttnChainArgs, rows) == 40 &&
              offsetof(AttnChainArgs, ring) == 48, "AttnChainArgs");

// vj_ds41_rms_quant_pair: grid = 2 work-groups of 256 threads; blockIdx.x == 0 runs q (attn_q_a_norm, mode 0/1) and
// blockIdx.x == 1 runs kv (attn_kv_norm, mode 2). The two rows are independent and run simultaneously on two CUs.
struct alignas(16) RmsQuantPairArgs {
    RmsQuantArgs q;                      // 0: blockIdx.x == 0
    RmsQuantArgs kv;                     // 64: blockIdx.x == 1
};
static_assert(sizeof(RmsQuantPairArgs) == 128 && offsetof(RmsQuantPairArgs, q) == 0 &&
              offsetof(RmsQuantPairArgs, kv) == 64, "RmsQuantPairArgs");
// Fast DS41 straight LM head (ops/kernels/vj_ds41_head.hip, VJ_DS41_FAST_HEAD=1): one launch per token per rank
// for RmsF32(output_norm) -> Q8_1 in LDS -> VJ_Q4_DOT8 output.weight GEMV -> local argmax -> 8-byte BAR0 tropical
// argmax across the TP ranks.  W4 head rows are [rows][dim/32] nibble words (dim/2 B) and FP16 per-32 scales.
// `part` holds [nwg] fp32 local winners followed by [nwg] u32 global indices (8 * nwg bytes).  `epoch` is patched
// per token (never 0, strictly increasing), selecting both the barrier release sense and the [2][tp_n] BAR0 bank.
struct alignas(16) HeadArgs {
    uint64_t x;                    // fp32 [dim] hidden row (hcur, post mHC collapse)
    uint64_t gamma;                // fp32 [dim] output_norm gamma, or 0 when absorbed into output.weight
    uint64_t w;                    // VJ_Q4_DOT8 nibble plane [rows][dim/2]
    uint64_t ws;                   // FP16 scale plane [rows][dim/32]
    uint64_t part;                 // scratch [nwg] f32 tags ++ [nwg] u32 indices
    uint64_t out_next;             // &IoBlock::next (int32 global winning token id)
    uint64_t status;               // &IoBlock::status
    uint64_t bar;                  // 128 B grid barrier line (counter at +0, sense at +64)
    uint64_t peer_pair[4];         // per-rank BAR0 mailbox [2][tp_n] of 8-byte ArgmaxPair
    uint64_t peer_flag[4];         // per-rank BAR0 flags [tp_n] u32
    uint32_t rows;                 // this rank's local vocabulary shard rows
    uint32_t row0;                 // global vocabulary offset of row 0
    uint32_t dim;                  // reduction width (multiple of 32)
    uint32_t me;                   // this rank index in 0..tp_n-1
    uint32_t tp_n;                 // 1 = local only, >1 = BAR0 tropical reduce across tp_n ranks
    uint32_t epoch;                // per-token epoch (barrier sense + BAR0 mailbox bank)
    float eps;                     // RMSNorm epsilon (1e-20)
    uint32_t pad;
};
static_assert(sizeof(HeadArgs) == 160 && offsetof(HeadArgs, rows) == 128 && offsetof(HeadArgs, tp_n) == 144 &&
              offsetof(HeadArgs, epoch) == 148 && offsetof(HeadArgs, eps) == 152, "HeadArgs ABI");

// Two-stage lossless 2-bit screening LM head (VJ_DS41_HEAD_Q2_SCREEN=1): stage 1
// (ops/kernels/vj_ds41_head_q2.hip::vj_ds41_head_q2_screen) runs the gated sharded VJ_Q2_DOT8 head
// over this rank's vocabulary shard for M = 1..6 positions and emits the top-256 (logit, global_id)
// candidates per position after the TP=3 mailbox merge. Stage 2 (vj_ds41_head_rescore.hip) re-scores
// only those 256 candidate rows against the exact VJ_Q4_DOT8/FP16 head and runs the 8-byte BAR0
// tropical argmax fold. 208 B / 192 B by-value kernarg structs.
struct alignas(16) HeadQ2ScreenArgs {
    uint64_t x;                  // fp32 [M][dim] hidden rows (token-major, contiguous)
    uint64_t gamma;              // fp32 [dim] output_norm gamma, or 0 when absorbed
    uint64_t w;                  // this rank's VJ_Q2_DOT8 code plane [rows][dim/32][2 u32]
    uint64_t ws;                 // this rank's VJ_Q2_DOT8 metadata plane [rows][dim/64][u32]
    uint64_t logits;             // scratch fp32 [6][rows]
    uint64_t cand;               // out [M][256] 8-byte (float logit, u32 global id), key64 descending
    uint64_t bar;                // 128 B grid barrier line (counter +0, sense +64)
    uint64_t status;             // &IoBlock::status
    uint64_t peer_cand[4];       // peer payload slot of this source rank per destination rank
    uint64_t peer_rx[4];         // local payload read slot per source rank
    uint64_t peer_flag[4];       // peer BAR0 flag mailbox per destination rank
    uint32_t rows;               // this rank's local vocabulary shard rows (>= 256)
    uint32_t row0;               // global vocabulary offset of row 0
    uint32_t dim;                // hidden width (multiple of 64, <= 5120)
    uint32_t me;                 // this rank index in 0..tp_n-1
    uint32_t tp_n;               // 1 = local only, >1 = BAR0 candidate merge across tp_n ranks
    uint32_t epoch;              // per-token epoch (barrier senses + mailbox epoch)
    uint32_t M;                  // positions 1..6
    uint32_t pad;
    float eps;                   // RMSNorm epsilon (1e-20)
    uint32_t pad2[3];
};
static_assert(sizeof(HeadQ2ScreenArgs) == 208 && offsetof(HeadQ2ScreenArgs, rows) == 160 &&
              offsetof(HeadQ2ScreenArgs, me) == 172 && offsetof(HeadQ2ScreenArgs, epoch) == 180 &&
              offsetof(HeadQ2ScreenArgs, M) == 184 && offsetof(HeadQ2ScreenArgs, eps) == 192,
              "HeadQ2ScreenArgs ABI");

struct alignas(16) HeadRescoreArgs {
    uint64_t x;                  // fp32 [M][dim] hidden rows (token-major, contiguous)
    uint64_t gamma;              // fp32 [dim] output_norm gamma, or 0 when absorbed
    uint64_t w;                  // this rank's exact VJ_Q4_DOT8 nibble plane [rows][dim/2]
    uint64_t ws;                 // this rank's FP16 scale plane [rows][dim/32]
    uint64_t cand;               // [M][256] 8-byte candidate pairs from stage 1
    uint64_t out_pairs;          // optional [M] 8-byte (float, u32) exact winner pairs
    uint64_t out_next;           // &IoBlock::next (M=1 writes winner + reserved[11] logit)
    uint64_t status;             // &IoBlock::status
    uint64_t bar;                // 128 B grid barrier line
    uint64_t part;               // scratch [32] 8-byte partial pairs (one per work-group)
    uint64_t peer_pair[4];       // per-rank BAR0 mailbox [2][tp_n] 8-byte ArgmaxPair
    uint64_t peer_flag[4];       // per-rank BAR0 flags [tp_n] u32
    uint32_t rows;               // this rank's local vocabulary shard rows
    uint32_t row0;               // global vocabulary offset of row 0
    uint32_t dim;                // hidden width (multiple of 64, <= 5120)
    uint32_t me;                 // this rank index in 0..tp_n-1
    uint32_t tp_n;               // 1 = local only, >1 = BAR0 tropical argmax across tp_n ranks
    uint32_t epoch;              // per-token epoch (barrier sense / mailbox bank)
    uint32_t M;                  // positions 1..6
    uint32_t pad;
    float eps;                   // RMSNorm epsilon (1e-20)
    uint32_t pad2[3];
};
static_assert(sizeof(HeadRescoreArgs) == 192 && offsetof(HeadRescoreArgs, out_pairs) == 40 &&
              offsetof(HeadRescoreArgs, rows) == 144 && offsetof(HeadRescoreArgs, epoch) == 164 &&
              offsetof(HeadRescoreArgs, M) == 168 && offsetof(HeadRescoreArgs, eps) == 176,
              "HeadRescoreArgs ABI");

// Symbol -> explicit kernarg_bytes table entries for tools/vj_strict_gate.py --abi-header verification.
inline constexpr const char* kHeadSymbol = "vj_ds41_head";
inline constexpr uint32_t kHeadKernargBytes = 160;
static_assert(kHeadKernargBytes == sizeof(HeadArgs), "kHeadKernargBytes");
inline constexpr const char* kHeadQ2Symbol = "vj_ds41_head_q2";
inline constexpr uint32_t kHeadQ2KernargBytes = 160;
static_assert(kHeadQ2KernargBytes == sizeof(HeadArgs), "kHeadQ2KernargBytes");
inline constexpr const char* kHeadQ2ScreenSymbol = "vj_ds41_head_q2_screen";
inline constexpr uint32_t kHeadQ2ScreenKernargBytes = 208;
static_assert(kHeadQ2ScreenKernargBytes == sizeof(HeadQ2ScreenArgs), "kHeadQ2ScreenKernargBytes");
inline constexpr const char* kHeadRescoreSymbol = "vj_ds41_head_rescore";
inline constexpr uint32_t kHeadRescoreKernargBytes = 192;
static_assert(kHeadRescoreKernargBytes == sizeof(HeadRescoreArgs), "kHeadRescoreKernargBytes");
inline constexpr uint64_t kHeadScreenPeerBankBytes = 16384ull;  // >= 6 * 256 * 8 = 12288 B, ping-ponged by (epoch & 1)

// MlaLatentArgs::flags: bit 0 = BF16 output (existing). VJ_DS41_SHARD_ATTN_TP3=1 head-parallel range is carried in
// the upper bits without changing the 128 B ABI: bits 8..15 = head0, bits 16..23 = local_heads (0 = all a.heads).
// In shard mode qh holds only the local [local_heads][512] rows, oq/os keep the global [64][512] layout and the
// kernel writes zero rows for foreign heads so the full-layout wo_a reads an exact partial activation.
inline constexpr uint32_t kMlaFlagBf16Out = 1u;
inline constexpr uint32_t kMlaHead0Shift = 8u, kMlaHeadsShift = 16u;
inline constexpr uint32_t kMlaHead0Mask = 0xffu << kMlaHead0Shift, kMlaHeadsMask = 0xffu << kMlaHeadsShift;
// Short-context ultra only: counts of foreign rows immediately left/right of the local slice
// which are read by this rank's boundary oLoRA groups. The legacy kernel ignores these bits.
inline constexpr uint32_t kMlaClearLeftShift = 1u, kMlaClearRightShift = 24u, kMlaClearCountMask = 0x7fu;
struct alignas(16) MlaLatentArgs {       // kernel 2a, grid = local_heads * wph, work-groups of 512
    uint64_t qh, win, cmp, sel, sink, rope, oq, os, status;  // sel: i32 [n_sel]; oq/os: E4M3 [h][512], E8M0 [h][16]
    uint32_t pos, heads, lat, rope_dim, win_slots, n_sel, win_stride, cmp_stride;
    uint32_t src_layer, cmp_visible; float softmax_scale; uint32_t flags;
    uint32_t window, pad;                // window = 128 (logical); win_slots >= window + M - 1 (physical)
};
static_assert(sizeof(MlaLatentArgs) == 128 && offsetof(MlaLatentArgs, pos) == 72, "MlaLatentArgs");
inline constexpr const char* kCsaFastSymbol = "vj_ds41_csa_fast";
inline constexpr uint32_t kCsaFastKernargBytes = 128;
static_assert(sizeof(MlaLatentArgs) == kCsaFastKernargBytes);

struct alignas(16) OloraArgs {           // kernel 2b: wo_a, grid barrier, wo_b
    uint64_t oq, os, woa, woa_scale, mid, wob_img, out, status, bar;
    uint32_t groups, dg, R, dim, K, wob_stride, group0, flags, bar_slot, sense;   // K = groups * R = 8192 replicated
    ArTileDesc ar;                       // ar.n == 0: replicated mixer, no push
};
static_assert(sizeof(OloraArgs) == 240 && offsetof(OloraArgs, ar) == 112, "OloraArgs");

template <uint32_t M> struct VerifyLds { // Spec 3: LDS of the verify down kernel, no activation staging
    static_assert(M >= 1 && M <= 6, "M");
    static constexpr uint32_t kPairs = M * kSlots;
    static constexpr uint32_t down_bytes = kPairs * kTileRows * 4u;
    static constexpr uint32_t gu_bytes = M * (1280u + 40u * 8u);   // one K/4 chunk: codes + scale + sum
};
static_assert(VerifyLds<4>::down_bytes == 9856 && VerifyLds<4>::gu_bytes == 6400, "M<=4 fits 12 KiB");
static_assert(VerifyLds<6>::down_bytes == 14784 && VerifyLds<6>::gu_bytes == 9600, "M=5..6 object");
static_assert((5120u + kTileRows - 1u) / kTileRows == 59u && kTileRows % 8u == 0u, "<= 60 CUs, <= 64 flags");

// Fused Attn->FFN boundary (ops/kernels/vj_ds41_hc_boundary_fused.hip, VJ_DS41_FUSE_BOUNDARY=1): one launch owns the
// Attn wo_b BAR0 AllReduce + Attn hc_post residual update and the following FFN hc_pre (HcNorm + 24-mix GEMV +
// Sinkhorn + hc_pre collapse + RMSNorm + optional quant image). 256 B kernarg (fits BatchDispatch::kernarg).
inline constexpr uint32_t kHcBoundaryOutF32 = 1u << 0, kHcBoundaryOutBf16 = 1u << 1, kHcBoundaryOutQ8 = 1u << 2,
                          kHcBoundaryOutQ8_1 = 1u << 3, kHcBoundaryWireF16 = 1u << 8;
struct alignas(16) HcBoundaryArgs {
    // BAR0 AllReduce partial image (this rank's Attn wo_b output) and TP=3 direct-push mailbox.
    uint64_t partial, rx;
    uint64_t peer_rx[3];
    uint64_t flag;
    uint64_t peer_flag[3];
    // Attn hc_post coefficients and the residual stream H [4][dim] fp32, read and written in place.
    uint64_t ar_post, ar_comb, hc;
    // FFN hc_pre: mix matrix [24][4*dim] fp32, scale [3] fp32, base [24] fp32, carried attn pre [4] fp32,
    // optional norm gamma [dim] fp32 (0 = rmsnorm_absorb folded it) and the sinkhorn outputs.
    uint64_t hc_fn, hc_scale, hc_base, pre_in, norm_w;
    uint64_t pre_out, post_out, comb_out;
    // Normalized / quantized FFN activation image selected by flags.
    uint64_t y, ybf16, yq8, yq8s, yq1;
    // Internal grid barrier + mix arrival counter (and, for Mega, the partials in vj_ds41_hc_mega.hpp).
    // Scratch is zeroed at setup/reset; status is the external error word.
    uint64_t scratch, status;
    uint32_t dim, tile_rows, me, nranks, flags, epoch, iters;
    float hc_eps, norm_eps;
    uint32_t pad;
};
static_assert(sizeof(HcBoundaryArgs) == 256 && offsetof(HcBoundaryArgs, ar_post) == 72 &&
              offsetof(HcBoundaryArgs, hc) == 88 && offsetof(HcBoundaryArgs, hc_fn) == 96 &&
              offsetof(HcBoundaryArgs, pre_in) == 120 && offsetof(HcBoundaryArgs, pre_out) == 136 &&
              offsetof(HcBoundaryArgs, y) == 160 && offsetof(HcBoundaryArgs, scratch) == 200 &&
              offsetof(HcBoundaryArgs, dim) == 216 && offsetof(HcBoundaryArgs, epoch) == 236 &&
              offsetof(HcBoundaryArgs, hc_eps) == 244, "HcBoundaryArgs ABI");
}  // namespace vjds41spec
