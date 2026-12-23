// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace vegajet::vm {
struct alignas(64) VjVmOpDesc { uint32_t opcode,flags,rows,cols; uint64_t ptr0,ptr1,ptr2,ptr3,ptr4; uint32_t aux0; float eps; };
static_assert(sizeof(VjVmOpDesc)==64 && alignof(VjVmOpDesc)==64,"VM descriptor ABI");
static_assert(offsetof(VjVmOpDesc,ptr0)==16 && offsetof(VjVmOpDesc,aux0)==56,"VM descriptor offsets");
static_assert(std::is_standard_layout<VjVmOpDesc>::value,"VM descriptor must be standard layout");

enum Opcode : uint32_t { ArResRmsQ8=1,GemvQ4A8=2,GemvQ8Dp4a=3,QkNormRopeKv=4,FlashDecodeGqa=5,GridBarrier=6,GemvQ4Dot8=7,MoeRouterTopK=8,ActMulQ8=9,MoeExpertCombine=10,RmsF32=11,PagedKvStore=12,GatedDelta=13,LatentAttention=14,ResidualAddF32=15,QuantizeF32=16,GemvF32=17,ActMulF32=18,MoeGateUpF32=19,MoeDownF32=20,ConvertF32ToF16=21,GemvQ3Dot8=22,GemvQ2Dot8=23,
                     // model-family ops (ops/kernels/vj_vm_math.hpp); append-only like OpKind
                     HcNorm=24,HcActScale=25,HcReduce=26,HcPost=27,GdnConv=28,GdnDelta=29,GatedNorm=30,MlaAbsorb=31,
                     IndexerScore=32,IndexerTopK=33,KPool=34,PleGate=35,PleConv=36,GemvIqPacked=37,ArTile=38,
                     // hy_v4_flash (ops/kernels/vj_vm_engram.hpp)
                     KPoolGate=39,EngramRows=40,EngramGate=41,EngramDelta=42,
                     // Phase C distributed 8-byte (max_val, global_vocab_idx) argmax
                     ReduceArgmax=43,PostNormHcPost=44,ResidualPostNormHcPost=45,
                     // bailingmoe3 (Ling-3.2): Kimi delta attention, per-key-channel decay (KdaDesc below)
                     KdaDelta=46,
                     // FP32 [vocab,cols] table, scalar uint32 id, FP32 [rows,cols] result.
                     // aux0 = vocab, ptr3 = copies per slot, ptr4 = noise id for slots after zero.
                     DsparkLookup=47 };
// Independent HcPost with ptr1 pointing here. Keep RMS and HC epsilons separate.
struct alignas(16) PostNormInputs {
    uint64_t x, add, gamma;
    float eps;
    uint32_t reserved;
};
static_assert(sizeof(PostNormInputs) == 32, "post norm ABI");
// VJ_VM_OP_PROFILE bucket of an opcode (IoBlock::reserved[0..9]): 0 GridBar, 1 GemvQ8, 2 GemvQ4, 3 GemvSub4/IQ,
// 4 RouterTopK, 5 ActMul, 6 MoeComb, 7 ArTile, 8 Norm/HC/Q, 9 Other. Shared by the kernels and the host profiler.
// A nonzero focus opcode (cache_policy bits 8..13, profile mode only) is timed alone in bucket 9; the rest of
// "Other" then folds into bucket 5, so one run attributes Other opcode by opcode across steps.
constexpr uint32_t kProfFocusShift = 8u, kProfFocusMask = 0x3fu;
constexpr uint32_t prof_bucket_of(uint32_t opc) {
    return opc == GridBarrier ? 0u
         : opc == GemvQ8Dp4a ? 1u
         : (opc == GemvQ4Dot8 || opc == GemvQ4A8) ? 2u
         : (opc == GemvQ2Dot8 || opc == GemvQ3Dot8 || opc == GemvIqPacked) ? 3u
         : opc == MoeRouterTopK ? 4u
         : (opc == ActMulQ8 || opc == ActMulF32) ? 5u
         : opc == MoeExpertCombine ? 6u
         : opc == ArTile ? 7u
         : (opc == HcNorm || opc == HcActScale || opc == HcReduce || opc == HcPost ||
            opc == PostNormHcPost || opc == ResidualPostNormHcPost || opc == RmsF32 ||
            opc == QuantizeF32 || opc == ArResRmsQ8) ? 8u
         : 9u;
}
constexpr uint32_t prof_bucket_focus(uint32_t opc, uint32_t focus) {
    return (focus != 0u && opc == focus) ? 9u
         : (focus != 0u && prof_bucket_of(opc) == 9u) ? 5u
         : prof_bucket_of(opc);
}
static_assert(KdaDelta <= kProfFocusMask, "profile focus field holds every opcode");
// prof_bucket_of for every 6-bit opcode, as a table: kernels read one byte instead of a compare chain.
struct ProfBucketLut { uint8_t b[kProfFocusMask + 1u]; };
constexpr ProfBucketLut make_prof_bucket_lut() {
    ProfBucketLut l{};
    for (uint32_t i = 0; i <= kProfFocusMask; ++i) l.b[i] = static_cast<uint8_t>(prof_bucket_of(i));
    return l;
}
enum Flag : uint32_t { NonTemporalWeights=1u<<0,BarrierAfter=1u<<2,DynamicCacheBypass=1u<<3,GeGluActivation=1u<<4,F32KvInput=1u<<5,SkipRms=1u<<6,F16LatentCache=1u<<7,
                 HcFlat=1u<<8,HcIndependent=1u<<9,SiluGate=1u<<10,GateOnly=1u<<11,F16Weights=1u<<12,
                 SigmoidRouter=1u<<13,RouterNorm=1u<<14,
                 // Routed-expert GEMV (FFN kernels only; see VjExpertGemvDesc below): the weight tensor is the
                 // per-expert concatenation and ptr3 (Q8/Q4/sub-4) or ptr1 (IQ) is re-read as the expert descriptor.
                 ExpertIndexed=1u<<15,
                 // With ExpertIndexed: expert j reads its own activation slice (x + j*cols, scales + j*scale_bytes),
                 // which is what a down projection consumes; clear means the k experts share one x vector (gate/up).
                 ExpertSplitAct=1u<<16,
                 // Producers (ArResRmsQ8 / ActMulQ8 / QuantizeF32): write a sub-4-bit ready activation instead of the
                 // int8 one, i.e. signed int4 codes packed two per byte plus the float2 per-32 scale pair this
                 // contract requires, so a GemvQ3Dot8/GemvQ2Dot8 consumes the producer output with no repack step.
                 Sub4Activation=1u<<17,
                 // PagedKvStore: the cache planes are FP32 (k/v copied as FP32, F32KvInput implied); the hy_v4
                 // indexer rows [value | gate] that KPoolGate reads as floats.
                 F32Cache=1u<<18,
                 // ActMulF32 / ActMulQ8 (SiLU): ggml_swiglu_clamp with limit = op.eps:
                 // silu(min(a, limit)) * clamp(b, -limit, limit) (hy_v4 routed experts, limit 10).
                 SwigluClamp=1u<<19,
                 // Phase C: persistent work-stealing atomicAdd MoE tile queue over (expert, n_tile) pairs.
                 WorkStealMoe=1u<<20,
                 // Phase C: canonical block-32 (int8[32], fp16 d, fp16 s) Q8_1 activation ABI.
                 CanonicalQ8_1=1u<<21,
                 // M3: Fuse HcActScale(silu(x/hc)) + Q8 quant directly into GemvQ8Dp4a LDS prologue (cols <= 512).
                 FuseHcActScaleInput=1u<<22,
                 // GdnDelta only: ptr1 (unused by the straight-line GDN path) points to a VjVmTreeDesc, which carries
                 // the batch width, the Split-K parts and the differential-tree commit state. Clear keeps the
                 // single-token M == 1 path byte-for-byte as it is today.
                 TreeBatch=1u<<23,
                 // Genesis PW-06 + PW-RL5: 100% lossless BF16 router weights (lower 16 bits verified == 0 on load).
                 Bf16Weights=1u<<24,
                 // Genesis: dense GemvQ4A8 whose weight image is VJ_Q4_A8 (asymmetric u4 codes, fp16 d | fp16 m per 32,
                 // odd-256 TCC row strides) instead of VJ_Q4_DOT8. Dense only; the batched M>1 paths refuse it.
                 AsymQ4Weights=1u<<25,
                 // Genesis PW-OM1 (VEGAJET_GENESIS_GATE_3BIT=1): dense GemvQ4A8 whose weight image is VJ_G3_S32
                 // (per 32: 12 B of 3-bit codes c = q + 4, q in [-4, 3], then a separate FP16 signed-scale plane).
                 // Decoded ONLY by vj_hy4_mla_straight; every other kernel and the batched paths refuse it.
                 Q3Weights=1u<<26,
                 // bailingmoe3 (Ling-3.2). No kernel implements these three yet: core/vm_lower_bailingmoe3 names them as
                 // plan gaps, so an engine never dispatches an op that would silently ignore them.
                 // MoeRouterTopK + SigmoidRouter: group-limited selection (llama.cpp build_moe_ffn, n_expert_groups > 1).
                 // ptr4 (unused by the router) carries the integer n_groups | n_groups_used << 16; the selection values
                 // (sigmoid + exp_probs_b) of every group are scored by their top-2 sum, only the n_groups_used best
                 // groups stay eligible for the top-k (vmmath::router_sigmoid_group_topk, ops/kernels/vj_vm_router.hpp).
                 GroupLimitedRouter=1u<<27,
                 // GatedNorm GateOnly: z holds ONE value per row (a per-head gate [rows]) broadcast over the row's cols
                 // (the bailingmoe3 MLA attn_gate [d, n_head]); clear: z is [rows, cols] like x (the hy_v4 gate).
                 GateRowBroadcast=1u<<28,
                 // ActMulF32 / ActMulQ8 (SiLU): the post-activation clamp of llama.cpp build_ffn / build_moe_ffn for
                 // every arch outside the swiglu_clamp list, limit = op.eps:
                 // min(silu(a), limit) * clamp(b, -limit, limit). Not SwigluClamp (silu(min(a, limit)) * clamp(b)).
                 SiluClampPost=1u<<29 };
enum CachePolicy : uint32_t { CacheDefault=0,CacheStreaming=1,CacheCoherent=2 };
// Phase C batch-ready launch ABI: M >= 1 (0 treated as 1), SSA scratch sized for kMaxBatchTokens = 8.
constexpr uint32_t kMaxBatchTokens = 8u;
// Bounded s_memrealtime() spin timeout: 2.0 s at 100 MHz Vega 20 real-time clock.
constexpr uint64_t kSpinTimeoutTicks = 200000000ULL;
// Canonical block-32 Q8_1 activation block: 32 signed int8s + fp16 scale d + fp16 scaled sum s (36 B).
struct alignas(4) Q8_1Block { int8_t qs[32]; uint16_t d; uint16_t s; };
static_assert(sizeof(Q8_1Block)==36 && alignof(Q8_1Block)==4,"canonical block-32 Q8_1 ABI");
struct alignas(16) VjVmLaunchDesc { uint32_t num_ops,cache_policy,flags,batch_tokens; };
static_assert(sizeof(VjVmLaunchDesc)==16,"VM launch ABI");
static_assert(offsetof(VjVmLaunchDesc,cache_policy)==4 && offsetof(VjVmLaunchDesc,flags)==8 &&
              offsetof(VjVmLaunchDesc,batch_tokens)==12,"VM launch field offsets");
static_assert(std::is_trivially_copyable<VjVmLaunchDesc>::value,"VM launch descriptor must be trivially copyable");

// Independent store also usable after a rotary descriptor via ordered dispatch.
// One token, one head. State layout [key_dim,value_dim]; g and beta in gates[2].
struct DeltaDesc { uint64_t q,k,v,gates,state,out; uint32_t key_dim,value_dim; };
static_assert(sizeof(DeltaDesc)==56,"GatedDelta descriptor size");
static_assert(offsetof(DeltaDesc,key_dim)==48 && offsetof(DeltaDesc,value_dim)==52,"GatedDelta dim offsets");
static_assert(std::is_standard_layout<DeltaDesc>::value && std::is_trivially_copyable<DeltaDesc>::value,
              "GatedDelta descriptor must be a copying-standard-layout aggregate");
// Absorbed MLA: per-head projected latent queries and rotary queries, shared
// latent/rotary cache, per-head value up-projection [heads,output_dim,rank].
struct LatentDesc {uint64_t query,rot_query,latent,rot_key,value_proj,out;uint32_t heads,tokens,rank,rot_dim,output_dim;float scale;};
static_assert(sizeof(LatentDesc)==72,"MLA descriptor size");
static_assert(offsetof(LatentDesc,heads)==48 && offsetof(LatentDesc,output_dim)==64 && offsetof(LatentDesc,scale)==68,
              "MLA descriptor field offsets");
static_assert(std::is_standard_layout<LatentDesc>::value && std::is_trivially_copyable<LatentDesc>::value,
              "MLA descriptor must be a copying-standard-layout aggregate");
// F16LatentCache selects FP16 latent and rot_key arrays; other fields stay FP32.
// Latent arrays are logically contiguous; page-table indirection is not supported.
// v_dim (the former tail padding, so size and every offset are unchanged): 0 = the v plane has the k plane's width
// (heads x dim, GQA); non-zero = two planes of unequal width, k = heads x dim, v = heads x v_dim (the MLA latent
// kv_lora and rotary-key qk_rope planes, heads = 1).
struct KvStoreDesc { uint64_t k,v,k_cache,v_cache,page_table; uint32_t position,page_tokens,pages,heads,dim,v_dim; };
static_assert(sizeof(KvStoreDesc)==64,"KV store descriptor size");
static_assert(offsetof(KvStoreDesc,page_table)==32 && offsetof(KvStoreDesc,position)==40 && offsetof(KvStoreDesc,dim)==56 &&
              offsetof(KvStoreDesc,v_dim)==60,
              "KV store descriptor field offsets");
static_assert(std::is_standard_layout<KvStoreDesc>::value && std::is_trivially_copyable<KvStoreDesc>::value,
              "KV store descriptor must be a copying-standard-layout aggregate");
struct VjVmFlashDesc {
    uint64_t q,k_cache,v_cache,out,lse;
    uint32_t q_heads,kv_heads,head_dim,page_tokens;
    uint32_t context_tokens,page_count,gqa_group,reserved;  // reserved: TP query-head offset in the first KV group
    uint64_t page_table; // u32 page IDs; physical KV pages are contiguous
    float scale;
};
// This is the struct that actually carries attention geometry (q_heads, kv_heads, head_dim, gqa_group),
// so its layout is asserted field by field: every field sits after a run of uint32s, and a reordered or
// added field would silently move page_table/scale while the binder's offsetof relocations still
// compiled, making the device read the wrong word. Guarded on both the host and the device path.
static_assert(sizeof(VjVmFlashDesc)==88,"flash descriptor size");
static_assert(offsetof(VjVmFlashDesc,q_heads)==40 && offsetof(VjVmFlashDesc,head_dim)==48,"flash head geometry offsets");
static_assert(offsetof(VjVmFlashDesc,page_tokens)==52 && offsetof(VjVmFlashDesc,context_tokens)==56,"flash page offsets");
static_assert(offsetof(VjVmFlashDesc,gqa_group)==64 && offsetof(VjVmFlashDesc,page_table)==72 &&
              offsetof(VjVmFlashDesc,scale)==80,"flash tail offsets");
static_assert(std::is_standard_layout<VjVmFlashDesc>::value && std::is_trivially_copyable<VjVmFlashDesc>::value,
              "flash descriptor must be a copying-standard-layout aggregate");

// Single-token routed FP32 projections. Gate/up matrices are
// [experts,intermediate,hidden]; input[hidden], IDs[top_k]. Output contains
// all gate slots followed by all up slots: [2,top_k,intermediate]. Optional
// shared[intermediate] is added to gates only, before separate activation.
// Down matrices are [experts,hidden,intermediate]; input[top_k,intermediate],
// mixture[top_k]; output[hidden] is the weighted sum of selected projections.
struct MoeF32Desc {
    uint64_t weights,up_weights,input,ids,mixture,output;
    uint32_t experts,hidden,intermediate,top_k;
    uint64_t shared;
};
static_assert(sizeof(MoeF32Desc)==72 && offsetof(MoeF32Desc,shared)==64,"routed FP32 ABI");
static_assert(offsetof(MoeF32Desc,top_k)==60,"routed FP32 top_k offset");
static_assert(std::is_trivially_copyable<MoeF32Desc>::value,"routed FP32 descriptor must be trivially copyable");
// ResidualAddF32 / ActMulF32: ptr0/ptr1 inputs, ptr2 output [rows,cols].
// QuantizeF32: ptr0 FP32, ptr1 Q8, ptr2 scales [rows,ceil(cols/32)],
// optional ptr3 dequantized FP32. Partial last blocks never cross row bounds.
// GemvF32: ptr0 weights[rows,cols], ptr1 x[cols], ptr2 y[rows], optional ptr3 bias.
// ConvertF32ToF16: ptr0 FP32 input, ptr1 FP16 output [rows,cols], round-nearest-even.
// MoeGateUpF32 / MoeDownF32: ptr0 points to MoeF32Desc.
// QkNormRopeKv: optional ptr2 out (otherwise in-place); SkipRms means RoPE only.
// PagedKvStore: F32KvInput converts input K/V FP32 to the unchanged FP16 cache.

// Main descriptor pointer ABI:
// ArResRmsQ8: ptr0 x FP32, ptr1 residual FP32 in/out, ptr2 norm weights FP32,
// ptr3 signed Q8 output, ptr4 FP32 scales [ceil(cols/32)]. TP1 local only;
// collective is host-decomposed.
// GEMV Q8/Q4A8/Q4DOT8: ptr0 row-major signed Q8 or low-nibble-first signed Q4
// weights; ptr1 FP16 row scales [rows,ceil(cols/32)]; ptr2 signed Q8 activations
// except Q4DOT8 (signed packed Q4); ptr3 FP32 activation scales per 32 values
// (Q4DOT8 scales each 32 values); ptr4 FP32 y[rows].
// GEMV Q3DOT8/Q2DOT8 (docs/specs/VJQ_SUB4.md, group 64): ptr0 is the sub-4-bit code
// plane, three (Q3) or two (Q2) words per 32 weights with four 2-bit low fields per
// byte and word 2 carrying bit 2 of every code; ptr1 is one metadata word per 64
// weights, fp16(scale) | fp16(zero) << 16; ptr2 is the same packed int4 activation
// plane as Q4DOT8 (nibble n = column, 4 words per 32), so a sub-4-bit tensor needs no
// activation repack; ptr3 is float2{scale, sum} per 32; ptr4 FP32 y[rows]. Codes are
// unsigned 0..2^bits-1, so the affine zero point is applied in the FP32 epilogue
// (y = scale_w * (x_scale * dot - zero * x_sum)) and no zero table is built.
//
// Activation layouts, exactly as the GEMVs read them (one vector is "cols" wide, cols/32 = nb blocks):
//   Q8Dp4a / Q4A8: ptr2 is "cols" signed int8 bytes; ptr3 is nb FP32 scales, one per 32 columns. The dot is
//     sum(int8 w * int8 x) per 32, scaled by fp16(row scale) * x_scale[b]. ArResRmsQ8 (ptr3 int8, ptr4 nb floats),
//     ActMulQ8 (ptr2 int8, ptr3 nb floats) and QuantizeF32 (ptr1 int8, ptr2 nb floats) already write this pair.
//   Q4Dot8: ptr2 is the packed signed int4 activation plane (4 words per 32, nibble n = column); ptr3 is nb FP32
//     scales. Only the int4 packing differs from Q4A8.
//   Q3Dot8 / Q2Dot8: ptr2 is the same packed signed int4 plane, but ptr3 is nb float2{x_scale, x_scale * sum(code)}
//     -- the second lane is the *scaled* activation sum of that 32-block, because the epilogue subtracts
//     zero * x_sum (a raw sum would scale the zero point twice). Same 32-column block as the Q8 scales, not 64:
//     the per-64 word at ptr1 is the weight metadata. No in-tree producer emitted that pair before Sub4Activation.
//   GemvIqPacked: ptr0 -> IqGemvDesc, its x is FP32 (no activation quantisation, no scale array).
// Sub4Activation makes ArResRmsQ8, ActMulQ8 and QuantizeF32 emit the Q3/Q2 pair instead of the Q8 one: the same
// activation/scale slots receive the packed int4 plane (cols/2 bytes) and the float2 plane (2 * nb floats), so a
// sub-4-bit FFN needs no second dispatch. The slots are ptr3+ptr4 (ArResRmsQ8), ptr2+ptr3 (ActMulQ8) and
// ptr1+ptr2 (QuantizeF32); those ops own no other spare pointer, so the layout is replaced in place, not added.
//
// Expert-indexed mode (Flag::ExpertIndexed, FFN kernels only). A routed-expert tensor is uploaded as the
// concatenation of the per-expert slabs, plane by plane: plane p of expert e starts at plane_off[p] +
// e * (bytes of plane p of one expert). With the flag set, ptr0/ptr1 stay the base of the weight plane and the
// row-scale/metadata plane of expert 0, ptr2 the activation base and ptr4 the output; ptr3 (Q8Dp4a/Q4A8/Q4Dot8/
// Q3Dot8/Q2Dot8) is re-read as VjExpertGemvDesc, which carries the top-k ids (u32[k] as MoeRouterTopK writes
// them), the activation scale plane, both per-expert strides and the expert count used to range-check the ids.
// GemvIqPacked keeps all of its planes inside IqGemvDesc and takes the same information from
// VjExpertIqGemvDesc at its otherwise unused ptr1. Expert j (in selection order, not id order) reads slab
// ids[j] of every plane, and writes y[j * rows + r], so a gate/up GEMV produces [k, ff] and a down GEMV [k, d].
// Activation: without ExpertSplitAct the k experts share ptr2/ptr3 (gate/up, one hidden vector); with it expert j
// reads x + j * (cols bytes for Q8/Q4A8, cols/2 for the int4 planes) and its scales at x_scales + j * (nb floats,
// or 2 * nb for the sub-4 float2 pair), which is the down projection. An id >= experts sets status bit 0 and
// skips that expert; a zero w_stride or s_stride is a descriptor bug and sets status bit 0 for the whole op.
// QkNormRopeKv: ptr0 FP32 vectors in/out, ptr1 FP32 norm weights; rows=heads,
// cols=head dim, aux0=position, eps=RMS epsilon; split-half RoPE.
// FlashDecodeGqa: ptr0 -> VjVmFlashDesc. q is FP32 [q_heads,head_dim], K/V
// caches are FP16 [physical_page,page_tokens,kv_heads,head_dim], page_table maps
// logical pages to physical pages; out FP32 [q_heads,head_dim], optional LSE.
// GridBarrier with ptr0 == 0 ends the launch: split the program there (or at BarrierAfter) and launch the next
// segment after ordered completion. With ptr0 != 0 it is an in-kernel grid barrier on that scratch line (counter at
// [0], sense at [16], 64 B apart; aux0 = this barrier's sense value, increasing per barrier), bounded at 5e6
// s_sleep polls: a timeout sets status bit 1 and ends the launch instead of hanging. Only valid when every
// workgroup of the launch is resident (one persistent wave).
// MoeRouterTopK: ptr0 logits FP32 [rows,cols], ptr1 IDs u32 [rows,aux0],
// ptr2 FP32 normalized selected weights [rows,aux0]; rows=tokens, cols=experts.
// ActMulQ8: ptr0 gate FP32, ptr1 up FP32, ptr2 signed Q8 output, ptr3 FP32
// scales per 32; GeGluActivation chooses tanh-approximate GELU, otherwise SiLU.
// MoeExpertCombine: ptr0 already gathered expert outputs FP32 [rows,aux0,cols],
// ptr2 weights FP32 [rows,aux0], ptr3 FP32 output [rows,cols]. ptr1 reserved.

// ---- model-family descriptors (opcodes 24..37) ----------------------------------------------------------------------
// HcNorm: ptr0 x [rows=hc, cols=d], ptr1 gamma [hc, d], ptr2 out; per-stream RMS * gamma. HcFlat: one RMS over the
//   whole rows*cols vector and no gamma (iHC; ptr1 ignored).
// HcActScale: ptr0 in, ptr1 out, cols = n, aux0 = hc: y = silu(x / hc).
// HcReduce: ptr0 x [hc, d], ptr2 out [d]; gated: ptr1 gate [hc, d], out = mean_c x * sigmoid(gate);
//   HcIndependent: ptr1 mixes [2 hc], ptr3 base [2 hc], ptr4 scale [2], eps = hc epsilon, out = sum_c x * pre_c.
// HcPost: ptr0 residual [hc, d] in/out, ptr1 block output [d]; gated: ptr2 inject [hc], w_c = 2 sigmoid(inject_c/hc);
//   HcIndependent: ptr2 mixes, ptr3 base, ptr4 scale, eps, aux0 = float bits of the magnitude.
// GdnConv: ptr0 x [rows=channels], ptr1 w [channels, cols=K] FP32, ptr2 state [channels, K-1] oldest first (shifted
//   in place), ptr3 out = silu(conv).
// GatedNorm: ptr0 x [rows, cols], ptr1 w [cols], ptr2 z [rows, cols], ptr3 out; rms(x) * w * act(z), act = silu with
//   SiluGate else sigmoid. GateOnly: out = x * sigmoid(z) (no norm; the hy_v4 gated-MLA gate).
// MlaAbsorb: ptr0 q [H, stride], ptr1 wk_b [H, kv_lora, nope] (FP32, or FP16 with F16Weights), ptr2 out [H, kv_lora];
//   rows = H, cols = kv_lora, aux0 = nope | stride << 16.
// FlashDecodeGqa / LatentAttention: optional ptr1 -> AttnMaskDesc (sliding window, attention sinks, indexer block
//   selection). ptr1 == 0 keeps full causal attention.
struct AttnMaskDesc { uint64_t sinks, sel; uint32_t window, ratio; };
// LatentAttention op.aux0: the value_proj encoding. kLatentValueF32 (0): FP32 rows [heads * output_dim][rank].
// kLatentValueQ8_0 (8, the ggml type id): the disk rows as stored, rank / 32 blocks {fp16 d, int8 q[32]} of 34 B,
// decoded at use as float(q) * d, which is exact and equal to the FP32 image. Kernels refuse any other value (and
// Q8_0 with rank % 32 != 0) through status bit 0. Selection is by descriptor only: a Q8_0 value operand of whole
// 32-column blocks inside the kernel's 512-wide latent.
// kLatentMaxRank: LatentDesc.rank bound of both encodings, the kernel's float s_lat[512] LDS staging array. A wider
// latent is refused by the host before any upload or bind (core/vm_latent_value.hpp rank_fits), and by the kernel
// through status bit 0; it is never routed to the FP32 encoding as a fallback.
// kLatentValueF16 (16): compact FP16 rows [heads * output_dim][rank] * 2 B, decoded only by the straight-line
// W4 MLA kernels (VJ_LING_W4_MLA_STRAIGHT). vj_vm_mla_block refuses it (status bit 0 / host fail-closed).
constexpr uint32_t kLatentValueF32 = 0u, kLatentValueQ8_0 = 8u, kLatentValueF16 = 16u, kLatentMaxRank = 512u;
constexpr uint32_t latent_value_encoding(uint32_t disk_type, uint64_t rank) {
    return disk_type == 8u && rank != 0u && rank % 32u == 0u && rank <= kLatentMaxRank ? kLatentValueQ8_0
                                                                                      : kLatentValueF32;
}
static_assert(sizeof(AttnMaskDesc)==24 && offsetof(AttnMaskDesc,window)==16,"attention mask descriptor ABI");
// GdnDelta: one token (or M tokens in LumoTree verify), all v-heads. conv = convolved [q | k | v] row;
// state [nv, dv, dk]; out [nv, dv]; gdn_rollback_slot selects the LumoTree single-write rollback slot.
struct GdnDesc { uint64_t conv,alpha,beta,dt_bias,a,state,out; uint32_t nk,nv,dk,dv; float eps; uint32_t gdn_rollback_slot; };
static_assert(sizeof(GdnDesc)==80 && offsetof(GdnDesc,nk)==56 && offsetof(GdnDesc,eps)==72 &&
              offsetof(GdnDesc,gdn_rollback_slot)==76,"GDN descriptor ABI");
// KdaDelta (ptr0 -> KdaDesc): one token, all heads, Kimi delta attention with a per-key-channel decay
// (llama.cpp src/models/bailingmoe3.cpp + delta-net-base.cpp build_delta_net_autoregressive with g [S_k, H]).
// q, k, v are the three convolved streams [nh * dk] / [nh * dv] (GdnConv outputs, SiLU applied); f is the raw
// ssm_f_a projection [nh * dk]; dt_bias [nh * dk]; a = ssm_a [nh] (exp(A_log), stored by the converter); beta is the
// raw ssm_beta projection [nh]; state [nh, dv, dk] (row j of head h = column j of S); out [nh, dv].
//   g_i  = lower_bound * sigmoid(a_h * (f_i + dt_bias_i))         (log-decay, kda.gate_lower_bound < 0)
//   q, k = l2-normalised per head (vmmath::l2_inv, eps), q additionally * 1/sqrt(dk)
//   S    = S * exp(g) row-wise; d = (v - S^T k) * sigmoid(beta); S += k d^T; o = S^T q   (vmmath::kda_column)
// gdn_rollback_slot keeps GdnDesc's meaning so a KDA state can share the GDN snapshot ring.
struct KdaDesc { uint64_t q,k,v,f,dt_bias,a,beta,state,out; uint32_t nh,dk,dv; float lower_bound,eps; uint32_t gdn_rollback_slot; };
static_assert(sizeof(KdaDesc)==96 && offsetof(KdaDesc,nh)==72 && offsetof(KdaDesc,lower_bound)==84 &&
              offsetof(KdaDesc,gdn_rollback_slot)==92,"KDA descriptor ABI");
// IndexerScore: scores[b] = scale * sum_h w_h relu(q_h . keys[b]) (w == 0 -> 1) for b < blocks.
// IndexerTopK (one workgroup): sel bit b = 1 for the `keep` best complete blocks (score desc, index asc) and for the
//   tail block when `tail` is set; sel has ceil(blocks / 32) words.
// KPool: block `block`: mean of the `ratio` raw keys from token block*ratio, written to keys[block]; the RMS norm and
//   partial RoPE at position block*ratio are the following QkNormRopeKv op on that row (ptr4 = rot_dim).
// QkNormRopeKv: optional ptr4 = rotary dims (integer, 0 = whole head) for partial RoPE.
struct IndexerDesc {
    uint64_t q,keys,weights,scores,sel,raw_keys,norm_w,inv_freq;
    uint32_t heads,dim,blocks,keep,tail,ratio,block,rot_dim;
    float scale,eps;
};
static_assert(sizeof(IndexerDesc)==104 && offsetof(IndexerDesc,heads)==64 && offsetof(IndexerDesc,scale)==96,
              "indexer descriptor ABI");
// PleGate: ptr0 key [hc, d], ptr1 hidden [hc, d], ptr2 value [d], ptr3 norm weights [2, hc, d] (key then query),
//   ptr4 gated out [hc, d]; rows = hc, cols = d, eps.
// PleConv: ptr0 normalized [rows=channels], ptr1 w [channels, cols=K], ptr2 history [channels, (K-1)*dil] oldest
//   first (shifted), ptr3 gated [channels], ptr4 hidden in/out: hidden += gated + silu(conv); aux0 = dil.
// GemvIqPacked: ptr0 -> IqGemvDesc. y[r] = sum_k w[r][k] x[k] with w decoded from the VJ_IQ_PACKED planes of GGML
//   type `type` (16 IQ2_XXS, 18 IQ3_XXS, 20 IQ4_NL, 22 IQ2_S, 23 IQ4_XS, 42 Q2_0); any other type sets status.
struct IqGemvDesc { uint64_t scale_plane,sign_plane,index_plane,x,y; uint32_t rows,cols,type,reserved; };
static_assert(sizeof(IqGemvDesc)==56 && offsetof(IqGemvDesc,rows)==40,"IQ GEMV descriptor ABI");
// ArTile: ptr0 -> vegajet::vmar::ArTileDesc (ops/kernels/vj_vm_ar.hpp): tile-pipelined push-only AllReduce of an
//   FP32 partial over peer BAR mappings, reduced in card order; a timed-out peer sets status bit 1.
// KPoolGate (hy_v4_flash): ptr0 -> IndexerDesc (raw_keys = packed [value | gate] cache rows of 2*dim, keys, dim,
//   ratio = kpool, block), ptr1 = ape [kpool][dim]: keys[block] = per-channel softmax-weighted values of the pool's
//   members; the RMS norm + partial RoPE at block*kpool follow as a QkNormRopeKv op on that row.
// EngramRows / EngramGate / EngramDelta (hy_v4_flash): ptr0 -> EngramDesc. Rows: normed[col] = rms(rows[col]) *
//   lookup_norm[col] * valid[col]. Gate: gate[c] for c < hc from x[c] and key row c of kv + kv_b; gate[hc] = any.
//   Delta: x[c] += any * rms(value) * pre_gamma * (gate[c] + hc_scale[c]).
struct EngramDesc {
    uint64_t x,rows,valid,lookup_norm,normed,kv,kv_b,gate_w,hc_scale,pre_gamma,gate;
    uint32_t n_cols,head_dim,d,hc; float eps; uint32_t reserved[3];
};
static_assert(sizeof(EngramDesc)==120 && offsetof(EngramDesc,n_cols)==88 && offsetof(EngramDesc,eps)==104,
              "Engram descriptor ABI");
// Expert-indexed GEMV (Flag::ExpertIndexed) for GemvQ8Dp4a, GemvQ4A8, GemvQ4Dot8, GemvQ3Dot8 and GemvQ2Dot8:
// the op's ptr3 normally holds the FP32 activation scales, and with the flag set it holds a pointer to this
// descriptor instead (the scale plane moves to x_scales). ptr0/ptr1/ptr2/ptr4 keep their meaning: the bases of the
// weight plane, the row-scale (or per-64 metadata) plane, the activation plane and the output.
// Both strides are byte counts of one *whole expert slab* in their plane and are mandatory (0 sets status bit 0),
// because a slab's byte size is format dependent and a wrong default would read a neighbouring expert.
struct alignas(8) VjExpertGemvDesc {
    uint64_t ids;       // u32[k] expert ids, the MoeRouterTopK ptr1 output
    uint64_t x_scales;  // FP32 activation scales of expert 0: nb floats, or 2 * nb for the sub-4 float2 pair
    uint64_t w_stride;  // bytes per expert in the ptr0 plane (rows * row_bytes)
    uint64_t s_stride;  // bytes per expert in the ptr1 plane (rows * 2 * ceil(cols/32), or rows * 4 * cols/64)
    uint32_t k;         // experts in the selection; expert j writes y[j * rows + r]
    uint32_t experts;   // expert count of the tensor; ids[j] >= experts sets status bit 0 and skips j
    uint32_t reserved[2];
};
static_assert(sizeof(VjExpertGemvDesc)==48 && offsetof(VjExpertGemvDesc,k)==32 &&
              offsetof(VjExpertGemvDesc,experts)==36,"expert GEMV descriptor ABI");
// Expert-indexed GemvIqPacked: its planes all live in IqGemvDesc, so the selection and the three plane strides
// come from this descriptor at the op's ptr1, which GemvIqPacked leaves unused. Expert j reads slab ids[j] of each
// plane (plane + ids[j] * stride) and x at IqGemvDesc::x + j * x_stride (0 = shared, gate/up), writing y[j * rows].
struct alignas(8) VjExpertIqGemvDesc {
    uint64_t ids;
    uint64_t scale_stride;  // bytes per expert in the scale plane
    uint64_t sign_stride;   // bytes per expert in the sign plane
    uint64_t index_stride;  // bytes per expert in the index plane
    uint64_t x_stride;      // bytes per expert of the FP32 activation slice; 0 = shared by all k
    uint32_t k;
    uint32_t experts;
    uint32_t reserved[2];
};
static_assert(sizeof(VjExpertIqGemvDesc)==56 && offsetof(VjExpertIqGemvDesc,k)==40 &&
              offsetof(VjExpertIqGemvDesc,experts)==44,"expert IQ GEMV descriptor ABI");

// Distributed 8-byte (max_val, global_vocab_idx) ReduceArgmax descriptor (Opcode::ReduceArgmax).
// Each rank computes its local argmax over [row_offset, row_offset + rows), writes ArgmaxPair into peer_pair[c][me]
// with epoch fence, waits with bounded s_memrealtime() timeout, and reduces to global winner in *out_next (int32_t).
struct alignas(8) ArgmaxPair { float max_val; uint32_t global_vocab_idx; };
static_assert(sizeof(ArgmaxPair)==8 && alignof(ArgmaxPair)==8,"ArgmaxPair 8-byte wire ABI");
struct alignas(16) ArgmaxDesc {
    uint64_t logits;        // local FP32 logits [rows]
    uint64_t peer_pair[4];  // per-rank BAR0 mailbox [2][n] of ArgmaxPair (bank = epoch & 1)
    uint64_t peer_flag[4];  // per-rank BAR0 flag [n] (u32 epoch)
    uint64_t out_next;      // int32_t* destination (IoBlock::next)
    uint32_t rows;          // local vocab slice rows
    uint32_t row_offset;    // global vocab offset of row 0 on this rank
    uint32_t me, n, epoch, reserved;
};
static_assert(sizeof(ArgmaxDesc)==104 || sizeof(ArgmaxDesc)==112,"ArgmaxDesc size");
static_assert(offsetof(ArgmaxDesc,rows)==80 && offsetof(ArgmaxDesc,row_offset)==84 &&
              offsetof(ArgmaxDesc,epoch)==96,"ArgmaxDesc field offsets");
static_assert(std::is_standard_layout<ArgmaxDesc>::value && std::is_trivially_copyable<ArgmaxDesc>::value,
              "ArgmaxDesc must be standard layout & trivially copyable");

// ---- batch / Split-K / differential-tree extension (Flag::TreeBatch) -----------------------------------------------
//
// GdnDelta reads this at the op's ptr1, a slot the straight-line GDN path has never used (it reads ptr0 -> GdnDesc
// only), so every existing descriptor keeps its exact size and field offsets and an M == 1 launch is byte-identical
// to today's. Nothing here is model specific: all seven fields are filled from the launch geometry by the binder.
//
// The GDN tree verify is bounded by kMaxTreeTokens rather than kMaxBatchTokens on purpose: the VM GEMM/GEMV kernels
// hold the verify batch in register arrays sized for 8 tokens, so widening kMaxBatchTokens would drop tokens 8..15
// silently. The tree kernels (ops/kernels/vj_vm_spec_ops.hip) build their own M <= 16 arrays, hence their own bound.
constexpr uint32_t kMaxTreeTokens = 16u;

// tree_pa: int32_t pa[M], pa[m] in [0, m-1] (0 = root), a topological parent in DFS pre-order.
// gdn_tape: the FP32 commit tape, one record per node: (k, v, u_tilde, alpha, beta, ell). It is FP32 and must never
//   be narrowed to FP16: Mode B replays it to reproduce the chain at 0 ULP, and a narrowed tape breaks rollback.
// Modes: 0 = Mode B (chronological register replay over the accepted path, bit-exact chain), 1 = Mode A (single-pass
//   low-rank differential commit). commit_node_a == 0 is a 0-byte no-op (nothing accepted, no state written).
struct alignas(8) VjVmTreeDesc {
    uint64_t tree_pa_ptr;        // const int32_t pa[M]; 0 when commit_node_a == 0 (no path to re-enter)
    uint64_t gdn_tape_ptr;       // FP32 commit tape base; 0 outside Mode B
    uint32_t batch_tokens;       // M in [1, kMaxTreeTokens]; must equal VjVmLaunchDesc::batch_tokens
    uint32_t split_k_parts;      // S_K in [1, 8]; 1 = standard row-parallel (no Split-K), the default
    uint32_t row_global_offset;  // v_r^lo: this rank's first output row, for the Tropical Argmax tie-break/head offset
    uint32_t commit_node_a;      // accepted node a in [0, M]; 0 = reject everything, write nothing
    uint32_t commit_mode;        // 0 = Mode B (bit-exact chain replay), 1 = Mode A (differential tree commit)
    uint32_t reserved;           // 0; keeps the struct 8-byte clean for a future widening
};
static_assert(sizeof(VjVmTreeDesc)==40 && alignof(VjVmTreeDesc)==8,"GDN tree descriptor ABI");
static_assert(offsetof(VjVmTreeDesc,batch_tokens)==16 && offsetof(VjVmTreeDesc,split_k_parts)==20 &&
              offsetof(VjVmTreeDesc,row_global_offset)==24 && offsetof(VjVmTreeDesc,commit_node_a)==28 &&
              offsetof(VjVmTreeDesc,commit_mode)==32,"GDN tree descriptor field offsets");
static_assert(std::is_standard_layout<VjVmTreeDesc>::value && std::is_trivially_copyable<VjVmTreeDesc>::value,
              "GDN tree descriptor must be standard layout & trivially copyable");
// A tree batch that the engine cannot legally describe is a descriptor bug, not a slow path: M == 0 would mean an
// empty verify and S_K == 0 or > 8 a Split-K the reduction tree does not have.
constexpr bool tree_desc_ok(const VjVmTreeDesc& t) {
    return t.batch_tokens >= 1u && t.batch_tokens <= kMaxTreeTokens && t.split_k_parts <= 8u &&
           t.commit_node_a <= t.batch_tokens && t.commit_mode <= 1u;
}
} // namespace vegajet::vm

// RmsF32: rows vectors of cols FP32. ptr0=input, ptr1=norm[cols], ptr2=output.
