// SPDX-License-Identifier: AGPL-3.0-only
// Annotated token-plan lowering for the KDA + MLA hybrid family (bailingmoe3: Ling-3.2 Air / Flash). Selected by
// metadata, never by name: at least one Kimi-delta-attention layer, every token mixer KDA or MLA, plain residual
// stream (hc_streams <= 1). Reference graph: llama.cpp src/models/bailingmoe3.cpp (graph, graph_mtp) with
// delta-net-base.cpp (build_delta_net_autoregressive, KDA form g [S_k, H]) and llama-graph.cpp build_moe_ffn /
// build_ffn.
//
// Residual dataflow: the plain pre-norm block of the generic plan. The host writes $x (FP32 embedding row) and
// $res (zeros) before the first launch; every ArResRmsQ8 folds the previous block output into $res and normalises
// it; every block writes its output to $x.
//
// TP policy: the KDA layers are HEAD-SHARDED when their heads cover the ranks (vmsplit::gdn_heads; Ling-3.2-Air 32
// heads -> 11 / 11 / 10 at TP=3): q / k / v / f_a / g_a / beta rows, conv taps, dt_bias and ssm_a of this rank's
// heads, the state and conv ring of those heads only, attn_output K columns of those heads + one ArTile. The MLA
// layers (and the nextn block) stay whole on every rank (TokenPlan::replicated_layers), as do every norm, the router,
// exp_probs_b and ssm_norm (replicated_roles). The dense FFN, the routed experts and the shared expert are FF-row
// split and reduced by one ArTile after the combine. VEGAJET_REPLICATE_MIXER=1 (or a KDA geometry the kernel lacks)
// replicates the whole mixer instead (replicate_mixer).
//
// Per layer (value names are layer-local unless '$' / '!'):
//   KDA, three launches:
//     vj_vm_gdn_block: ArResRmsQ8 nq,ns,$res<$x,$res (attn_norm)
//       GEMV q / k / v (attn_q / attn_k / attn_v), fa (ssm_f_a), ga (ssm_g_a), be (ssm_beta)   <nq,ns
//     Kernel::Kda, ONE standalone dispatch of vj_kda_recur_chunk_kernel (vj_vm_kda.hsaco, KdaArgs 152 B,
//       grid = local heads x 1024 work-items, wg 1024; packed by core/vm_ling_dispatch.cpp):
//       GdnConv cq<q (ssm_conv1d_q), ck<k (ssm_conv1d_k), cv<v (ssm_conv1d_v)    silu(causal conv), own history each
//       KdaDelta ko<cq,ck,cv,fa,be   (role ssm_dt.bias; ssm_a of the same layer beside it):
//                l2-norm q / k per head, safe gate g = lower_bound * sigmoid(ssm_a * (fa + dt_bias)), the delta rule
//       GatedNorm gn<ko,ga (ssm_norm; sigmoid gate: rms(o) * w * sigmoid(ga), rows heads, cols head dim)
//       (cq / ck / cv / ko never leave the kernel; the engine binds q, k, v, fa, be, ga and gn)
//     vj_vm_gdn_block: QuantizeF32 oq,os<gn ; GEMV $x<oq,os (attn_output) ; tp > 1 (sharded): ArTile $x<$x
//   MLA (vj_vm_mla_block), absorbed; q-LoRA only when attention.q_lora_rank is set:
//     ArResRmsQ8 nq,ns,$res<$x,$res (attn_norm)
//     GEMV qn (attn_q rows [0, H*nope)), qp (attn_q rows [H*nope, H*(nope+rope))), kvl / kpe (attn_kv_a_mqa rows
//          [0, kv_lora) / [kv_lora, kv_lora+rope)), gt (attn_gate [d, H])                              <nq,ns
//     RmsF32 kvn<kvl (attn_kv_a_norm) ; QkNormRopeKv kpe<kpe (SkipRms)
//     QkNormRopeKv qp<qp (SkipRms) ; MlaAbsorb qa<qn (attn_k_b)
//     PagedKvStore <kvn,kpe ; LatentAttention o<qa,qp (attn_v_b, scale 1/sqrt(nope + rope))
//     GatedNorm oq,os<o,gt  flags GateOnly | GateRowBroadcast (one sigmoid gate per head, fused Q8)
//     GEMV $x<oq,os (attn_output)
//     Binding contract (as hy_v4's attn_q_b): attn_q (or attn_q_b) is reordered at upload from per-head
//     [nope | rope] rows to [all heads' nope | all heads' rope], and the rope rows of attn_q / attn_kv_a_mqa are
//     de-interleaved (Dims::rope_interleaved: llama.cpp LLAMA_ROPE_TYPE_NORM), so every slice is contiguous.
//   FFN, dense (leading_dense_block_count layers; vj_vm_ffn_block):
//     ArResRmsQ8 fn,fs,$res<$x,$res (ffn_norm) ; GEMV fg / fu <fn,fs ; ActMulQ8 aq,as<fg,fu ; GEMV $x<aq,as
//     (ActMulQ8 carries SiluClampPost with role shexp_swiglu_limit where swiglu_clamp_shexp[L] > 0: llama.cpp
//     build_ffn reads the shared-expert clamp array for every SwiGLU FFN)
//   FFN, MoE:
//     FfnIq / Ffn: ArResRmsQ8 fn,fs,$res<$x,$res (ffn_norm) ; RmsF32 fr<$res ; shared gate / up GEMVs ;
//       GemvF32 lg<fr ; ActMulQ8 sq,ss<sg,su (+ SiluClampPost, shexp_swiglu_limit) ; shared down sd
//     Kernel::LingRouter (group-limited routing): vj_ling_group_router_top8_kernel (RouterArgs 48 B, grid M x 512,
//       wg 512): MoeRouterTopK ids,wt<lg  role exp_probs_b.bias, flag GroupLimitedRouter (512 / 8 groups / 4 kept /
//       top-8, sigmoid, norm_w, expert_weights_scale). Without groups the router stays in the FFN launch.
//     Routed experts, VJ_IQ_PACKED (the GGUF K-quant / Q8_0 / Q4_0 blocks in place): Kernel::LingKq dispatches of
//       vj_ling_kq_moe.hsaco. Default (VJ_LING_KQ_FUSED unset or != "0"), two per layer: gu (vj_ling_kq_gu_q8_<gate><up>,
//       112 B, grid (rows / 32 x 256, top_k), wg 256) eg,eu<fn,fs,ids + ActMulQ8 eq,es<eg,eu (+ SiluClampPost,
//       expert_swiglu_limit; the int8 requant runs in the gu epilogue, no FP32 em round trip); dn
//       (vj_ling_kq_down_<type>, 80 B, grid (d_model / 32 x 256, top_k), wg 256) ed<eq,es,ids.
//       VJ_LING_KQ_FUSED=0 (A/B reference), three per layer: gu (vj_ling_kq_gu_<gate><up>, 104 B, grid
//       (rows / 8 x 64, top_k), wg 64) eg,eu<fn,fs,ids + ActMulF32 em<eg,eu; rq (vj_ling_kq_requant, 40 B) eq,es<em; dn.
//       Any other expert format: gate / up / ActMulQ8 / down inside the combine launch.
//     Ffn: MoeExpertCombine $x<ed,wt,sd ; tp > 1: ArTile $x<$x
//   MLA layers have no ArTile after their output projection (whole on every rank).
//   Head (vj_vm_attn_block): ArResRmsQ8 hn,hs,$res<$x,$res (/output_norm) ; GEMV !logits<hn,hs ; ReduceArgmax.
//
// VM surface (ops/kernels/vj_vm_desc.hpp; reference math in vj_vm_math.hpp / vj_vm_router.hpp): KdaDelta runs only in
// Kernel::Kda, GroupLimitedRouter only in Kernel::LingRouter, GateRowBroadcast in vj_vm_mla_block (GatedNorm GateOnly:
// element c reads gate c / cols), SiluClampPost in vj_vm_ffn_block / vj_vm_ffn_iq_block (ActMulQ8) and Kernel::LingKq
// (gu). flag_implemented() / kernel_runs() report any other placement in TokenPlan::missing. Standalone launches run
// on the M = 1 token path only: the batched prefill / verify translations, the straight-line rewrite and r0.mtp's
// mtp_run have no entry for them (vm_engine.cpp has_standalone()), so prefill and verify are serial M = 1 tokens.
//
// Context: every attention layer is dense causal MLA and KDA is a recurrence, so the plan has no context bound.
#pragma once

#include "core/vm_layer_program.hpp"
#include "models/model_blueprints.hpp"

namespace vegajet::vmplan {

// The ActMulQ8 / ActMulF32 roles that carry a clamp limit (op.eps) per layer. The routed one is the name hy_v4 uses.
inline constexpr const char* kExpertClampRole = "expert_swiglu_limit";
inline constexpr const char* kSharedClampRole = "shexp_swiglu_limit";

// True for the KDA + MLA hybrid this lowering owns.
bool is_kda_mla_family(const blueprint::Description& d);

// The annotated main-stack decode plan described above (M = 1).
TokenPlan lower_bailingmoe3(const blueprint::Description& d, quant::NativeFormat expert_fmt, uint32_t tp);

// The nextn (MTP) draft step, llama.cpp graph_mtp, for block n_layers (the first nextn block). Host writes $x and
// $res (the default): $x = eh_proj(concat(enorm(e), hnorm(h_nextn))) is produced ahead of the plan by r0.mtp's fuse +
// eh_proj GEMV, exactly as for the other embedded-MTP families, so the block starts at attn_norm.
// Launch 1 (vj_vm_mla_block): ArResRmsQ8 + the MLA block above. Then the MoE FFN above (with its router / expert
// launches). Last: ArResRmsQ8 hn,hs,$res<$x,$res (layer_output_norm, llama.cpp shared_head_norm), GEMV
// !logits<hn,hs (/output.weight), ReduceArgmax. r0.mtp builds the same block from a one-layer MLA clone of the
// description (vm_engine.cpp) and refuses it by name while it holds standalone dispatches.
// A description without a nextn block returns an empty plan whose missing list says so.
TokenPlan lower_bailingmoe3_mtp(const blueprint::Description& d, quant::NativeFormat expert_fmt, uint32_t tp);

}  // namespace vegajet::vmplan
