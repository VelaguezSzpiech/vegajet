// SPDX-License-Identifier: AGPL-3.0-only
// qwen4exp token-plan lowering (Qwen4-35B-A3B, Qwen3.8-Flash-Next): the fully annotated per-token program for the
// gated hyper-connection family, mirroring models/qwen4exp/qwen4exp_ref.cpp (itself llama.cpp src/models/qwen4exp.cpp)
// op for op. build_token_plan() hands any description with gated hyper-connections (hc_streams > 1, hc_rank > 0) to
// lower_qwen4exp().
//
// TP policy (parity first): the token mixer (GDN / gated GQA), the hyper-connection mixers, PLE and the head are
// REPLICATED on every rank (TokenPlan::replicated_roles, replicate_mixer; no AllReduce after the mixer); the routed
// experts and the shared expert are FF-row split and reduced by one ArTile after the shared-expert combine. Per-head
// multi-range GDN splits (352/320/352) are a later throughput step and must reproduce this plan's numbers.
//
// Context: attention is dense causal (the QSA indexer is not lowered). That is exact while the context holds at most
// indexer.top_k tokens (n_top >= n_pool in the reference), so TokenPlan::max_ctx = idx_top_k and the engine refuses
// a longer context instead of silently diverging.
//
// Token boundary (TokenPlan::host_writes): the host writes
//   $hc  [hc * d]   hc identical copies of the FP32 embedding row;
//   $pe  [ngram_lookups * ple_dim]  the decoded PLE n-gram rows of this token (ple_rows below), only when a PLE
//        layer exists.
// GDN conv / recurrent state, the KV cache and the PLE history are per-sequence state, not dataflow values.
//
// Verified kernel slot facts (ops/kernels/vj_vm_desc.hpp, core/vm_interp_qwen4exp.cpp):
//   GEMV:        ptr0 weight, ptr1 weight scales, ptr2 activation, ptr3 activation scales, ptr4 output. Expert
//                indexed: ptr3 addresses VjExpertGemvDesc.
//   HcNorm:      ptr0 input, ptr1 gamma, ptr2 output; rows streams, cols d_model.
//   HcActScale:  ptr0 input, ptr1 output; cols elements, aux0 = hc (silu(x / hc)).
//   HcReduce:    ptr0 normalized streams, ptr1 gate, ptr2 output; rows streams, cols d_model (gated mean).
//   HcPost:      ptr0 streams in/out, ptr1 block output, ptr2 injection; rows streams, cols d_model.
//   GdnConv:     ptr0 input, ptr1 conv weight, ptr2 history in/out, ptr3 output; rows channels, cols conv width.
//   GdnDelta:    ptr0 GdnDesc (conv, alpha, beta, dt_bias, a, state, out, nk, nv, dk, dv, eps).
//   PleGate:     ptr0 key, ptr1 streams, ptr2 value, ptr3 norm weights [key | query], ptr4 output; rows streams,
//                cols d_model.
//   PleConv:     ptr0 normalized input, ptr1 weights, ptr2 history in/out, ptr3 gated value, ptr4 streams in/out;
//                rows channels (streams * d_model), cols kernel width, aux0 dilation.
//
// Value names (layer-local unless '$'); every op's io is "writes<reads" (core/vm_dataflow.hpp). <s> is the HC site
// prefix: 'a' (attention), 'f' (FFN), 'h' (head).
//   HC pre:  HcNorm <s>n<$hc (hc_<site>_norm) ; QuantizeF32 <s>q,<s>s<<s>n ;
//            GEMV <s>li<<s>q,<s>s (hc_<site>_down_inject [rank + hc], fused layout) or
//            GEMV <s>li<.. (hc_<site>_down [rank]) + GEMV <s>inj<.. (hc_<site>_inject [hc]) (split layout) ;
//            HcActScale <s>la<<s>li (cols hc_rank) ; QuantizeF32 <s>lq,<s>ls<<s>la ;
//            GEMV <s>g<<s>lq,<s>ls (hc_<site>_up [hc * d]) ; HcReduce <s>cur<<s>n,<s>g ;
//            QuantizeF32 <s>cq,<s>cs<<s>cur.
//   HC post: HcPost $hc<<out>,<s>li|<s>inj,$hc. ptr2 is the RAW inject projection (<s>li + 4 * hc_rank in the fused
//            layout): hc_post_weight_gated applies the 1/hc itself, so it is never pre-scaled.
//   PLE (table layer, ahead of the attention HC pre; GDN kernel): QuantizeF32 pq,ps<$pe ; GEMV pk<pq,ps (ple_key) ;
//            GEMV pv<pq,ps (ple_value) ; PleGate pg<pk,$hc,pv ; HcNorm pn<pg (ple_norm_conv) ; PleConv $hc<pn,pg,$hc.
//   GDN:     GEMV qkvz<acq,acs (attn_qkv_gate) + GEMV ba<acq,acs (ssm_beta_alpha) (fused) or GEMV qkvz (attn_qkv) +
//            GEMV z (attn_gate) + GEMV al (ssm_alpha) + GEMV be (ssm_beta) (split) ; GdnConv cv<qkvz ;
//            GdnDelta go<cv,ba|al,be ; GatedNorm gn<go,qkvz|z (rows v_heads, cols v_dim, ssm_norm, sigmoid gate;
//            fused z = qkvz + 4 * conv channels) ; QuantizeF32 oq,os<gn ; GEMV mo<oq,os (ssm_out).
//   GQA:     GEMV qg<acq,acs (attn_q, de-interleaved: [all q | all gate]) ; GEMV k<.. ; GEMV v<.. ;
//            QkNormRopeKv qg<qg (rows n_q_heads) ; QkNormRopeKv k<k ; PagedKvStore <k,v ; FlashDecodeGqa o<qg ;
//            GatedNorm(GateOnly) ao<o,qg (z = qg + 4 * n_q_heads * head_dim) ; QuantizeF32 oq,os<ao ;
//            GEMV mo<oq,os (attn_output).
//   FFN:     HC pre f closes the mixer launch (block A). Aux launch: GemvF32 lg<fcur (ffn_gate_inp). Aux launch: GemvF32 sgl<fcur
//            (ffn_gate_inp_shexp, one row). Ffn launch: MoeRouterTopK ids,wt<lg ; MoeRouterTopK !sid,sw<sgl
//            (role kSharedGateRole) ; routed + shared gate/up GEMVs ; ActMulQ8 x2 ; down GEMVs ;
//            MoeExpertCombine fr<ed,wt ; MoeExpertCombine fo<sd,sw,fr (k = 1: fr + sw * sd) ;
//            ArTile fo<fo (tp > 1) ; HcPost $hc<fo,fli|finj,$hc.
//   Head:    HC pre h (down only, no inject) ; GEMV !logits<hcq,hcs (output | token_embd).
#pragma once

#include "core/vm_layer_program.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::vmplan {

// The MoeRouterTopK role marking the shared-expert gate: one expert, sigmoid, k = 1, no bias, scale 1.
inline constexpr const char* kSharedGateRole = "#shared_gate";
// The attention q projection role whose rows the engine de-interleaves at upload ([q_h | gate_h] per head ->
// [q_0 .. q_{n-1} | gate_0 .. gate_{n-1}]) when the layer packs the output gate into attn_q.
inline constexpr const char* kGatedQRole = "attn_q.weight";

// True for the gated hyper-connection family this lowering owns (hc_streams > 1 and hc_rank > 0).
bool is_qwen4exp_family(const blueprint::Description& d);

// The annotated plan described above. Unsupported shapes (a PLE table on a non-GDN layer, an unknown HC layout) are
// listed in TokenPlan::missing, never guessed.
TokenPlan lower_qwen4exp(const blueprint::Description& d, quant::NativeFormat expert_fmt, uint32_t tp);

// ---- PLE n-gram rows (host side of build_inp_ple; reference refops::ple_context / ple_rows) ----------------------
struct PleHash {
    uint32_t n_gram = 0;            // ple.ngram_size
    uint32_t heads_per_gram = 0;    // ple.heads_per_ngram
    int64_t eos = -1;               // ple.eos_token_id
    std::vector<uint64_t> mult;     // ple.layer_multipliers [n_gram]
    std::vector<uint32_t> offsets;  // ple.head_offsets [(n_gram - 1) * heads_per_gram]
    std::vector<uint32_t> vocab;    // ple.head_vocab_sizes [same]
    bool valid() const;
};
// Table rows for the token at position `pos` of `toks` (toks[pos] is the token itself, earlier entries its history).
// rows gets (n_gram - 1) * heads_per_gram entries. An EOS or a missing predecessor cuts the context.
bool ple_rows(const PleHash& h, const int32_t* toks, int64_t pos, std::vector<int32_t>* rows);

}  // namespace vegajet::vmplan
