// SPDX-License-Identifier: AGPL-3.0-only
// Annotated token-plan lowering for the independent-hyper-connection MLA family (hy_v4_flash: Hy4-flash).
// Selected by metadata, never by name: hc_streams > 1 with no low-rank gate (hc_rank == 0) and MLA token mixers.
// Reference graph: llama.cpp src/models/hy-v4-flash.cpp (the op-by-op spec: docs/specs/HY4_DECODE.md).
//
// Value names (layer-local unless '$' / '!'):
//   $hc            the hc x d stream tensor (host writes the embedding into every stream before the first launch)
//   an/anq,ans     flat-normed streams + Q8;  amx  the 2 hc mixes;  ac  the pre-mixed block input [d]
//   ar/arq,ars     attn_norm(ac) + Q8;  qr -> qrn/qq,qs  q LoRA (+ q_a_norm);  kvl [kv_lora]  kpe [rope]  gt gate
//   qn [H, nope]   qp [H, rope]   qa [H, kv_lora] absorbed;  o [H, v]  og gated;  mo -> mon post_attention_norm
//   fn/fnq,fns fmx fc fr/frq,frs   the FFN site, same as the attention site
//   dense: dg du dq,ds fo;  latent MoE: lg ids,wt u eg eu ea ed lm lmq,lms mu xg xu xq,xs sd fo;  fon post_ffw_norm
//   Engram (table layers): en enq,ens ekv egt
//   head: hn hnq,hns hmx hcur hr hq,hs !logits
// Roles with a row range ("attn_q_b.weight@a:b") bind rows [a, b) of the loaded image; the engine reorders
// attn_q_b to [all heads' nope | all heads' rope] and de-interleaves the rope rows of attn_q_b / attn_kv_a_mqa when
// the blueprint's rotary pairs are adjacent (Dims::rope_interleaved), so every RoPE is split-half and every
// slice is contiguous.
// Context bound: the kpool indexer keeps min(n_pool, top_k / kpool - tail) complete pools plus the token's own, so
// up to (top_k / kpool - tail + 1) * kpool - 1 tokens every cell is selected and the full-attention layers attend
// to all cells exactly; the plan carries that bound (TokenPlan::max_ctx) instead of the indexer launches.
#pragma once

#include "core/vm_layer_program.hpp"
#include "models/model_blueprints.hpp"

namespace vegajet::vmplan {

bool is_ihc_mla_family(const blueprint::Description& d);
TokenPlan lower_hy4(const blueprint::Description& d, quant::NativeFormat expert_fmt, uint32_t tp);

// "name@a:b" -> name, rows [a, b); false (and name unchanged) without a range.
bool role_rows(const std::string& role, std::string* name, uint64_t* begin, uint64_t* end);

}  // namespace vegajet::vmplan
