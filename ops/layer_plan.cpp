// SPDX-License-Identifier: AGPL-3.0-only
// Model-agnostic: this file must not contain model dimensions. tests/test_opgraph_multi_arch.cpp scans it and fails
// on any integer literal above 2.
#include "ops/layer_plan.hpp"

#include "core/launch_planner.hpp"
#include "core/sharder.hpp"

#include <algorithm>
#include <climits>
#include <cmath>

namespace vegajet::ops {

namespace {

std::string tname(int32_t layer, const char* what) {
    return layer < 0 ? std::string(what) : "blk." + std::to_string(layer) + "." + what;
}

bool fail(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

class Emitter {
public:
    Emitter(const ModelDesc& m, const TpDesc& tp, const StepDesc& s, StepPlan& p) : m_(m), tp_(tp), s_(s), p_(p) {}

    void op(OpKind k, int32_t layer, uint32_t gpu, uint32_t n, uint32_t kdim, uint32_t split, uint32_t aux,
            std::string tensor, bool barrier = true) {
        if (n == 0) return;  // this rank owns no rows / heads / experts for this op
        OpDesc d;
        d.kind = k;
        d.layer = layer;
        d.gpu = gpu;
        d.m = s_.m;
        d.n = n;
        d.k = kdim;
        d.split_k = std::max<uint32_t>(1, split);
        d.aux = aux;
        d.tensor = std::move(tensor);
        p_.ops.push_back({d, barrier});
    }

    void proj(int32_t layer, uint32_t gpu, uint32_t n, uint32_t kdim, quant::NativeFormat f, const char* what,
              bool barrier = true) {
        if (n == 0 || kdim == 0) return;
        const uint32_t split = s_.prefill ? 1u : planner::plan_gemv_launch(n, kdim, tp_.n_cu[gpu]).split_k;
        op(projection_kind(f, s_.prefill), layer, gpu, n, kdim, split, static_cast<uint32_t>(f), tname(layer, what),
           barrier);
    }

    void all_reduce(int32_t layer, uint32_t n, uint32_t aux) {
        const uint32_t g = tp_.n_gpus();
        if (g < 2) return;  // N == 1: nothing to reduce
        op(OpKind::AllReduce, layer, (1u << g) - 1u, n, 0, 1, aux, "");
    }

    void norm(int32_t layer, uint32_t gpu, const char* what) {
        op(OpKind::RmsNorm, layer, gpu, m_.d_model, m_.d_model, 1, 0, tname(layer, what));
    }

    void gqa(int32_t L) {
        const auto& a = m_.attn;
        const uint32_t D = m_.d_model;
        const auto plan = shard::plan_attention(a.n_q_heads, a.n_kv_heads, tp_.bw_gbs);
        if (plan.mode == shard::AttnShardMode::SequenceSharded) {
            const auto q_split = shard::apportion(a.n_q_heads, tp_.bw_gbs);
            for (uint32_t g = 0; g < tp_.n_gpus(); ++g) {
                norm(L, g, "attn_norm");
                const auto& sh = plan.gpus[g];
                const uint32_t ctx_g =
                    static_cast<uint32_t>(std::ceil(static_cast<double>(s_.ctx_tokens) * sh.seq_fraction));
                proj(L, g, (a.n_q_heads + 2u * a.n_kv_heads) * a.head_dim, D, m_.fmt_dense, "attn_qkv");
                op(OpKind::RopeYarn, L, g, (a.n_q_heads + a.n_kv_heads) * a.head_dim, a.head_dim, 1, a.n_kv_heads, "");
                op(OpKind::KvAppend, L, g, 2u * a.n_kv_heads * a.head_dim, a.head_dim, 1, a.n_kv_heads, "");
                flash(L, g, a.n_q_heads, a.n_kv_heads, ctx_g);
            }
            all_reduce(L, a.n_q_heads * a.head_dim, kArFlashMerge);
            for (uint32_t g = 0; g < tp_.n_gpus(); ++g)
                proj(L, g, D, static_cast<uint32_t>(q_split[g]) * a.head_dim, m_.fmt_dense, "attn_output");
        } else {
            for (uint32_t g = 0; g < tp_.n_gpus(); ++g) {
                norm(L, g, "attn_norm");
                const auto& sh = plan.gpus[g];
                const uint32_t q = static_cast<uint32_t>(sh.q_heads.size());
                const uint32_t kv = static_cast<uint32_t>(sh.kv_heads.size());
                if (q == 0) continue;
                proj(L, g, (q + 2u * kv) * a.head_dim, D, m_.fmt_dense, "attn_qkv");
                op(OpKind::RopeYarn, L, g, (q + kv) * a.head_dim, a.head_dim, 1, kv, "");
                op(OpKind::KvAppend, L, g, 2u * kv * a.head_dim, a.head_dim, 1, kv, "");
                flash(L, g, q, kv, s_.ctx_tokens);
                proj(L, g, D, q * a.head_dim, m_.fmt_dense, "attn_output");
            }
        }
        all_reduce(L, D, kArSumHidden);
    }

    void flash(int32_t L, uint32_t g, uint32_t q, uint32_t kv, uint32_t ctx) {
        const uint32_t n = q * m_.attn.head_dim;
        if (s_.prefill) {
            op(OpKind::FlashPrefill, L, g, n, ctx, 1, kv, "");
        } else {
            const auto kvp = planner::plan_split_kv(q, ctx, tp_.n_cu[g]);
            op(OpKind::FlashDecodeWave64, L, g, n, ctx, kvp.chunks, kv, "");
        }
    }

    void gdn(int32_t L) {
        const auto& d = m_.gdn;
        const uint32_t D = m_.d_model;
        const auto sh = shard::plan_gdn(d.n_k_groups, d.n_v_heads, tp_.bw_gbs);
        for (uint32_t g = 0; g < tp_.n_gpus(); ++g) {
            norm(L, g, "attn_norm");
            const uint32_t kg = static_cast<uint32_t>(sh[g].k_groups.size());
            const uint32_t vh = static_cast<uint32_t>(sh[g].v_heads.size());
            if (vh == 0) continue;
            // q, k per key group; v, z per value head; a, b scalars per value head.
            proj(L, g, 2u * kg * d.head_k_dim + 2u * vh * d.head_v_dim + 2u * vh, D, m_.fmt_dense, "ssm_in");
            op(OpKind::GdnConv1d, L, g, 2u * kg * d.head_k_dim + vh * d.head_v_dim, d.conv_kernel, 1, d.conv_kernel,
               tname(L, "ssm_conv1d"));
            op(s_.prefill ? OpKind::GdnChunkWy : OpKind::GdnRecurrentStep, L, g, vh * d.head_v_dim, d.head_k_dim, 1, vh,
               "");
            proj(L, g, D, vh * d.head_v_dim, m_.fmt_dense, "ssm_out");
        }
        all_reduce(L, D, kArSumHidden);
    }

    // Per-layer latent geometry. A hybrid stack carries these per layer; a uniform one leaves the vectors
    // empty and every layer reads the model-wide dims.
    uint32_t kv_lora_of(uint32_t L) const {
        return m_.attn_kv_lora.empty() || L >= m_.attn_kv_lora.size() ? m_.attn.kv_lora : m_.attn_kv_lora[L];
    }
    uint32_t compress_of(uint32_t L) const {
        return m_.attn_compress_ratio.empty() || L >= m_.attn_compress_ratio.size() ? m_.attn.compress_ratio
                                                                                  : m_.attn_compress_ratio[L];
    }

    // Hyper-connection mix in front of the mixer (`stage` 0) or in front of the FFN (`stage` 1). The op moves
    // data between residual streams, so it is emitted once per rank and costs no projection.
    void hc(int32_t L, uint32_t stage) {
        if (!m_.hc.streams) return;
        if (!m_.hc_mask.empty() && L >= 0 && static_cast<size_t>(L) < m_.hc_mask.size() && !m_.hc_mask[L]) return;
        const char* what = stage ? "mlp_hyper_connection" : "self_attention_hyper_connection";
        for (uint32_t g = 0; g < tp_.n_gpus(); ++g) op(OpKind::HcMix, L, g, m_.d_model, m_.hc.streams, 1, stage, tname(L, what));
    }

    // A latent attention block: the query side runs through its bottleneck, K/V through a latent of
    // `kv_lora` + `qk_rope`, and attention reads that latent. `compressed` selects a block whose cache holds
    // one entry per `compress_of(L)` tokens instead of one per token.
    void latent_attn(int32_t L, bool compressed) {
        const auto& a = m_.attn;
        const uint32_t D = m_.d_model;
        const uint32_t lora = kv_lora_of(L);
        const uint32_t ratio = compressed ? compress_of(L) : 0;
        const uint32_t qdim = a.n_q_heads * (a.qk_nope + a.qk_rope);
        const uint32_t kvdim = a.n_q_heads * (a.qk_nope + a.v_head_dim);
        const uint32_t qsrc = a.q_lora ? a.q_lora : D;
        for (uint32_t g = 0; g < tp_.n_gpus(); ++g) {
            norm(L, g, "attn_norm");
            if (a.q_lora) proj(L, g, a.q_lora, D, m_.fmt_dense, "attn_q_a");
            proj(L, g, qdim, qsrc, m_.fmt_dense, "attn_q_b");
            proj(L, g, lora + a.qk_rope, qsrc, m_.fmt_dense, "attn_kv_a");
            proj(L, g, kvdim, lora, m_.fmt_dense, "attn_kv_b");
            if (ratio)
                op(OpKind::HcaCompress, L, g, kvdim, ratio, 1, ratio, tname(L, "attn_compress"));
            // The cache holds one entry per `ratio` tokens, so the attention reduction is `ratio` times shorter.
            const uint32_t ctx = ratio ? std::max<uint32_t>(1, s_.ctx_tokens / ratio) : s_.ctx_tokens;
            const uint32_t aux = a.index_topk ? a.index_topk : ratio;
            op(OpKind::FlashLatent, L, g, a.n_q_heads * a.v_head_dim, ctx, 1, aux, "");
            // Grouped output projections write the residual stream directly; the group count rides in aux.
            op(projection_kind(m_.fmt_dense, s_.prefill), L, g, D, a.n_q_heads * a.v_head_dim,
               s_.prefill ? 1u : planner::plan_gemv_launch(D, a.n_q_heads * a.v_head_dim, tp_.n_cu[g]).split_k,
               a.o_groups, tname(L, a.o_groups ? "attn_o_group" : "attn_output"));
        }
        all_reduce(L, D, kArSumHidden);
    }

    void dense_ffn(int32_t L) {
        const uint32_t D = m_.d_model;
        const auto r = shard::split_rows(m_.dense_ff, tp_.bw_gbs);
        for (uint32_t g = 0; g < tp_.n_gpus(); ++g) {
            norm(L, g, "ffn_norm");
            const uint32_t ff = static_cast<uint32_t>(r[g].size());
            proj(L, g, 2u * ff, D, m_.fmt_dense, "ffn_gate_up");
            op(OpKind::SwiGlu, L, g, ff, 2u * ff, 1, 0, "");
            proj(L, g, D, ff, m_.fmt_dense, "ffn_down");
        }
        all_reduce(L, D, kArSumHidden);
    }

    void moe_ffn(int32_t L) {
        const auto& e = m_.moe;
        const uint32_t D = m_.d_model;
        const auto shared = shard::split_rows(e.shared_ff, tp_.bw_gbs);
        const auto ff_split = shard::split_rows(e.expert_ff, tp_.bw_gbs);
        const auto ex_split = shard::split_experts(e.n_experts, tp_.bw_gbs);
        // A latent bottleneck puts one down projection in front of the bank and one up projection after it,
        // so the experts read and write `e.latent` instead of the residual width.
        const uint32_t bank_in = e.latent ? e.latent : D;
        for (uint32_t g = 0; g < tp_.n_gpus(); ++g) {
            norm(L, g, "ffn_norm");
            if (e.latent) proj(L, g, e.latent, D, m_.fmt_dense, "ffn_latent_down");
            op(OpKind::MoeRouterTopK, L, g, e.n_experts, bank_in, 1, e.top_k, tname(L, "ffn_gate_inp"));
            const uint32_t sff = e.shared_ff ? static_cast<uint32_t>(shared[g].size()) : 0u;
            if (sff) {
                // Independent of the router: may overlap it (the only barrier-free edge in a layer).
                proj(L, g, 2u * sff, D, m_.fmt_dense, "ffn_gate_up_shexp", /*barrier=*/false);
                op(OpKind::SwiGlu, L, g, sff, 2u * sff, 1, 0, "");
                proj(L, g, D, sff, m_.fmt_dense, "ffn_down_shexp");
            }
            if (e.shard == ExpertShard::SplitFf) {
                if (ff_split[g].size() == 0) continue;
                op(OpKind::MoeFusedExperts, L, g, bank_in, static_cast<uint32_t>(ff_split[g].size()), 1, e.top_k,
                   tname(L, "ffn_experts"));
            } else if (ex_split[g].size()) {
                op(OpKind::MoeFusedExperts, L, g, bank_in, e.expert_ff, 1, e.top_k,
                   tname(L, "ffn_experts") + "[" + std::to_string(ex_split[g].begin) + ":" +
                       std::to_string(ex_split[g].end) + ")");
            }
            if (e.latent) proj(L, g, D, e.latent, m_.fmt_dense, "ffn_latent_up");
        }
        all_reduce(L, D, kArSumHidden);
    }

    void model_head() {
        const auto r = shard::split_rows(m_.vocab, tp_.bw_gbs);
        for (uint32_t g = 0; g < tp_.n_gpus(); ++g) {
            norm(-1, g, "output_norm");
            // Each rank scores its vocab slice; the host merges the per-rank argmax / top-k candidates.
            // A part-wise head normalises each of its parts separately before scoring.
            if (m_.multimax_parts)
                op(OpKind::MultiMaxHead, -1, g, static_cast<uint32_t>(r[g].size()), m_.d_model, 1,
                   m_.multimax_parts, "output");
            else
                op(OpKind::LmHead, -1, g, static_cast<uint32_t>(r[g].size()), m_.d_model, 1,
                   static_cast<uint32_t>(m_.fmt_head), "output");
        }
    }

    void embed() {
        for (uint32_t g = 0; g < tp_.n_gpus(); ++g)
            op(OpKind::Embed, -1, g, m_.d_model, m_.vocab, 1, 0, "token_embd");
    }

private:
    const ModelDesc& m_;
    const TpDesc& tp_;
    const StepDesc& s_;
    StepPlan& p_;
};

} // namespace

OpKind projection_kind(quant::NativeFormat f, bool prefill) {
    if (prefill) return OpKind::GemmPrefill;
    switch (f) {
        case quant::NativeFormat::VJ_Q8_DP4A: return OpKind::GemvQ8Dp4a;
        case quant::NativeFormat::VJ_Q4_DOT8: return OpKind::GemvQ4Dot8;
        case quant::NativeFormat::VJ_Q4_A8:   return OpKind::GemvQ4Dot8;
        case quant::NativeFormat::VJ_IQ_PACKED: return OpKind::GemvIqPacked;
        case quant::NativeFormat::VJ_Q3_DOT8:   return OpKind::GemvQ4Dot8;   // sub-4-bit DOT8 GEMV class (opt-in)
        case quant::NativeFormat::VJ_Q2_DOT8:   return OpKind::GemvQ4Dot8;
    }
    return OpKind::GemvQ8Dp4a;
}

bool is_projection(OpKind k) {
    return k == OpKind::GemvQ8Dp4a || k == OpKind::GemvQ4Dot8 || k == OpKind::GemvIqPacked || k == OpKind::GemmPrefill;
}

OpGraph StepPlan::graph() const {
    OpGraph g;
    g.reserve(ops.size());
    for (const auto& p : ops) g.push_back(p.op);
    return g;
}

uint32_t StepPlan::count(OpKind k) const {
    return static_cast<uint32_t>(std::count_if(ops.begin(), ops.end(), [k](const PlannedOp& p) { return p.op.kind == k; }));
}

std::vector<PlannedOp> StepPlan::ops_for_gpu(uint32_t g) const {
    std::vector<PlannedOp> out;
    for (const auto& p : ops) {
        const bool mine = p.op.kind == OpKind::AllReduce ? ((p.op.gpu >> g) & 1u) != 0 : p.op.gpu == g;
        if (mine) out.push_back(p);
    }
    return out;
}

bool validate_model_desc(const ModelDesc& m, std::string* err) {
    if (!m.d_model || !m.vocab) return fail(err, "d_model and vocab must be non-zero");
    if (m.mixer.empty()) return fail(err, "model has no layers");
    if (m.mixer.size() != m.ffn.size()) return fail(err, "mixer and ffn layer lists differ in length");
    const bool any_gqa = std::count(m.mixer.begin(), m.mixer.end(), MixerKind::Gqa) > 0;
    const bool any_gdn = std::count(m.mixer.begin(), m.mixer.end(), MixerKind::Gdn) > 0;
    const bool any_dense = std::count(m.ffn.begin(), m.ffn.end(), FfnKind::Dense) > 0;
    const bool any_moe = std::count(m.ffn.begin(), m.ffn.end(), FfnKind::Moe) > 0;
    if (any_gqa) {
        const auto& a = m.attn;
        if (!a.n_q_heads || !a.n_kv_heads || !a.head_dim) return fail(err, "attention dims must be non-zero");
        if (a.n_q_heads % a.n_kv_heads) return fail(err, "n_q_heads must be a multiple of n_kv_heads");
    }
    if (!m.attn_q_heads.empty()) {
        if (m.attn_q_heads.size() != m.mixer.size()) return fail(err, "attn_q_heads needs one entry per layer");
        for (uint32_t h : m.attn_q_heads)
            if (!h || h > m.attn.n_q_heads || (m.attn.n_kv_heads && h % m.attn.n_kv_heads))
                return fail(err, "attn_q_heads entries must be non-zero, at most attn.n_q_heads, and a multiple of "
                                 "n_kv_heads");
    }
    if (any_gdn) {
        const auto& d = m.gdn;
        if (!d.n_k_groups || !d.n_v_heads || !d.head_k_dim || !d.head_v_dim || !d.conv_kernel)
            return fail(err, "GDN dims must be non-zero");
        if (d.n_v_heads % d.n_k_groups) return fail(err, "n_v_heads must be a multiple of n_k_groups");
    }
    const bool any_latent = std::count(m.mixer.begin(), m.mixer.end(), MixerKind::Hca) > 0 ||
                            std::count(m.mixer.begin(), m.mixer.end(), MixerKind::Mla) > 0;
    if (any_latent) {
        const auto& a = m.attn;
        if (!a.n_q_heads || !a.qk_nope || !a.v_head_dim) return fail(err, "latent attention needs n_q_heads, qk_nope and v_head_dim");
        for (uint32_t L = 0; L < m.n_layers(); ++L) {
            const bool lat = m.mixer[L] == MixerKind::Hca || m.mixer[L] == MixerKind::Mla;
            if (!lat) continue;
            const uint32_t lora = m.attn_kv_lora.empty() || L >= m.attn_kv_lora.size() ? a.kv_lora : m.attn_kv_lora[L];
            if (!lora) return fail(err, "a latent block needs kv_lora");
            if (m.mixer[L] == MixerKind::Hca) {
                const uint32_t r = m.attn_compress_ratio.empty() || L >= m.attn_compress_ratio.size()
                                       ? a.compress_ratio : m.attn_compress_ratio[L];
                if (!r) return fail(err, "a compressed block needs compress_ratio");
            }
        }
        if (!m.attn_kv_lora.empty() && m.attn_kv_lora.size() != m.mixer.size())
            return fail(err, "attn_kv_lora needs one entry per layer");
        if (!m.attn_compress_ratio.empty() && m.attn_compress_ratio.size() != m.mixer.size())
            return fail(err, "attn_compress_ratio needs one entry per layer");
    }
    if (m.hc.streams && !m.hc_mask.empty() && m.hc_mask.size() != m.mixer.size())
        return fail(err, "hc_mask needs one entry per layer");
    if (any_dense && !m.dense_ff) return fail(err, "dense layers need dense_ff");
    if (any_moe) {
        const auto& e = m.moe;
        if (!e.n_experts || !e.expert_ff || !e.top_k || e.top_k > e.n_experts)
            return fail(err, "MoE needs n_experts, expert_ff and 0 < top_k <= n_experts");
    }
    return true;
}

bool validate_tp_desc(const TpDesc& tp, std::string* err) {
    if (tp.bw_gbs.empty()) return fail(err, "TpDesc needs at least one GPU");
    if (tp.n_cu.size() != tp.bw_gbs.size()) return fail(err, "bw_gbs and n_cu differ in length");
    if (tp.bw_gbs.size() >= sizeof(uint32_t) * CHAR_BIT) return fail(err, "too many GPUs for the AllReduce rank mask");
    for (size_t i = 0; i < tp.bw_gbs.size(); ++i)
        if (!(tp.bw_gbs[i] > 0.0) || !tp.n_cu[i]) return fail(err, "every GPU needs bw_gbs > 0 and n_cu > 0");
    return true;
}

bool build_step_plan(const ModelDesc& m, const TpDesc& tp, const StepDesc& s, StepPlan& out, std::string* err) {
    out = StepPlan{};
    if (!validate_model_desc(m, err) || !validate_tp_desc(tp, err)) return false;
    if (!s.m || !s.ctx_tokens) return fail(err, "StepDesc needs m > 0 and ctx_tokens > 0");
    out.n_gpus = tp.n_gpus();
    Emitter e(m, tp, s, out);
    e.embed();
    for (uint32_t L = 0; L < m.n_layers(); ++L) {
        const auto li = static_cast<int32_t>(L);
        switch (m.mixer[L]) {
            case MixerKind::Gqa: e.gqa(li); break;
            case MixerKind::Gdn: e.gdn(li); break;
            // Latent attention blocks first mix their residual streams, then run the bottlenecked projections
            // and read the latent cache. A compressed block additionally folds `compress_ratio` tokens.
            case MixerKind::Hca: e.hc(li, 0); e.latent_attn(li, true); break;
            case MixerKind::Mla: e.hc(li, 0); e.latent_attn(li, false); break;
        }
        e.hc(li, 1);
        if (m.ffn[L] == FfnKind::Dense) e.dense_ffn(li); else e.moe_ffn(li);
    }
    e.model_head();
    return true;
}

} // namespace vegajet::ops
