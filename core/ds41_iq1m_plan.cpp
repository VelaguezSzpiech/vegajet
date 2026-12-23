// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_plan.hpp"

#include <algorithm>
#include <cstdio>
#include <unordered_map>

namespace vegajet::ds41_iq1m {
namespace {

bool set_err(std::string* err, const std::string& msg) {
    if (err) *err = msg;
    return false;
}

bool contains_u32(const std::vector<uint32_t>& v, uint32_t x) {
    return std::find(v.begin(), v.end(), x) != v.end();
}

} // namespace

const char* iq_type_symbol_suffix(uint32_t t) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::IQ1_S:   return "iq1s";
        case GgmlType::IQ1_M:   return "iq1m";
        case GgmlType::IQ2_XXS: return "iq2xxs";
        case GgmlType::IQ2_XS:  return "iq2xs";
        case GgmlType::IQ2_S:   return "iq2s";
        default:                return nullptr;
    }
}

CsaKvBudget compute_csa_kv_budget(const ModelMeta& meta, uint64_t max_context) {
    CsaKvBudget b{};
    b.max_context = max_context;
    // DeepSeek-V4.1-Flash CSA KV cache:
    //   4 kv_source_layers [2, 8, 14, 20] with compression ratios [2, 2, 2, 1] -> total factor = 2.5 * ctx
    //   (at 1,048,576 tokens: 2,621,440 compressed slots).
    //   Main latent row: 288 B (FP4_E4M3_16, exact training precision).
    //   Indexer key row:  68 B (FP4_E8M0_32, top-512 selection unchanged).
    //   Sliding window:  128 tokens x FP8 across kv_source_layers.
    const uint64_t n_src = meta.kv_source_layers.empty() ? 4ull : meta.kv_source_layers.size();
    uint64_t slots = 0;
    if (n_src == 4 && meta.kv_source_layers.size() == 4) {
        // Exact ratios [2, 2, 2, 1]: ctx/2 + ctx/2 + ctx/2 + ctx = 2.5 * ctx.
        slots = (max_context + 1) / 2 + (max_context + 1) / 2 + (max_context + 1) / 2 + max_context;
    } else {
        slots = n_src * max_context;
    }
    b.total_compressed_slots = slots;
    b.latent_bytes = slots * 288ull;
    b.indexer_key_bytes = slots * 68ull;
    const uint64_t win = meta.sliding_window ? meta.sliding_window : 128ull;
    const uint64_t kv_dim = meta.key_len ? meta.key_len : 512ull;
    // 128-token FP8 window across all layers (key+value latent + scales) ~ 5 MiB at 40 layers.
    b.window_fp8_bytes = static_cast<uint64_t>(meta.n_layers ? meta.n_layers : 40u) * win * (kv_dim + 64ull) * 2ull;
    b.total_bytes_per_card = b.latent_bytes + b.indexer_key_bytes + b.window_fp8_bytes;
    return b;
}

bool build_plan(const GgufShardSet& shards, const PlanOptions& opt, Ds41Iq1mPlan& out, std::string* err) {
    out = Ds41Iq1mPlan{};
    out.meta = shards.meta();
    out.opt = opt;
    const ModelMeta& m = out.meta;
    if (m.n_layers == 0 || m.n_experts == 0 || m.hidden == 0 || m.expert_ff == 0)
        return set_err(err, "build_plan: incomplete ModelMeta");
    if (opt.max_context == 0 || (m.context_length > 0 && opt.max_context > m.context_length))
        return set_err(err, "build_plan: max_context out of model bounds");

    out.kv = compute_csa_kv_budget(m, opt.max_context);
    out.dense = shards.build_dense_report();
    out.layers.resize(m.n_layers);

    std::vector<size_t> layer_full_bytes(m.n_layers, 0);
    for (uint32_t L = 0; L < m.n_layers; ++L) {
        LayerPlan& lp = out.layers[L];
        lp.layer = L;
        lp.hidden = m.hidden;
        const std::string p = "blk." + std::to_string(L) + ".";
        const GgufTensorInfo* tg = shards.find_tensor(p + "ffn_gate_exps.weight");
        const GgufTensorInfo* tu = shards.find_tensor(p + "ffn_up_exps.weight");
        const GgufTensorInfo* td = shards.find_tensor(p + "ffn_down_exps.weight");
        if (!tg || !tu || !td)
            return set_err(err, "build_plan: missing routed expert tensors for layer " + std::to_string(L));

        lp.gate_type = tg->type;
        lp.up_type = tu->type;
        lp.down_type = td->type;
        const char* g_sfx = iq_type_symbol_suffix(lp.gate_type);
        const char* d_sfx = iq_type_symbol_suffix(lp.down_type);
        if (!g_sfx || !d_sfx || !iq_type_symbol_suffix(lp.up_type))
            return set_err(err, "build_plan: unsupported expert IQ type in layer " + std::to_string(L));
        if (lp.gate_type != lp.up_type) {
            // Fused GU assumes matching gate/up type (true for all 40 layers of DS4.1 IQ1_M);
            // still record gate suffix and let fallback handle heterogeneous pairs if synthetic.
        }
        lp.gu_m1_symbol = std::string("vj_ds41_iq1m_gu_m1_") + g_sfx;
        lp.down_m1_symbol = std::string("vj_ds41_iq1m_down_m1_") + d_sfx;
        lp.gu_m1_f32_symbol = std::string("vj_ds41_iq1m_gu_m1_f32_") + g_sfx;
        lp.down_m1_f32_symbol = std::string("vj_ds41_iq1m_down_m1_f32_") + d_sfx;
        lp.gu_batch_symbol = std::string("vj_ds41_iq1m_gu_batch_") + g_sfx;
        lp.down_batch_symbol = std::string("vj_ds41_iq1m_down_batch_") + d_sfx;

        lp.swiglu_clamp_exp = (L < m.swiglu_clamp_exp.size()) ? m.swiglu_clamp_exp[L] : 0.0f;
        lp.swiglu_clamp_shexp = (L < m.swiglu_clamp_shexp.size()) ? m.swiglu_clamp_shexp[L] : 0.0f;
        lp.has_kv_source = contains_u32(m.kv_source_layers, L);
        lp.has_indexer = contains_u32(m.idx_source_layers, L);
        lp.has_compressor = shards.find_tensor(p + "attn_compressor_kv.weight") != nullptr;
        lp.has_engram = contains_u32(m.ple_layers, L);

        // Compute exact blob sizes for resident (3/3/3) and cold (even=4/2/3, odd=3/2/4).
        lp.expert_full_bytes =
            static_cast<uint64_t>(m.expert_ff) * ggml_row_bytes(lp.gate_type, m.hidden) +
            static_cast<uint64_t>(m.expert_ff) * ggml_row_bytes(lp.up_type, m.hidden) +
            static_cast<uint64_t>(m.hidden) * ggml_row_bytes(lp.down_type, m.expert_ff);
        layer_full_bytes[L] = static_cast<size_t>(lp.expert_full_bytes);

        for (uint32_t r = 0; r < kTpWorld; ++r) {
            ExpertShardSlice sl{};
            if (!compute_expert_slice(m.expert_ff, 0, r, true, sl))
                return set_err(err, "build_plan: invalid resident slice");
            lp.resident_shard_bytes[r] = compute_expert_blob_layout(
                m.hidden, sl.inter_start, sl.inter_len, lp.gate_type, lp.up_type, lp.down_type).total_bytes;

            compute_expert_slice(m.expert_ff, 0, r, false, sl);
            lp.cold_even_shard_bytes[r] = compute_expert_blob_layout(
                m.hidden, sl.inter_start, sl.inter_len, lp.gate_type, lp.up_type, lp.down_type).total_bytes;

            compute_expert_slice(m.expert_ff, 1, r, false, sl);
            lp.cold_odd_shard_bytes[r] = compute_expert_blob_layout(
                m.hidden, sl.inter_start, sl.inter_len, lp.gate_type, lp.up_type, lp.down_type).total_bytes;

            out.cold_slot_min_bytes[r] = std::max({out.cold_slot_min_bytes[r],
                                                   lp.cold_even_shard_bytes[r],
                                                   lp.cold_odd_shard_bytes[r]});
        }
    }

    // Compute available VRAM for resident experts on each card (limiting card sets uniform 3/3/3 budget).
    uint64_t min_free_vram = UINT64_MAX;
    for (uint32_t r = 0; r < kTpWorld; ++r) {
        const uint64_t fixed = out.dense.card_total_bytes[r] + out.kv.total_bytes_per_card +
                               opt.scratch_and_slots_per_card + opt.draft_vram_per_card;
        if (fixed >= opt.vram_ceiling_bytes_per_card)
            return set_err(err, "build_plan: non-expert VRAM exceeds card ceiling on rank " + std::to_string(r));
        min_free_vram = std::min(min_free_vram, opt.vram_ceiling_bytes_per_card - fixed);
    }

    const size_t total_experts = static_cast<size_t>(m.n_layers) * m.n_experts;
    out.resident_mask.assign(total_experts, 0);

    if (!opt.placement_path.empty()) {
        // Load checked hot-expert placement file from ram_replay.py (aggregate capacity = 3 * min_free_vram).
        if (!ram::load_placement(opt.placement_path.c_str(), layer_full_bytes, m.n_experts,
                                 static_cast<size_t>(min_free_vram * kTpWorld), out.resident_mask)) {
            return set_err(err, "build_plan: failed to load/validate placement file: " + opt.placement_path);
        }
    } else {
        // Default deterministic placement: pack experts round-robin across layers until min_free_vram is full,
        // giving every layer equal initial hit rate before measured router counts build a hot placement!
        uint64_t used_per_card = 0;
        for (uint32_t e = 0; e < m.n_experts; ++e) {
            for (uint32_t L = 0; L < m.n_layers; ++L) {
                const uint64_t shard_b = out.layers[L].resident_shard_bytes[0];
                if (used_per_card + shard_b <= min_free_vram) {
                    out.resident_mask[static_cast<size_t>(L) * m.n_experts + e] = 1;
                    used_per_card += shard_b;
                }
            }
        }
    }

    for (uint32_t L = 0; L < m.n_layers; ++L) {
        const LayerPlan& lp = out.layers[L];
        for (uint32_t e = 0; e < m.n_experts; ++e) {
            if (out.is_resident(L, e)) {
                ++out.resident_expert_count;
                for (uint32_t r = 0; r < kTpWorld; ++r) out.resident_vram_per_card[r] += lp.resident_shard_bytes[r];
            } else {
                ++out.cold_expert_count;
                const uint64_t* cb = (e & 1u) ? lp.cold_odd_shard_bytes : lp.cold_even_shard_bytes;
                for (uint32_t r = 0; r < kTpWorld; ++r) out.cold_ram_total_bytes += cb[r];
            }
        }
    }

    for (uint32_t r = 0; r < kTpWorld; ++r) {
        out.total_vram_per_card[r] = out.dense.card_total_bytes[r] + out.kv.total_bytes_per_card +
                                     opt.scratch_and_slots_per_card + opt.draft_vram_per_card +
                                     out.resident_vram_per_card[r];
        if (out.total_vram_per_card[r] > opt.vram_ceiling_bytes_per_card)
            return set_err(err, "build_plan: placement exceeds card VRAM ceiling on rank " + std::to_string(r));
    }
    return true;
}

std::string Ds41Iq1mPlan::summary() const {
    char buf[1024];
    constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
    const uint32_t tot_exp = resident_expert_count + cold_expert_count;
    const double res_pct = tot_exp ? (100.0 * resident_expert_count / tot_exp) : 0.0;
    std::snprintf(buf, sizeof(buf),
                  "DS4.1 IQ1_M TP3 Plan: %uL ctx=%llu | experts=%u resident (%.1f%%) + %u cold (RAM %.2f GiB) | "
                  "VRAM/card [%.2f, %.2f, %.2f] GiB (dense [%.2f, %.2f, %.2f] + KV %.2f + scratch %.2f + res %.2f) | "
                  "CPU-RAM embd %.2f GiB | replicated %.2f MiB/card",
                  meta.n_layers, static_cast<unsigned long long>(opt.max_context),
                  resident_expert_count, res_pct, cold_expert_count, cold_ram_total_bytes / kGiB,
                  total_vram_per_card[0] / kGiB, total_vram_per_card[1] / kGiB, total_vram_per_card[2] / kGiB,
                  dense.card_total_bytes[0] / kGiB, dense.card_total_bytes[1] / kGiB, dense.card_total_bytes[2] / kGiB,
                  kv.total_bytes_per_card / kGiB, opt.scratch_and_slots_per_card / kGiB,
                  resident_vram_per_card[0] / kGiB, dense.cpu_ram_bytes / kGiB,
                  dense.replicated_unique_bytes / (1024.0 * 1024.0));
    return buf;
}

DeduplicatedBatch deduplicate_batch_routes(const Ds41Iq1mPlan& plan, uint32_t layer,
                                           const std::vector<RoutedPick>& picks) {
    DeduplicatedBatch out;
    // Preserve first-seen expert order while grouping picks into tasks of up to kMaxBatchM (6) rows.
    std::unordered_map<uint32_t, std::vector<RoutedPick>> by_exp;
    std::vector<uint32_t> order;
    order.reserve(picks.size());
    for (const auto& pk : picks) {
        auto& v = by_exp[pk.expert_id];
        if (v.empty()) order.push_back(pk.expert_id);
        v.push_back(pk);
    }

    for (uint32_t eid : order) {
        const bool res = plan.is_resident(layer, eid);
        if (!res) out.unique_cold_experts.push_back(eid);
        const auto& grp = by_exp[eid];
        for (size_t off = 0; off < grp.size(); off += ds41_iq1m_abi::kMaxBatchM) {
            DeduplicatedBatch::TaskRef tr{};
            tr.expert_id = eid;
            tr.resident = res;
            const uint32_t take = static_cast<uint32_t>(
                std::min<size_t>(ds41_iq1m_abi::kMaxBatchM, grp.size() - off));
            tr.task.m_rows = take;
            for (uint32_t m = 0; m < take; ++m) {
                tr.task.act_row[m] = grp[off + m].token_idx;
                tr.task.out_row[m] = grp[off + m].slot_idx;
                tr.task.weight[m] = grp[off + m].weight;
            }
            if (res) out.resident_tasks.push_back(tr);
            else out.cold_tasks.push_back(tr);
        }
    }
    return out;
}

std::vector<PrefillChunk> plan_prefill_chunks(uint32_t prompt_len, uint32_t chunk_m) {
    std::vector<PrefillChunk> chunks;
    if (prompt_len == 0) return chunks;
    const uint32_t m = std::max(1u, std::min(chunk_m, ds41_iq1m_abi::kMaxBatchM));
    chunks.reserve((prompt_len + m - 1) / m);
    for (uint32_t pos = 0; pos < prompt_len; pos += m) {
        chunks.push_back(PrefillChunk{pos, std::min(m, prompt_len - pos)});
    }
    return chunks;
}

} // namespace vegajet::ds41_iq1m
