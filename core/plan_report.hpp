// SPDX-License-Identifier: AGPL-3.0-only
// Shared CPU planner report: GGUF metadata -> ModelBudget, and Plan -> the JSON the CLI (`vegajet plan --json`)
// and the web UI (`GET /vj/v1/plan`) both publish. Header-only so the CLI and the server route cannot drift.
#pragma once
#include "core/gguf_reader.hpp"
#include "core/json_lite.hpp"
#include "core/vj_error.hpp"
#include "vegajet/planner.hpp"

#include <algorithm>
#include <cstdint>
#include <sstream>
#include <string>

namespace vegajet::planreport {

[[noreturn]] inline void metadata_error(const std::string& msg) {
    throw Error(ErrorCode::Config, "Planner metadata: " + msg);
}
inline uint32_t arch_integer(const GgufFile& f, const std::string& key, bool optional = false) {
    uint64_t v = 0;
    if (!f.get_arch_u64(key, v)) {
        if (optional && !f.find(f.architecture() + "." + key)) return 0;
        metadata_error("missing/invalid " + key);
    }
    if (v > UINT32_MAX || (!optional && !v)) metadata_error("out-of-range " + key);
    return uint32_t(v);
}

// Count of layers running full attention in a hybrid stack: attention.recurrent_layers flags when present
// (1 = recurrent mixer), else every full_attention_interval-th layer counting from the last (the GDN/GQA
// contract in models/model_blueprints.cpp: recurrent iff (L + 1) % interval != 0). <arch>.ssm.state_size
// marks the hybrid family, the same key core/rig_planner.cpp and the loaders use.
inline uint32_t full_attention_layers(const GgufFile& f, uint32_t layers) {
    const std::string arch = f.architecture() + ".";
    if (const GgufValue* v = f.find(arch + "attention.recurrent_layers"); v && v->is_array()) {
        if (v->arr_len != layers || v->arr_truncated || v->arr_num.size() != layers)
            metadata_error("attention.recurrent_layers length does not match block_count");
        uint32_t full = 0;
        for (double flag : v->arr_num) full += flag == 0.0 ? 1u : 0u;
        if (!full) metadata_error("attention.recurrent_layers has no full-attention layer");
        return full;
    }
    if (const GgufValue* v = f.find(arch + "full_attention_interval"); v && v->is_array())
        metadata_error("per-layer full_attention_interval is not supported; expected one scalar interval");
    if (const GgufValue* v = f.find(arch + "full_attention_interval"); v && v->type != GgufValueType::UINT32 &&
        v->type != GgufValueType::UINT64)
        metadata_error("full_attention_interval is not an integer");
    const uint32_t interval = arch_integer(f, "full_attention_interval");
    if (layers % interval) metadata_error("full_attention_interval does not divide block_count");
    return layers / interval;
}

// Types whose block geometry is a real precision budget: everything ggml_type_traits knows except the integer
// auxiliaries (I8/I16/I32/I64/F64), the removed ids 4/5, and no traits at all.
inline bool precision_budget_type(uint32_t type) {
    const auto traits = ggml_type_traits(type);
    if (!traits.name || !traits.block_elems || !traits.block_bytes) return false;
    return type != 4 && type != 5 && (type < 24 || type > 28);
}

// The IQ family (2..6.x bits) reads its reference quality from an uncalibrated per-type table, not from a
// measured scorecard: callers reporting `quality` must label it as an estimate (the plan already does).
inline bool iq_family_type(uint32_t type) { return type >= 16 && type <= 23; }

// Metadata/tensor-table only: no payload read, no probing, no allocation. Throws Error(ErrorCode::Config).
inline planning::ModelBudget model_budget(const GgufFile& f) {
    planning::ModelBudget m;
    if (f.architecture().empty() || f.tensors().empty()) metadata_error("architecture and tensor table are required");
    m.name = "GGUF metadata estimate";
    m.layers = arch_integer(f, "block_count");
    m.experts = arch_integer(f, "expert_count", true);
    m.topk = arch_integer(f, "expert_used_count", true);
    if ((m.experts == 0) != (m.topk == 0) || m.topk > m.experts) metadata_error("invalid routed expert count/top-k");
    const auto embedding = arch_integer(f, "embedding_length");
    const auto heads = arch_integer(f, "attention.head_count");
    const bool explicit_kv_heads = f.find(f.architecture() + ".attention.head_count_kv") != nullptr;
    const auto kv_heads = explicit_kv_heads ? arch_integer(f, "attention.head_count_kv") : heads;
    if (kv_heads > heads || heads % kv_heads || embedding % heads) metadata_error("invalid GQA head geometry");
    const auto key_dim = f.find(f.architecture() + ".attention.key_length")
                             ? arch_integer(f, "attention.key_length")
                             : embedding / heads;
    const auto value_dim = f.find(f.architecture() + ".attention.value_length")
                               ? arch_integer(f, "attention.value_length")
                               : embedding / heads;
    // KV geometry. Plain GQA: every layer caches kv_heads x (key_dim + value_dim) and heads = KV heads.
    uint32_t kv_layers = m.layers;
    double kv_heads_eff = kv_heads;
    double dim_per_layer = double(key_dim) + value_dim;
    const std::string arch = f.architecture() + ".";
    uint64_t ssm_state = 0, ssm_inner = 0;
    const bool hybrid = f.find(arch + "ssm.state_size") != nullptr;
    if (hybrid) {
        ssm_state = arch_integer(f, "ssm.state_size");
        ssm_inner = arch_integer(f, "ssm.inner_size");
        kv_layers = full_attention_layers(f, m.layers);
    }
    // MLA (hy4-style): one compressed latent (kv_lora_rank) plus one decoupled rope key per token and layer.
    // Stored F16 and shared by every head, so the slot count is one regardless of head_count_kv.
    uint32_t lora = 0;
    if (const GgufValue* v = f.find(arch + "attention.kv_lora_rank"); v) lora = arch_integer(f, "attention.kv_lora_rank");
    if (lora) {
        if (hybrid) metadata_error("MLA latent KV and recurrent ssm.* state are mutually exclusive");
        if (explicit_kv_heads && kv_heads != 1)
            metadata_error("latent attention has one KV head; head_count_kv must be 1 or absent");
        const auto rope = arch_integer(f, "rope.dimension_count", true);
        kv_heads_eff = 1;
        dim_per_layer = double(lora) + rope;
    }
    m.kv_kib_per_token = double(kv_layers) * kv_heads_eff * dim_per_layer * 2.0 / 1024;
    // Recurrent state is allocated once per sequence, not per token, so it is budgeted separately.
    // Conv ring (conv_kernel - 1 taps) over 2*s*s groups of K plus v_heads channels, then the GDN state
    // matrix inner_size x state_size; F32 in the engine and in core/rig_planner.cpp.
    if (ssm_state) {
        uint64_t conv = 0, groups = 0, v_heads = 0;
        f.get_arch_u64("ssm.conv_kernel", conv);
        f.get_arch_u64("ssm.group_count", groups);
        f.get_arch_u64("ssm.time_step_rank", v_heads);
        if (!groups || !v_heads) metadata_error("missing/invalid ssm.group_count or ssm.time_step_rank");
        const uint64_t conv_dim = ssm_inner + 2 * groups * ssm_state;
        const double per_layer = double(ssm_inner * ssm_state) * 4.0 + double(conv ? conv - 1 : 0) * double(conv_dim) * 4.0;
        m.fixed_state_kib = double(m.layers - kv_layers) * per_layer / 1024.0;
    }
    uint64_t total = 0, routed = 0;
    m.source_max_bpw = 99;
    for (const auto& t : f.tensors()) {
        const uint64_t n = t.n_elems();
        const auto traits = ggml_type_traits(t.type);
        if (!n || !t.n_bytes() || !traits.block_elems || n > UINT64_MAX - total)
            metadata_error("invalid/unknown tensor geometry or parameter overflow");
        total += n;
        // Integer auxiliary tensors and removed ids are not a precision budget. Quant families (Q_K, IQ, BF16)
        // are: their real bits-per-weight (block_bytes*8/block_elems) is the source ceiling, and every IQ type
        // reports an uncalibrated estimate, never a measured quality.
        if (!precision_budget_type(t.type))
            metadata_error(std::string("source type ") + ggml_type_name(t.type) +
                           " has no calibrated reference quality ceiling");
        m.source_max_bpw = std::min(m.source_max_bpw, 8.0 * traits.block_bytes / traits.block_elems);
        if (t.name.find("_exps.") != std::string::npos || t.name.find(".experts.") != std::string::npos) {
            if (!m.experts || t.n_dims < 3 || t.ne[t.n_dims - 1] != m.experts)
                metadata_error("unsupported routed tensor layout");
            routed += n;
        }
    }
    if (m.experts && !routed) metadata_error("expert tensors not recognized; refusing to guess active parameters");
    m.total_billion = double(total) / 1e9;
    m.expert_fraction = double(routed) / double(total);
    m.active_billion = double(total - routed) / 1e9 + (m.experts ? double(routed) / 1e9 * m.topk / m.experts : 0);
    return m;
}

inline const char* code(status::ErrorCode e) {
    switch (e) {
        case status::ErrorCode::None: return "None";
        case status::ErrorCode::InvalidInput: return "InvalidInput";
        case status::ErrorCode::Unsupported: return "Unsupported";
        case status::ErrorCode::NoPlan: return "NoPlan";
        case status::ErrorCode::SpeedFloor: return "SpeedFloor";
        case status::ErrorCode::Unmeasured: return "Unmeasured";
        case status::ErrorCode::Busy: return "Busy";
        case status::ErrorCode::Timeout: return "Timeout";
        case status::ErrorCode::ExecutionFailed: return "ExecutionFailed";
    }
    return "Unknown";
}

inline std::string plan_json(const planning::Plan& p) {
    std::ostringstream s;
    s.precision(17);
    s << "{\"estimated\":true,\"quality_measured\":false,\"placement_ready\":false,\"meets_estimated_targets\":"
      << (p.meets_estimated_targets() ? "true" : "false") << ",\"error\":" << json::quote(code(p.error.code))
      << ",\"message\":" << json::quote(p.error.message) << ",\"explanation\":" << json::quote(p.explain())
      << ",\"usable_vram_gb\":" << p.usable_vram_gb << ",\"aggregate_bw_gbs\":" << p.aggregate_bw_gbs
      << ",\"rank_share\":[";
    for (size_t r = 0; r < p.rank_share.size(); ++r) {
        if (r) s << ',';
        s << p.rank_share[r];
    }
    s << "],\"prediction\":";
    if (!p.prediction) s << "null";
    else {
        const auto& v = *p.prediction;
        s << "{\"quant\":" << json::quote(v.quant) << ",\"bpw\":" << v.bpw << ",\"prune\":" << v.prune
          << ",\"quality\":" << v.quality << ",\"size\":" << v.size << ",\"vram_used\":" << v.vram_used
          << ",\"offload\":" << v.offload << ",\"miss\":" << v.miss << ",\"tok_s\":" << v.tok_s
          << ",\"speed\":" << v.speed << ",\"kv_gb\":" << v.kv_gb << '}';
    }
    s << '}';
    return s.str();
}

} // namespace vegajet::planreport
