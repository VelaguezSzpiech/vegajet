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
    const auto kv_heads = f.find(f.architecture() + ".attention.head_count_kv")
                              ? arch_integer(f, "attention.head_count_kv")
                              : heads;
    if (kv_heads > heads || heads % kv_heads || embedding % heads) metadata_error("invalid GQA head geometry");
    const auto key_dim = f.find(f.architecture() + ".attention.key_length")
                             ? arch_integer(f, "attention.key_length")
                             : embedding / heads;
    const auto value_dim = f.find(f.architecture() + ".attention.value_length")
                               ? arch_integer(f, "attention.value_length")
                               : embedding / heads;
    // Standard full-attention, FP16 KV estimate. Hybrid/MLA/SSM needs an IR adapter.
    if (f.find(f.architecture() + ".ssm.state_size") || f.find(f.architecture() + ".attention.kv_lora_rank") ||
        f.find(f.architecture() + ".full_attention_interval"))
        metadata_error("hybrid/MLA KV needs the IR budget adapter");
    m.kv_kib_per_token = double(m.layers) * kv_heads * (double(key_dim) + value_dim) * 2.0 / 1024;
    uint64_t total = 0, routed = 0;
    m.source_max_bpw = 99;
    for (const auto& t : f.tensors()) {
        const uint64_t n = t.n_elems();
        const auto traits = ggml_type_traits(t.type);
        if (!n || !t.n_bytes() || !traits.block_elems || n > UINT64_MAX - total)
            metadata_error("invalid/unknown tensor geometry or parameter overflow");
        total += n;
        // Integer auxiliary tensors and uncalibrated exotic quant families are not a precision budget.
        if ((t.type >= 16 && t.type != 30) || (t.type >= 4 && t.type <= 5))
            metadata_error("source type has no calibrated reference quality ceiling");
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
