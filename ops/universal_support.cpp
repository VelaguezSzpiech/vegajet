// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/universal_support.hpp"

#include "core/ggml_types.hpp"

#include <algorithm>
#include <cmath>
#include <string>

namespace vegajet::universal {

namespace {

GgmlType as_disk(uint32_t t) { return static_cast<GgmlType>(t); }

// Neutral disk type for formats whose footprint does not depend on it (estimate_bytes ignores it).
constexpr uint32_t kNeutralDisk = 1u;  // F16

uint64_t rows_here(uint64_t rows, double frac) {
    if (frac >= 1.0) return rows;
    const double scaled = static_cast<double>(rows) * frac;
    uint64_t n = scaled <= 0.0 ? 0u : static_cast<uint64_t>(scaled + 0.5);
    n = std::max<uint64_t>(n, 1u);
    return std::min(n, rows);
}

bool is_expert_role(quant::TensorRole r) { return r == quant::TensorRole::RoutedMoE; }

} // namespace

std::string Refusal::describe() const {
    std::string s = "refused: tensor " + (tensor.empty() ? std::string("<model>") : tensor) + " op " + op + " shape [";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) s += ", ";
        s += std::to_string(shape[i]);
    }
    return s + "]: " + reason;
}

bool disk_supported(uint32_t disk_type) {
    if (disk_type == kDiskUnspecified) return true;
    return quant::DecoderRegistry::instance().supports(as_disk(disk_type));
}

uint64_t tensor_bytes(quant::NativeFormat fmt, uint32_t disk_type, uint64_t rows, uint64_t cols) {
    const uint32_t disk = disk_type == kDiskUnspecified ? kNeutralDisk : disk_type;
    return quant::VramBudgetPlanner::estimate_bytes(fmt, as_disk(disk), rows, cols);
}

const char* role_op(quant::TensorRole role, quant::NativeFormat fmt) {
    switch (role) {
        case quant::TensorRole::RoutedMoE:
            return fmt == quant::NativeFormat::VJ_IQ_PACKED ? "GemvIqPacked" : "GemvQ4Dot8";
        case quant::TensorRole::VocabHead: return "LmHead";
        case quant::TensorRole::DenseProj:
        case quant::TensorRole::SharedExpert:
        case quant::TensorRole::MtpDraft: return "GemvQ8Dp4a";
        case quant::TensorRole::Other: break;
    }
    return "none";
}

bool choose_formats(const ops::ModelDesc& m, const std::vector<TensorSpec>& tensors,
                    uint64_t vram_budget_per_gpu, double shard_fraction, FormatDecision* out,
                    Refusal* first) {
    const auto refuse = [first](const std::string& tensor, const std::string& op, const std::string& why,
                                const std::vector<uint64_t>& shape) {
        if (first) {
            first->tensor = tensor;
            first->op = op;
            first->reason = why;
            first->shape = shape;
        }
        return false;
    };

    // ---- descriptor consistency: refuse before touching any tensor or budget.
    if (m.n_layers() == 0) return refuse({}, "model", "descriptor has no layers", {});
    if (m.d_model == 0) return refuse({}, "model", "d_model is zero", {});
    if (m.vocab == 0) return refuse({}, "model", "vocab is zero", {});
    if (m.mixer.size() != m.ffn.size()) return refuse({}, "model", "mixer and ffn tables disagree on layer count", {});
    const uint32_t layers = m.n_layers();
    for (uint32_t l = 0; l < layers; ++l) {
        if (m.ffn[l] == ops::FfnKind::Moe && m.moe.n_experts == 0)
            return refuse({}, "model", "MoE layer " + std::to_string(l) + " has no experts", {});
        if (m.mixer[l] == ops::MixerKind::Gdn && m.gdn.n_k_groups == 0)
            return refuse({}, "model", "GDN layer " + std::to_string(l) + " has no K groups", {});
        if (m.mixer[l] == ops::MixerKind::Gqa && m.attn.n_q_heads == 0)
            return refuse({}, "model", "GQA layer " + std::to_string(l) + " has no query heads", {});
    }

    const double frac = std::min(1.0, std::max(0.0, shard_fraction));

    // ---- per-tensor validity, then the two-group footprint.
    uint64_t dense_bytes = 0, expert_q4_bytes = 0, expert_iq_bytes = 0;
    uint32_t n_tensors = 0;
    bool have_experts = false;
    for (const auto& t : tensors) {
        if (!t.present) return refuse(t.name, role_op(t.role, quant::NativeFormat::VJ_Q8_DP4A),
                                      "tensor missing from the artifact", t.shape);
        if (t.role == quant::TensorRole::Other) continue;  // F32/F16 vectors, no projection format
        if (t.shape.size() != 2) return refuse(t.name, role_op(t.role, quant::NativeFormat::VJ_Q8_DP4A),
                                              "expected a 2-D weight [cols, rows]", t.shape);
        const uint64_t cols = t.shape[0], rows = t.shape[1];
        if (cols == 0 || rows == 0) return refuse(t.name, role_op(t.role, quant::NativeFormat::VJ_Q8_DP4A),
                                                  "empty tensor", t.shape);
        if (cols % 32u != 0) return refuse(t.name, role_op(t.role, quant::NativeFormat::VJ_Q8_DP4A),
                                           "columns are not a multiple of the 32-value quant block", t.shape);
        if (!disk_supported(t.disk_type))
            return refuse(t.name, role_op(t.role, quant::NativeFormat::VJ_IQ_PACKED),
                          "unsupported GGML disk type " + std::to_string(t.disk_type), t.shape);
        const uint64_t r = rows_here(rows, frac);
        if (is_expert_role(t.role)) {
            have_experts = true;
            expert_q4_bytes += tensor_bytes(quant::NativeFormat::VJ_Q4_DOT8, t.disk_type, r, cols);
            if (t.disk_type != kDiskUnspecified)
                expert_iq_bytes += tensor_bytes(quant::NativeFormat::VJ_IQ_PACKED, t.disk_type, r, cols);
        } else {
            dense_bytes += tensor_bytes(quant::NativeFormat::VJ_Q8_DP4A, t.disk_type, r, cols);
        }
        ++n_tensors;
    }

    // ---- one global decision for the routed expert set.
    quant::NativeFormat expert_fmt = quant::NativeFormat::VJ_Q4_DOT8;
    uint64_t expert_bytes = expert_q4_bytes;
    if (have_experts && dense_bytes + expert_q4_bytes > vram_budget_per_gpu) {
        if (expert_iq_bytes == 0)
            return refuse({}, "GemvIqPacked",
                          "routed experts exceed the " + std::to_string(vram_budget_per_gpu) +
                              " B budget and VJ_IQ_PACKED cannot be sized without the GGML disk type",
                          {});
        expert_fmt = quant::NativeFormat::VJ_IQ_PACKED;
        expert_bytes = expert_iq_bytes;
    }

    // ---- cumulative budget, reported against the tensor that tips it over.
    uint64_t running = 0;
    for (const auto& t : tensors) {
        if (t.role == quant::TensorRole::Other) continue;
        const uint64_t cols = t.shape[0], rows = t.shape[1];
        const uint64_t r = rows_here(rows, frac);
        const quant::NativeFormat fmt = is_expert_role(t.role) ? expert_fmt : quant::NativeFormat::VJ_Q8_DP4A;
        running += tensor_bytes(fmt, t.disk_type, r, cols);
        if (running > vram_budget_per_gpu)
            return refuse(t.name, role_op(t.role, fmt),
                          "cumulative weights reach " + std::to_string(running) + " B of a " +
                              std::to_string(vram_budget_per_gpu) + " B per-GPU budget",
                          t.shape);
    }

    if (out) {
        out->dense = quant::NativeFormat::VJ_Q8_DP4A;
        out->expert = expert_fmt;
        out->dense_bytes = dense_bytes;
        out->expert_bytes = expert_bytes;
        out->total_bytes = running;
        out->budget_bytes = vram_budget_per_gpu;
        out->n_tensors = n_tensors;
    }
    return true;
}

} // namespace vegajet::universal
