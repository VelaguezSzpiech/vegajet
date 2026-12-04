// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/universal_support.hpp"

#include "core/ggml_types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <string>
#include <unordered_set>

namespace vegajet::universal {

namespace {

GgmlType as_disk(uint32_t t) { return static_cast<GgmlType>(t); }

// Neutral disk type for native formats whose footprint does not depend on the on-disk type
// (estimate_bytes ignores it for Q8/Q4/Q2/Q3). Never used to size VJ_IQ_PACKED.
constexpr uint32_t kNeutralDisk = 1u;  // F16

// Rows of a tensor this GPU holds. Rounds UP, so a shard's priced bytes are an upper bound and the
// per-GPU shards never under-count the model; at row granularity the shards therefore sum to slightly
// more than the whole, which is reported separately as FormatDecision::slack_bytes.
uint64_t rows_here(uint64_t rows, double frac) {
    if (frac >= 1.0) return rows;
    const double scaled = static_cast<double>(rows) * frac;
    if (scaled <= 0.0) return 0;
    const uint64_t n = static_cast<uint64_t>(std::ceil(scaled));
    return std::min(n, rows);
}

bool is_expert_role(quant::TensorRole r) { return r == quant::TensorRole::RoutedMoE; }

// Element count with overflow detection. estimate_bytes computes rows*cols in uint64 without a check,
// so an overflowing shape would wrap to a small (or zero) footprint and be approved as free.
bool element_count(uint64_t rows, uint64_t cols, uint64_t* out) {
    if (rows == 0 || cols == 0) return false;
    return !__builtin_mul_overflow(rows, cols, out);
}

bool add_checked(uint64_t* acc, uint64_t v) { return !__builtin_add_overflow(*acc, v, acc); }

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
    // kDiskUnspecified is a caller assertion ("I did not read a GGML type"), not a type the decoder can
    // check. It is accepted here because the generic formats do not need it, but every path that DOES
    // need it (VJ_IQ_PACKED, which is sized from the disk row) refuses it explicitly by tensor name.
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
            switch (fmt) {
                case quant::NativeFormat::VJ_IQ_PACKED: return "GemvIqPacked";
                case quant::NativeFormat::VJ_Q3_DOT8: return "GemvQ3Dot8";
                case quant::NativeFormat::VJ_Q2_DOT8: return "GemvQ2Dot8";
                default: return "GemvQ4Dot8";
            }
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
    return choose_formats(m, tensors, vram_budget_per_gpu, shard_fraction, FormatPolicy{}, out, first);
}

bool choose_formats(const ops::ModelDesc& m, const std::vector<TensorSpec>& tensors,
                    uint64_t vram_budget_per_gpu, double shard_fraction, const FormatPolicy& policy,
                    FormatDecision* out, Refusal* first) {
    // A decision is only ever reported for the artifact that was just accepted: never leave a previous
    // artifact's numbers readable after a refusal.
    if (out) *out = FormatDecision{};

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
    bool wants_moe = false;
    for (uint32_t l = 0; l < layers; ++l) {
        if (m.ffn[l] == ops::FfnKind::Moe) {
            wants_moe = true;
            if (m.moe.n_experts == 0)
                return refuse({}, "model", "MoE layer " + std::to_string(l) + " has no experts", {});
        }
        if (m.mixer[l] == ops::MixerKind::Gdn && m.gdn.n_k_groups == 0)
            return refuse({}, "model", "GDN layer " + std::to_string(l) + " has no K groups", {});
        if (m.mixer[l] == ops::MixerKind::Gqa && m.attn.n_q_heads == 0)
            return refuse({}, "model", "GQA layer " + std::to_string(l) + " has no query heads", {});
    }

    // shard_fraction is an assertion about what this GPU holds, so an impossible value is a caller bug,
    // not something to clamp: std::max(0.0, NaN) is 0.0, which would silently price a NaN shard as empty.
    if (!std::isfinite(shard_fraction) || shard_fraction < 0.0 || shard_fraction > 1.0)
        return refuse({}, "model",
                      "shard_fraction must be finite and within [0,1] (got " + std::to_string(shard_fraction) +
                          "); a percentage such as 34.1 is a caller error, not a shard",
                      {});
    const double frac = shard_fraction;

    // ---- per-tensor validity, then the two-group footprint.
    uint64_t dense_bytes = 0, expert_q4_bytes = 0, expert_iq_bytes = 0, slack_bytes = 0;
    uint64_t expert_q3_bytes = 0, expert_q2_bytes = 0;
    // The sub-4-bit tiers repack from a decoded disk row into 64-value groups, so one expert tensor without
    // a CPU decoder or with a row that is not 64-aligned takes both tiers away from the whole set.
    std::string sub4_blocker;
    uint32_t n_tensors = 0;
    bool have_experts = false;
    std::string first_untyped_expert;
    std::unordered_set<std::string> seen;
    for (const auto& t : tensors) {
        if (!t.present) return refuse(t.name, role_op(t.role, quant::NativeFormat::VJ_Q8_DP4A),
                                      "tensor missing from the artifact", t.shape);
        if (t.role == quant::TensorRole::Other) continue;  // F32/F16 vectors, no projection format
        if (t.shape.size() != 2) return refuse(t.name, role_op(t.role, quant::NativeFormat::VJ_Q8_DP4A),
                                              "expected a 2-D weight [cols, rows]", t.shape);
        const uint64_t cols = t.shape[0], rows = t.shape[1];
        uint64_t elems = 0;
        if (!element_count(rows, cols, &elems))
            return refuse(t.name, role_op(t.role, quant::NativeFormat::VJ_Q8_DP4A),
                          "shape does not fit a 64-bit element count", t.shape);
        if (cols % 32u != 0) return refuse(t.name, role_op(t.role, quant::NativeFormat::VJ_Q8_DP4A),
                                           "columns are not a multiple of the 32-value quant block", t.shape);
        // An enumeration that lists one tensor twice (tied embedding / output weight under one name) would
        // be counted twice and refuse an artifact that fits.
        if (!seen.insert(t.name).second)
            return refuse(t.name, role_op(t.role, quant::NativeFormat::VJ_Q8_DP4A),
                          "tensor listed twice; the budget counts a tensor once", t.shape);
        if (!disk_supported(t.disk_type))
            return refuse(t.name, role_op(t.role, quant::NativeFormat::VJ_IQ_PACKED),
                          "unsupported GGML disk type " + std::to_string(t.disk_type), t.shape);
        // The loader requires a whole number of the disk type's blocks per row and aborts the process when
        // there is not one (DecoderRegistry::row_bytes returns 0). Checking it here is the difference
        // between a pre-allocation refusal and a signal 6 after the gate said yes.
        if (t.disk_type != kDiskUnspecified) {
            const uint64_t rb = quant::DecoderRegistry::instance().row_bytes(as_disk(t.disk_type), cols);
            if (rb == 0)
                return refuse(t.name, role_op(t.role, quant::NativeFormat::VJ_Q8_DP4A),
                              "row of " + std::to_string(cols) + " values is not a whole number of " +
                                  std::to_string(ggml_type_traits(t.disk_type).block_elems) +
                                  "-value blocks for GGML disk type " + std::to_string(t.disk_type),
                              t.shape);
        }
        const uint64_t r = rows_here(rows, frac);
        const uint64_t exact_r = rows;
        if (is_expert_role(t.role)) {
            have_experts = true;
            if (t.disk_type == kDiskUnspecified) {
                if (first_untyped_expert.empty()) first_untyped_expert = t.name;
            } else {
                const uint64_t iq = tensor_bytes(quant::NativeFormat::VJ_IQ_PACKED, t.disk_type, r, cols);
                if (iq == 0)
                    return refuse(t.name, "GemvIqPacked",
                                  "VJ_IQ_PACKED cannot be sized from GGML disk type " +
                                      std::to_string(t.disk_type),
                                  t.shape);
                if (!add_checked(&expert_iq_bytes, iq))
                    return refuse(t.name, "GemvIqPacked", "expert footprint overflows 64 bits", t.shape);
            }
            if (!add_checked(&expert_q4_bytes, tensor_bytes(quant::NativeFormat::VJ_Q4_DOT8, t.disk_type, r, cols)))
                return refuse(t.name, "GemvQ4Dot8", "expert footprint overflows 64 bits", t.shape);
            if (sub4_blocker.empty()) {
                if (t.disk_type == kDiskUnspecified)
                    sub4_blocker = t.name + " carries no GGML disk type to repack from";
                else if (!quant::sub4_source_supported(as_disk(t.disk_type)))
                    sub4_blocker = t.name + " has no CPU decoder for GGML disk type " + std::to_string(t.disk_type);
                else if (quant::sub4_group_for(rows, cols) == 0)
                    sub4_blocker = t.name + " has " + std::to_string(cols) + "-value rows, not a multiple of 64";
            }
            // Saturate instead of refusing: a set too large for a sub-4-bit tier simply does not take it.
            if (!add_checked(&expert_q3_bytes, tensor_bytes(quant::NativeFormat::VJ_Q3_DOT8, t.disk_type, r, cols)))
                expert_q3_bytes = UINT64_MAX;
            if (!add_checked(&expert_q2_bytes, tensor_bytes(quant::NativeFormat::VJ_Q2_DOT8, t.disk_type, r, cols)))
                expert_q2_bytes = UINT64_MAX;
        } else {
            if (!add_checked(&dense_bytes, tensor_bytes(quant::NativeFormat::VJ_Q8_DP4A, t.disk_type, r, cols)))
                return refuse(t.name, "GemvQ8Dp4a", "dense footprint overflows 64 bits", t.shape);
        }
        // Rounding slack, reported so a caller can see why a nominal fair share was refused.
        if (r != 0 && frac < 1.0) {
            const uint64_t ideal = tensor_bytes(is_expert_role(t.role) ? quant::NativeFormat::VJ_Q4_DOT8
                                                                      : quant::NativeFormat::VJ_Q8_DP4A,
                                                t.disk_type, exact_r, cols);
            const double share = static_cast<double>(ideal) * frac;
            const uint64_t rounded = tensor_bytes(is_expert_role(t.role) ? quant::NativeFormat::VJ_Q4_DOT8
                                                                        : quant::NativeFormat::VJ_Q8_DP4A,
                                                  t.disk_type, r, cols);
            if (static_cast<double>(rounded) > share) {
                const uint64_t over = rounded - static_cast<uint64_t>(share);
                if (!add_checked(&slack_bytes, over)) slack_bytes = UINT64_MAX;
            }
        }
        ++n_tensors;
    }

    // An enumeration that produced nothing is a caller failure, not an empty artifact: approving it hands
    // back a green light to a loader with no tensors to load.
    if (n_tensors == 0) return refuse({}, "model", "no projection tensors were enumerated", {});
    if (wants_moe && !have_experts)
        return refuse({}, "model", "descriptor declares MoE layers but no routed-expert tensor was enumerated", {});

    // ---- one global decision for the routed expert set. An earlier version keyed this off dense+expert and
    // reported a dense-only overrun as an expert problem; the guard below keeps that fixed (a dense part that
    // overruns on its own never moves the routed format) while choosing the tier on the total that the
    // cumulative loop will test.
    quant::NativeFormat expert_fmt = quant::NativeFormat::VJ_Q4_DOT8;
    uint64_t expert_bytes = expert_q4_bytes;
    std::string note;
    // A tier is chosen on what the cumulative check below will actually test, dense + experts: keying it off
    // the expert set alone kept Q4 whenever the experts fitted by themselves, and then refused a model that a
    // smaller tier would have admitted. A dense part that overruns the budget on its own is left at Q4, so the
    // refusal still names the dense tensor rather than blaming the routed format.
    const auto fits = [&](uint64_t experts) {
        uint64_t total = dense_bytes;
        return add_checked(&total, experts) && total <= vram_budget_per_gpu;
    };
    if (have_experts && dense_bytes <= vram_budget_per_gpu && !fits(expert_q4_bytes)) {
        const std::string budget = std::to_string(vram_budget_per_gpu);
        note = "VJ_Q4_DOT8 needs " + std::to_string(expert_q4_bytes) + " B for the routed experts plus " +
               std::to_string(dense_bytes) + " B dense, over the " + budget + " B budget";
        bool chosen = false;
        if (!policy.admit_sub4) {
            note += "; sub-4-bit tiers not admitted";
        } else if (!sub4_blocker.empty()) {
            note += "; sub-4-bit tiers skipped: " + sub4_blocker;
        } else {
            const std::pair<quant::NativeFormat, uint64_t> tiers[] = {
                {quant::NativeFormat::VJ_Q3_DOT8, expert_q3_bytes},
                {quant::NativeFormat::VJ_Q2_DOT8, expert_q2_bytes},
            };
            for (const auto& [fmt, bytes] : tiers) {
                const char* name = fmt == quant::NativeFormat::VJ_Q3_DOT8 ? "VJ_Q3_DOT8" : "VJ_Q2_DOT8";
                // Lossy downward requant: the tier stores fewer bits than the disk format by more than the
                // 1/16 same-class tolerance. Untyped experts already block the sub-4-bit tiers above.
                const bool lossy = expert_iq_bytes != 0 && bytes < expert_iq_bytes - expert_iq_bytes / 16;
                if (lossy && fits(expert_iq_bytes)) {
                    note += std::string("; ") + name + " skipped: lossy below the " + std::to_string(expert_iq_bytes) +
                            " B source and VJ_IQ_PACKED fits";
                    continue;
                }
                if (lossy && !policy.allow_lossy_requant) {
                    note += std::string("; ") + name + " skipped: lossy below the " + std::to_string(expert_iq_bytes) +
                            " B source, allow_lossy_requant is off";
                    continue;
                }
                if (fits(bytes)) {
                    expert_fmt = fmt;
                    expert_bytes = bytes;
                    note += std::string("; chose ") + name + " at " + std::to_string(bytes) + " B";
                    chosen = true;
                    break;
                }
                note += std::string("; ") + name + " needs " + std::to_string(bytes) + " B";
            }
        }
        if (!chosen) {
            if (!first_untyped_expert.empty())
                return refuse(first_untyped_expert, "GemvIqPacked",
                              note + "; this tensor carries no GGML disk type, so VJ_IQ_PACKED cannot be sized "
                                     "for the set",
                              {});
            if (expert_iq_bytes == 0)
                return refuse({}, "GemvIqPacked", note + "; VJ_IQ_PACKED could not be sized for any expert tensor",
                              {});
            expert_fmt = quant::NativeFormat::VJ_IQ_PACKED;
            expert_bytes = expert_iq_bytes;
            note += "; chose VJ_IQ_PACKED at " + std::to_string(expert_iq_bytes) + " B";
        }
    }

    // ---- cumulative budget, reported against the tensor that tips it over.
    uint64_t running = 0;
    for (const auto& t : tensors) {
        if (t.role == quant::TensorRole::Other) continue;
        const uint64_t cols = t.shape[0], rows = t.shape[1];
        const uint64_t r = rows_here(rows, frac);
        const quant::NativeFormat fmt = is_expert_role(t.role) ? expert_fmt : quant::NativeFormat::VJ_Q8_DP4A;
        const uint64_t step = tensor_bytes(fmt, t.disk_type, r, cols);
        if (!add_checked(&running, step))
            return refuse(t.name, role_op(t.role, fmt), "cumulative footprint overflows 64 bits", t.shape);
        if (running > vram_budget_per_gpu)
            return refuse(t.name, role_op(t.role, fmt),
                          "cumulative weights reach " + std::to_string(running) + " B of a " +
                              std::to_string(vram_budget_per_gpu) + " B per-GPU budget" +
                              (note.empty() ? std::string() : " (" + note + ")"),
                          t.shape);
    }

    if (out) {
        out->dense = quant::NativeFormat::VJ_Q8_DP4A;
        out->expert = expert_fmt;
        out->dense_bytes = dense_bytes;
        out->expert_bytes = expert_bytes;
        out->total_bytes = running;
        out->budget_bytes = vram_budget_per_gpu;
        out->slack_bytes = slack_bytes;
        out->n_tensors = n_tensors;
        out->expert_note = note;
    }
    return true;
}

} // namespace vegajet::universal
