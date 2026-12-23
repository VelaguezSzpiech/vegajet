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

// Stored bits per weight of a GGML disk type (0 when unknown); payload only.
double disk_bpw(uint32_t t) {
    if (t == kDiskUnspecified) return 0.0;
    const GgmlTypeTraits tr = ggml_type_traits(t);
    return tr.block_elems ? 8.0 * tr.block_bytes / tr.block_elems : 0.0;
}

// Bits per weight a native layout stores, payload and per-group scales (guard words excluded). IQ_PACKED keeps
// the disk bits and is never lossy.
double native_bpw(quant::NativeFormat f) {
    switch (f) {
        case quant::NativeFormat::VJ_Q8_DP4A: return 8.5;
        case quant::NativeFormat::VJ_Q4_DOT8: return 4.5;
        case quant::NativeFormat::VJ_Q4_A8: return 5.0;
        case quant::NativeFormat::VJ_Q3_DOT8: return quant::sub4_bpw(quant::NativeFormat::VJ_Q3_DOT8);
        case quant::NativeFormat::VJ_Q2_DOT8: return quant::sub4_bpw(quant::NativeFormat::VJ_Q2_DOT8);
        case quant::NativeFormat::VJ_IQ_PACKED: return 0.0;
    }
    return 0.0;
}

} // namespace

double format_bw_gbs(const FormatPolicy& p, quant::NativeFormat f, uint32_t disk) {
    const std::string name = quant::native_format_name(f);
    const std::string keyed = f == quant::NativeFormat::VJ_IQ_PACKED ? name + "/" + std::to_string(disk) : name;
    for (const auto& [k, v] : p.format_bw_gbs)
        if (k == keyed && v > 0.0) return v;
    const double hbm = p.hbm_gbs > 0.0 ? p.hbm_gbs : 800.0;
    const double istar = p.i_star > 0.0 ? p.i_star : 4.25;
    const quant::DiskQuantType d =
        disk == kDiskUnspecified ? quant::DiskQuantType::F16 : static_cast<quant::DiskQuantType>(disk);
    const double ipb = quant::VramBudgetPlanner::native_inst_per_byte(f, d, false);
    return hbm / std::max(1.0, ipb / istar);
}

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

namespace {
// Owner ruling (2026-12-05): the native 2-bit tier may target VJ_Q2_DOT8 (2.5 bpw) without allow_lossy_requant;
// the crossover law still decides whether it is taken. The ruling names IQ2_XXS (2.0625 bpw), IQ2_XS (2.3125),
// IQ2_S (2.5625), Q2_K and Q2_0 (2.25) under a "<= 2.60 bpw" threshold; Q2_K is 2.625 bpw, so the named list is
// what is implemented, and every >= 3-bit source still needs the opt-in to drop to VJ_Q2_DOT8.
bool native_two_bit_source(uint32_t ggml_type) {
    switch (ggml_type) {
        case 10:  // Q2_K
        case 16:  // IQ2_XXS
        case 17:  // IQ2_XS
        case 22:  // IQ2_S
        case 42:  // Q2_0
            return true;
        default:
            return false;
    }
}
}  // namespace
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
    uint64_t expert_q3_bytes = 0, expert_q2_bytes = 0, expert_q8_bytes = 0;
    // Per candidate format (Q4, Q3, Q2, IQ_PACKED): modelled M=1 streaming seconds for the whole expert set, and
    // whether any tensor would be stored at fewer bits per weight than its disk format (a lossy requant).
    // VJ_Q8_DP4A (8.5 bpw) is the lossless expert tier for 8-bit disk types (Q8_0), which Q4 would requantise
    enum { kQ4 = 0, kQ3 = 1, kQ2 = 2, kIq = 3, kQ8 = 4, kCand = 5 };
    const quant::NativeFormat cand_fmt[kCand] = {quant::NativeFormat::VJ_Q4_DOT8, quant::NativeFormat::VJ_Q3_DOT8,
                                                 quant::NativeFormat::VJ_Q2_DOT8, quant::NativeFormat::VJ_IQ_PACKED,
                                                 quant::NativeFormat::VJ_Q8_DP4A};
    double cand_s[kCand] = {0, 0, 0, 0, 0};
    bool cand_lossy[kCand] = {false, false, false, false, false};
    std::string cand_lossy_tensor[kCand];
    // The sub-4-bit tiers repack from a decoded disk row into 64-value groups, so one expert tensor without
    // a CPU decoder or with a row that is not 64-aligned takes both tiers away from the whole set.
    std::string sub4_blocker;
    uint32_t n_tensors = 0;
    bool have_experts = false;
    bool iq_expert = false;  // some routed expert is stored in an IQ type (2..21, 22, 23, 29: IQ*), not a K / legacy quant
    bool kq_native_types = true;  // every routed expert is Q4_K / Q5_K / Q6_K / Q8_0 / Q4_0 (policy.native_kquant_experts)
    std::string first_untyped_expert;
    std::unordered_set<std::string> seen;
    const bool dense_w4_env = (std::getenv("VEGAJET_DENSE_W4") != nullptr &&
                               std::string(std::getenv("VEGAJET_DENSE_W4")) == "1");
    const bool head_w4_env = (std::getenv("VEGAJET_HEAD_W4") != nullptr &&
                              std::string(std::getenv("VEGAJET_HEAD_W4")) == "1");
    const quant::NativeFormat dense_fmt = dense_w4_env ? quant::NativeFormat::VJ_Q4_DOT8
                                                       : quant::NativeFormat::VJ_Q8_DP4A;
    // VEGAJET_HEAD_W4=1 (also the default under VEGAJET_DENSE_W4=1): the LM head output.weight image is VJ_Q4_DOT8.
    const auto dense_tensor_fmt = [&](const TensorSpec& t) {
        return (head_w4_env && t.role == quant::TensorRole::VocabHead) ? quant::NativeFormat::VJ_Q4_DOT8 : dense_fmt;
    };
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
            const std::string tn = t.disk_type != kDiskUnspecified ? ggml_type_traits(t.disk_type).name : "";
            iq_expert = iq_expert || tn.rfind("IQ", 0) == 0;
            kq_native_types = kq_native_types && (t.disk_type == 12u || t.disk_type == 13u || t.disk_type == 14u ||
                                                  t.disk_type == 8u || t.disk_type == 2u);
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
            if (!add_checked(&expert_q8_bytes, tensor_bytes(quant::NativeFormat::VJ_Q8_DP4A, t.disk_type, r, cols)))
                expert_q8_bytes = UINT64_MAX;
            // Exact precision comparison and the streaming-time model, per tensor.
            const double src_bpw = disk_bpw(t.disk_type);
            for (int c = 0; c < kCand; ++c) {
                const uint64_t b = tensor_bytes(cand_fmt[c], t.disk_type, r, cols);
                cand_s[c] += static_cast<double>(b) / (format_bw_gbs(policy, cand_fmt[c], t.disk_type) * 1e9);
                if (src_bpw > 0.0 && c != kIq && native_bpw(cand_fmt[c]) < src_bpw && !(c == kQ2 && native_two_bit_source(t.disk_type)) && !cand_lossy[c]) {
                    cand_lossy[c] = true;
                    cand_lossy_tensor[c] = t.name;
                }
            }
        } else {
            if (!add_checked(&dense_bytes, tensor_bytes(dense_tensor_fmt(t), t.disk_type, r, cols)))
                return refuse(t.name, "GemvQ8Dp4a", "dense footprint overflows 64 bits", t.shape);
        }
        // Rounding slack, reported so a caller can see why a nominal fair share was refused.
        if (r != 0 && frac < 1.0) {
            const uint64_t ideal = tensor_bytes(is_expert_role(t.role) ? quant::NativeFormat::VJ_Q4_DOT8 : dense_tensor_fmt(t),
                                                t.disk_type, exact_r, cols);
            const double share = static_cast<double>(ideal) * frac;
            const uint64_t rounded = tensor_bytes(is_expert_role(t.role) ? quant::NativeFormat::VJ_Q4_DOT8 : dense_tensor_fmt(t),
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

    // ---- one global decision for the routed expert set, made on dense + experts (the total the cumulative loop
    // tests). A dense part that overruns the budget on its own never moves the routed format: the experts stay at
    // VJ_Q4_DOT8 and the refusal names the dense tensor.
    //
    //   1. Lossless first: a format that stores any expert at fewer bits per weight than its disk type
    //      (native_bpw < disk_bpw, exact) is lossy and is never taken while a lossless format fits; with no
    //      lossless fit it is taken only under policy.allow_lossy_requant, widest first.
    //   2. Crossover law: among lossless formats that fit, the one with the shortest modelled M=1 streaming time
    //      wins, i.e. a wider format is taken only when bw_new / bw_old > bpw_new / bpw_old. Bandwidth per format is
    //      the profile's measured value when present, else bw_hbm / max(1, inst_per_byte / I*). Ties keep
    //      VJ_IQ_PACKED (the disk bytes, no repack).
    quant::NativeFormat expert_fmt = quant::NativeFormat::VJ_Q4_DOT8;
    uint64_t expert_bytes = expert_q4_bytes;
    std::string note;
    const auto fits = [&](uint64_t experts) {
        uint64_t total = dense_bytes;
        return add_checked(&total, experts) && total <= vram_budget_per_gpu;
    };
    if (have_experts && dense_bytes <= vram_budget_per_gpu) {
        const uint64_t cand_bytes[kCand] = {expert_q4_bytes, expert_q3_bytes, expert_q2_bytes, expert_iq_bytes,
                                            expert_q8_bytes};
        bool avail[kCand] = {true, true, true, first_untyped_expert.empty() && expert_iq_bytes != 0, true};
        std::string why_not[kCand];
        if (!policy.admit_sub4) {
            avail[kQ3] = avail[kQ2] = false;
            why_not[kQ3] = why_not[kQ2] = "sub-4-bit tiers not admitted";
        } else if (!sub4_blocker.empty()) {
            avail[kQ3] = avail[kQ2] = false;
            why_not[kQ3] = why_not[kQ2] = "sub-4-bit tiers skipped: " + sub4_blocker;
        }
        if (!avail[kIq])
            why_not[kIq] = !first_untyped_expert.empty() ? first_untyped_expert + " carries no GGML disk type"
                                                         : "cannot be sized";
        // A non-uniform IQ grid has no exact image in a uniform tier, whatever its bits per weight: for IQ-typed
        // routed experts only VJ_IQ_PACKED (the disk blocks, decoded by the per-type vj_vm_moe_iq kernels) is
        // lossless (qcheck: IQ3_XXS -> VJ_Q4_DOT8 9-11 %, -> VJ_Q8_DP4A 0.1-0.6 % relative error). VJ_Q2_DOT8 keeps the
        // owner ruling (native 2-bit sources take it without the lossy opt-in; >= 3-bit sources were marked above),
        // but only as the fallback when VJ_IQ_PACKED does not fit (below).
        if (iq_expert)
            for (int c = 0; c < kCand; ++c)
                if (c != kIq && c != kQ2 && !cand_lossy[c]) {
                    cand_lossy[c] = true;
                    if (cand_lossy_tensor[c].empty()) cand_lossy_tensor[c] = "an IQ-typed routed expert (non-uniform grid)";
                }
        int best = -1;
        for (int c = 0; c < kCand; ++c) {  // lossless candidates that fit, fastest first, ties to IQ_PACKED
            if (!avail[c] || cand_lossy[c] || !fits(cand_bytes[c])) continue;
            if (best < 0 || cand_s[c] < cand_s[best] || (cand_s[c] == cand_s[best] && c == kIq)) best = c;
        }
        // IQ-typed routed experts keep VJ_IQ_PACKED when the law lands on it: the per-type vj_vm_moe_iq kernels
        // (ops/kernels/vj_vm_moe_iq.hip) run them bit-exact at their disk bits, while a "wider" uniform tier is not
        // exact for a non-uniform IQ grid (IQ3_XXS -> VJ_Q4_DOT8 measured 9-11 % relative error on
        // Qwen3.8-Flash-Next experts). Other expert types the law sends to IQ_PACKED (non-IQ disk types the planes
        // stream as stored, which no GemvIqPacked decodes) take the smallest lossless repacked tier that fits instead
        // (Q4_0 -> VJ_Q4_DOT8, Q8_0 -> VJ_Q8_DP4A), never wider than the disk bytes when one qualifies.
        if (best == kIq && !iq_expert) {
            int rep = -1;
            for (int c = 0; c < kCand; ++c)
                if (c != kIq && avail[c] && !cand_lossy[c] && fits(cand_bytes[c]) && cand_bytes[c] <= cand_bytes[kIq] &&
                    (rep < 0 || cand_bytes[c] < cand_bytes[rep]))
                    rep = c;
            // Mixed K-quant experts (Q4_K / Q5_K / Q6_K, Qwen4-35B-A3B UD-Q4_K_XL) have no lossless tier within their
            // disk bytes: then the smallest lossless repacked tier that fits the budget (VJ_Q8_DP4A), wider than the
            // disk but runnable, beats an IQ_PACKED set the engine refuses at attach.
            for (int c = 0; c < kCand; ++c)
                if (c != kIq && avail[c] && !cand_lossy[c] && fits(cand_bytes[c]) &&
                    (rep < 0 || (cand_bytes[rep] > cand_bytes[kIq] && cand_bytes[c] < cand_bytes[rep])))
                    rep = c;
            if (rep >= 0) best = rep;
        }
        // Type-driven expert tier promotion (100% model-agnostic, keyed on the disk type only):
        // - IQ-typed routed experts (non-uniform grid) keep the lossless VJ_IQ_PACKED whenever it fits, in strict
        //   and fast DOT8 mode alike; a uniform requant (VJ_Q4 / Q3 / Q2_DOT8) is taken only when VJ_IQ_PACKED does
        //   not fit, or on the explicit opt-in VEGAJET_FORCE_Q2_DOT8=1.
        //     * Any non-IQ sub-6.5-bpw K-quant experts (Q4_K/Q5_K/Q6_K) promote to VJ_Q4_DOT8 (~1.9x less VRAM & HBM2).
        const bool force_q2 = std::getenv("VEGAJET_FORCE_Q2_DOT8") != nullptr &&
                              std::string(std::getenv("VEGAJET_FORCE_Q2_DOT8")) == "1";
        const bool fast_dot8 = std::getenv("VEGAJET_FAST_DOT8") != nullptr &&
                               std::string(std::getenv("VEGAJET_FAST_DOT8")) == "1";
        // Leave ~12% per-GPU headroom inside the 30.5 GiB KFD slab for KV cache, recurrent state, and workspace.
        const uint64_t arena_weight_cap = (vram_budget_per_gpu * 88ull) / 100ull;
        const auto fits_arena = [&](uint64_t b) { return dense_bytes + b <= arena_weight_cap; };
        if (force_q2 && iq_expert && avail[kQ2] && fits_arena(cand_bytes[kQ2])) {
            best = kQ2;
        } else if (fast_dot8 && iq_expert) {
            if (avail[kIq] && fits(cand_bytes[kIq])) best = kIq;
            else if (avail[kQ4] && !cand_lossy[kQ4] && fits_arena(cand_bytes[kQ4])) best = kQ4;
            else if (avail[kQ2] && !cand_lossy[kQ2] && fits_arena(cand_bytes[kQ2])) best = kQ2;
            else if (avail[kQ3] && !cand_lossy[kQ3] && fits_arena(cand_bytes[kQ3])) best = kQ3;
            else if (policy.allow_lossy_requant && avail[kQ4] && fits_arena(cand_bytes[kQ4])) best = kQ4;
            else if (policy.allow_lossy_requant && avail[kQ3] && fits_arena(cand_bytes[kQ3])) best = kQ3;
            else if (policy.allow_lossy_requant && avail[kQ2] && fits_arena(cand_bytes[kQ2])) best = kQ2;
        } else if (iq_expert && avail[kIq] && fits(cand_bytes[kIq])) {
            best = kIq;
        } else if (fast_dot8 && !iq_expert && avail[kQ4] && fits_arena(cand_bytes[kQ4]) &&
                   cand_bytes[kIq] > 0 && cand_bytes[kIq] < (cand_bytes[kQ8] * 8ull) / 10ull) {
            best = kQ4;
        }
        // In-place K-quant experts (policy.native_kquant_experts, bailingmoe3's vj_ling_kq_* kernels): VJ_IQ_PACKED is
        // lossless and runnable, so a lossy pick (the FAST_DOT8 Q6_K -> VJ_Q4_DOT8 promotion above) or no pick at all
        // gives way to it whenever it fits. A lossless repack the law chose (e.g. VJ_Q8_DP4A that fits) stays.
        bool native_kq_pick = false;
        if (policy.native_kquant_experts && kq_native_types && !iq_expert && avail[kIq] && fits(cand_bytes[kIq]) &&
            (best < 0 || (best != kIq && cand_lossy[best]))) {
            best = kIq;
            native_kq_pick = true;
        }
        bool lossy_pick = false;
        if (best < 0 && policy.allow_lossy_requant)
            for (int c : {kQ4, kQ3, kQ2})  // widest lossy tier that fits
                if (avail[c] && cand_lossy[c] && fits(cand_bytes[c])) { best = c; lossy_pick = true; break; }
        const bool q4_plain = best == kQ4 && !cand_lossy[kQ4];
        if (!q4_plain) {
            const std::string budget = std::to_string(vram_budget_per_gpu);
            note = "dense " + std::to_string(dense_bytes) + " B, budget " + budget + " B";
            for (int c = 0; c < kCand; ++c) {
                note += std::string("; ") + quant::native_format_name(cand_fmt[c]);
                if (!avail[c]) { note += " unavailable (" + why_not[c] + ")"; continue; }
                char t[48];
                std::snprintf(t, sizeof t, ", %.3f ms/token-pass", cand_s[c] * 1e3);
                note += (fits(cand_bytes[c]) ? " fits at " : " needs ") + std::to_string(cand_bytes[c]) + " B" + t;
                if (cand_lossy[c])
                    note += std::string(", lossy (") + cand_lossy_tensor[c] + " loses bits)" +
                            (policy.allow_lossy_requant ? "" : ", allow_lossy_requant is off");
            }
            if (best >= 0) note += std::string("; chose ") + quant::native_format_name(cand_fmt[best]) +
                                   (lossy_pick ? " (lossy, opted in)" : "") +
                                   (native_kq_pick ? " (in-place K-quant experts: lossless, native kernels)" : "");
        }
        if (best >= 0) {
            expert_fmt = cand_fmt[best];
            expert_bytes = cand_bytes[best];
        } else if (best == -2) {
            // Already selected VJ_Q4_A8 under VEGAJET_FAST_DOT8=1
        } else if (!first_untyped_expert.empty()) {
            return refuse(first_untyped_expert, "GemvIqPacked",
                          note + "; this tensor carries no GGML disk type, so VJ_IQ_PACKED cannot be sized for the set",
                          {});
        } else {
            // Nothing fits: size with the smallest available lossless format so the cumulative refusal below names
            // the tensor that tips the budget, with every candidate listed in the note.
            int smallest = -1;
            for (int c = 0; c < kCand; ++c)
                if (avail[c] && !cand_lossy[c] && (smallest < 0 || cand_bytes[c] < cand_bytes[smallest])) smallest = c;
            if (smallest < 0) {
                return refuse({}, "GemvIqPacked", note + "; no lossless format is available for the expert set", {});
            }
            expert_fmt = cand_fmt[smallest];
            expert_bytes = cand_bytes[smallest];
        }
    }

    // ---- cumulative budget, reported against the tensor that tips it over.
    uint64_t running = 0;
    for (const auto& t : tensors) {
        if (t.role == quant::TensorRole::Other) continue;
        const uint64_t cols = t.shape[0], rows = t.shape[1];
        const uint64_t r = rows_here(rows, frac);
        const quant::NativeFormat fmt = is_expert_role(t.role) ? expert_fmt : dense_tensor_fmt(t);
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
        out->dense = dense_fmt;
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
