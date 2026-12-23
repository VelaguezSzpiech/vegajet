// SPDX-License-Identifier: AGPL-3.0-only
// Mistral 5 Nano (NemoChonk 95B) model description and TP=3 plan over the published Q8_0 + native-MXFP4 GGUF.
//
// 40 blocks: one mixer (32 gated DeltaProduct, 8 sparse MQA) each, 28 with a latent shortcut MoE, 4 with a dense
// FFN, 3-stream wide residual. Block 40 of the GGUF is the built-in MTP draft block.
//
// The plan is exhaustive and strict: every GGUF tensor gets exactly one rule, every split covers its axis exactly
// once across the ranks, and a tensor is replicated only by a rule that names it. Anything else is an error; there
// is no fallback.
//
// Per block two exchanges are needed (partial sums across ranks):
//   X1 after the mixer : mixer output [3072] plus, on MoE blocks, the expert latent partial [768] (the routed path
//                        reads the pre-mixer state, so it runs beside the mixer; RMSNorm of the latent is not
//                        linear, so the latent must be summed before it)
//   X2 after the FFN   : dense / shared-expert output [3072]
#pragma once
#include "core/gguf_reader.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace vegajet::m5n {

inline constexpr uint32_t kRanks = 3, kBlocks = 40, kDim = 3072, kStreams = 3, kVocab = 262144;
inline constexpr uint32_t kGdpHeads = 24, kGdpRanksHeads = 8, kHouseholder = 3, kQkDim = 128, kVDim = 64;
inline constexpr uint32_t kAttnHeads = 16, kAttnDim = 256, kLatentDim = 768, kExpertHidden = 4096, kExpertCount = 512;
inline constexpr uint32_t kDenseHidden = 12288, kMtpBlock = 40;
// "M-M-M*EMEMEM*..." reduced to blocks: mixer 'G' (GDP) or 'A' (sparse attention), ffn 'E' MoE, 'D' dense, '.' none.
inline constexpr char kMixers[kBlocks + 1] = "GGGAGGGAGGGGAGGGGAGGGGAGGGGAGGGGAGGGAGGG";
inline constexpr char kFfns[kBlocks + 1] = "DD.EEE.EEEE.EEEE.EEEE.EEEE.EEEE.EEE.EEDD";

using Split = std::array<uint32_t, kRanks>;
// Even thirds in heads / rows; expert and shared hidden rows 32-aligned (one scale block).
inline constexpr Split kAttnHeadSplit{6, 5, 5};
inline constexpr Split kExpertHiddenSplit{1376, 1376, 1344};
inline constexpr Split kDenseHiddenSplit{4096, 4096, 4096};
inline constexpr Split kVocabSplit{87392, 87392, 87360};

struct Segment {
    uint64_t begin = 0, len = 0;
};
struct TensorRule {
    std::string name;
    std::vector<uint64_t> shape;  // numpy order (outermost first)
    int axis = -1;                // split axis; -1: replicated
    std::array<std::vector<Segment>, kRanks> seg;  // local order = concatenation of the segments
    const char* why = "";         // replicated tensors: the reason
};

struct Plan {
    std::vector<TensorRule> tensors;
    std::array<uint64_t, kRanks> weight_bytes{};  // encoded GGUF bytes per rank
    uint64_t replicated_bytes = 0;                // part of each rank's total that is a copy
    std::string error;
    bool ok() const { return error.empty(); }
};

namespace detail {

// Contiguous split of `axis` by per-rank counts of `unit`-sized items, repeated `reps` times (update-major
// [householder][head][dim] tensors have reps = 3), starting at `base`.
inline void split_into(TensorRule& t, const Split& count, uint64_t unit, uint64_t base = 0, uint32_t reps = 1) {
    uint64_t items = 0;
    for (uint32_t c : count) items += c;
    for (uint32_t r = 0; r < reps; ++r) {
        uint64_t at = base + uint64_t(r) * items * unit;
        for (uint32_t k = 0; k < kRanks; ++k) {
            t.seg[k].push_back({at, count[k] * unit});
            at += count[k] * unit;
        }
    }
}

struct Builder {
    std::vector<TensorRule> out;
    TensorRule& add(const std::string& name, std::vector<uint64_t> shape) {
        out.push_back({name, std::move(shape), -1, {}, ""});
        return out.back();
    }
    void rep(const std::string& name, std::vector<uint64_t> shape, const char* why) { add(name, std::move(shape)).why = why; }
    void split(const std::string& name, std::vector<uint64_t> shape, int axis, const Split& count, uint64_t unit,
               uint32_t reps = 1) {
        TensorRule& t = add(name, std::move(shape));
        t.axis = axis;
        split_into(t, count, unit, 0, reps);
    }
};

}  // namespace detail

inline std::vector<TensorRule> tensor_rules() {
    constexpr Split gdp{kGdpRanksHeads, kGdpRanksHeads, kGdpRanksHeads};
    constexpr uint64_t D = kDim, H = kGdpHeads, R = kHouseholder;
    detail::Builder b;
    b.rep("token_embd.weight", {kVocab, D}, "row lookup on every rank");
    b.rep("output_norm.weight", {D}, "norm");
    b.rep("hc_head_read.weight", {3}, "residual gate");
    b.split("output.weight", {kVocab, D}, 0, kVocabSplit, 1);

    for (uint32_t i = 0; i <= kBlocks; ++i) {
        const bool mtp = i == kMtpBlock;
        const char mixer = mtp ? 'A' : kMixers[i], ffn = mtp ? 'E' : kFfns[i];
        const std::string p = "blk." + std::to_string(i) + ".";
        b.rep(p + "attn_norm.weight", {D}, "norm");
        if (!mtp)
            for (const char* k : {"attn", "ffn"}) {
                if (k[0] == 'f' && ffn == '.') continue;
                b.rep(p + "hc_" + k + "_read.weight", {3}, "residual gate");
                b.rep(p + "hc_" + k + "_write.weight", {3}, "residual gate");
                b.rep(p + "hc_" + k + "_mix.weight", {3, 3}, "residual gate");
            }
        if (mixer == 'G') {
            b.split(p + "attn_q.weight", {H * kQkDim, D}, 0, gdp, kQkDim);
            b.split(p + "attn_k.weight", {R * H * kQkDim, D}, 0, gdp, kQkDim, R);
            b.split(p + "attn_v.weight", {R * H * kVDim, D}, 0, gdp, kVDim, R);
            b.split(p + "attn_gate.weight", {H * kVDim, D}, 0, gdp, kVDim);
            b.split(p + "attn_output.weight", {D, H * kVDim}, 1, gdp, kVDim);
            b.split(p + "ssm_alpha.weight", {H, D}, 0, gdp, 1);
            b.split(p + "ssm_beta.weight", {R * H, D}, 0, gdp, 1, R);
            b.split(p + "ssm_a.weight", {H}, 0, gdp, 1);
            b.split(p + "ssm_dt.bias", {H}, 0, gdp, 1);
            b.split(p + "ssm_norm.weight", {H * kVDim}, 0, gdp, kVDim);
            TensorRule& c = b.add(p + "ssm_conv1d.weight", {H * (kQkDim + R * (kQkDim + kVDim)), 4});
            c.axis = 0;                                        // channels: q | k (update-major) | v (update-major)
            detail::split_into(c, gdp, kQkDim);
            detail::split_into(c, gdp, kQkDim, H * kQkDim, R);
            detail::split_into(c, gdp, kVDim, H * kQkDim * (1 + R), R);
        } else {
            b.split(p + "attn_q.weight", {kAttnHeads * kAttnDim, D}, 0, kAttnHeadSplit, kAttnDim);
            b.split(p + "attn_output.weight", {D, kAttnHeads * kAttnDim}, 1, kAttnHeadSplit, kAttnDim);
            b.rep(p + "attn_k.weight", {kAttnDim, D}, "single KV head");
            b.rep(p + "attn_v.weight", {kAttnDim, D}, "single KV head");
            b.rep(p + "indexer.attn_q_b.weight", {512, D}, "indexer (rank-independent top-k)");
            b.rep(p + "indexer.attn_k.weight", {128, D}, "indexer (rank-independent top-k)");
            b.rep(p + "indexer.proj.weight", {4, D}, "indexer (rank-independent top-k)");
            b.rep(p + "indexer.q_norm.weight", {D}, "norm");
            b.rep(p + "indexer.q_norm.bias", {D}, "norm");
            b.rep(p + "indexer.k_norm.weight", {128}, "norm");
            b.rep(p + "indexer.k_norm.bias", {128}, "norm");
        }
        if (mtp) {
            b.rep(p + "nextn.eh_proj.weight", {D, 2 * D}, "draft input projection");
            b.rep(p + "nextn.enorm.weight", {D}, "norm");
            b.rep(p + "nextn.hnorm.weight", {D}, "norm");
            b.rep(p + "nextn.shared_head_norm.weight", {D}, "norm");
        }
        if (ffn == '.') continue;
        b.rep(p + "ffn_norm.weight", {D}, "norm");
        if (ffn == 'D') {
            b.split(p + "ffn_up.weight", {kDenseHidden, D}, 0, kDenseHiddenSplit, 1);
            b.split(p + "ffn_down.weight", {D, kDenseHidden}, 1, kDenseHiddenSplit, 1);
            continue;
        }
        if (!mtp) b.rep(p + "hc_moe_read.weight", {3}, "residual gate");
        b.rep(p + "ffn_pre_exp_norm.weight", {D}, "norm");
        b.rep(p + "ffn_gate_inp.weight", {kExpertCount, D}, "router (every rank selects the same experts)");
        b.rep(p + "exp_probs_b.bias", {kExpertCount}, "router");
        b.rep(p + "ffn_latent_down.weight", {kLatentDim, D}, "latent projection (2.4M, input of every expert shard)");
        b.rep(p + "ffn_latent_up.weight", {D, kLatentDim}, "latent projection (2.4M, after the latent sum)");
        b.rep(p + "ffn_routed_norm.weight", {kLatentDim}, "norm");
        b.split(p + "ffn_up_shexp.weight", {kExpertHidden, D}, 0, kExpertHiddenSplit, 1);
        b.split(p + "ffn_down_shexp.weight", {D, kExpertHidden}, 1, kExpertHiddenSplit, 1);
        b.split(p + "ffn_up_exps.weight", {kExpertCount, kExpertHidden, kLatentDim}, 1, kExpertHiddenSplit, 1);
        b.split(p + "ffn_down_exps.weight", {kExpertCount, kLatentDim, kExpertHidden}, 2, kExpertHiddenSplit, 1);
    }
    return std::move(b.out);
}

inline Plan make_plan(const GgufFile& g) {
    Plan plan;
    auto fail = [&](const std::string& m) {
        if (plan.error.empty()) plan.error = m;
    };
    if (g.architecture() != "nemochonk") fail("architecture is '" + g.architecture() + "', expected nemochonk");
    plan.tensors = tensor_rules();
    for (const TensorRule& t : plan.tensors) {
        const GgufTensorInfo* info = g.tensor(t.name);
        if (!info) {
            fail("missing tensor " + t.name);
            continue;
        }
        bool same = info->n_dims == t.shape.size();
        for (size_t d = 0; same && d < t.shape.size(); ++d) same = info->ne[t.shape.size() - 1 - d] == t.shape[d];
        if (!same) {
            fail("shape mismatch on " + t.name);
            continue;
        }
        const uint64_t bytes = info->n_bytes();
        if (!bytes) fail("unsupported tensor type on " + t.name);
        if (t.axis < 0) {
            plan.replicated_bytes += bytes;
            for (uint32_t k = 0; k < kRanks; ++k) plan.weight_bytes[k] += bytes;
            continue;
        }
        const uint64_t n = t.shape[size_t(t.axis)];
        std::vector<uint8_t> seen(n, 0);
        for (uint32_t k = 0; k < kRanks; ++k) {
            uint64_t len = 0;
            for (const Segment& s : t.seg[k]) {
                // A column cut through a block codec must fall on a 32-element block.
                const bool columns = size_t(t.axis) + 1 == t.shape.size() && t.shape.size() > 1;
                if (columns && (s.begin % 32 || s.len % 32)) fail("unaligned column split on " + t.name);
                for (uint64_t i = s.begin; i < s.begin + s.len; ++i) {
                    if (i >= n || seen[i]++) {
                        fail("split overlaps or leaves the axis on " + t.name);
                        break;
                    }
                }
                len += s.len;
            }
            plan.weight_bytes[k] += bytes / n * len;
        }
        for (uint8_t v : seen)
            if (!v) {
                fail("split leaves a hole in " + t.name);
                break;
            }
    }
    if (plan.tensors.size() != g.tensors().size())
        fail("GGUF has " + std::to_string(g.tensors().size()) + " tensors, the plan covers " +
             std::to_string(plan.tensors.size()));
    return plan;
}

}  // namespace vegajet::m5n
