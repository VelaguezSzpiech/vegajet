// SPDX-License-Identifier: AGPL-3.0-only
// D08 (X track): Tandem-style split-K attention vs unsplit, and fused draft
// projections vs separate.
//
// The CPU model computes explicit FP32 logits and outputs. Split-K only changes
// the association order of the softmax normalization and weighted-V reduction; the
// per-key dot product and logit values are identical to unsplit. Strict target
// comparison reports bit mismatches and magnitude drift rather than hiding them.
#pragma once
#include "common.hpp"
#include "trial_config.hpp"
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <span>
#include <vector>

namespace vegajet::hy41::trials {

struct AttnCompare {
    uint32_t heads_or_calls = 0;
    uint32_t selected = 0;
    uint32_t splits = 1;
    uint64_t value_bit_diffs = 0;
    uint64_t total_values = 0;
    double max_abs_diff = 0.0;
    double max_rel_diff = 0.0;
    bool logits_identical = true;
    bool finite_output = true;
    bool finite_normalizer = true;
    double normalizer_max_rel_diff = 0.0;
    uint32_t empty_splits = 0;
    bool strict_target_ok = false;
    double exact_fraction = 0.0;
};

// Internal pointer kernels require validated, non-aliasing buffers in selection order.
// Public trial entry below validates extents before running either path.
inline void attn_unsplit(const float* q, const std::vector<uint32_t>& sel, const float* K, const float* V,
                         uint32_t dim, std::vector<float>& out, std::vector<float>* logits_out = nullptr,
                         float* norm_out = nullptr, const float* mask = nullptr, float sink = 0.f) {
    if (!dim || !std::isfinite(sink)) throw std::invalid_argument("attention geometry");
    const size_t L = sel.size();
    const float scale = 1.0f / std::sqrt(float(dim));
    std::vector<float> logits(L);
    for (size_t i = 0; i < L; ++i) {
        const uint32_t id = sel[i];
        const float* k = K + size_t(id) * dim;
        float dot = 0.0f;
        for (uint32_t d = 0; d < dim; ++d) dot += q[d] * k[d];
        logits[i] = dot * scale;
        if (mask) logits[i] += mask[i];
    }
    out.assign(dim, 0.0f);
    float m = sink;
    for (float x : logits) m = std::max(m,x);
    float l = std::exp(sink-m); // sink has zero value
    std::vector<float> acc(dim, 0.0f);
    for (size_t i = 0; i < L; ++i) {
        const float w = std::exp(logits[i] - m);
        l += w;
        const float* v = V + size_t(sel[i]) * dim;
        for (uint32_t d = 0; d < dim; ++d) acc[d] += w * v[d];
    }
    for (uint32_t d = 0; d < dim; ++d) out[d] = acc[d] / l;
    if (logits_out) *logits_out = logits;
    if (norm_out) *norm_out = l; // both paths report max-shifted sum
}

// Split-K: contiguous uneven ranges [L*s/S, L*(s+1)/S), local softmax stats, sequential merge.
inline void attn_split_k(const float* q, const std::vector<uint32_t>& sel, const float* K, const float* V,
                         uint32_t dim, uint32_t splits, std::vector<float>& out,
                         std::vector<float>* logits_out = nullptr, uint32_t* empty_splits_out = nullptr,
                         float* rescaled_norm_out = nullptr, const float* mask = nullptr, float sink = 0.f) {
    if (!dim || !splits || !std::isfinite(sink)) throw std::invalid_argument("attention geometry");
    const size_t L = sel.size();
    const float scale = 1.0f / std::sqrt(float(dim));
    std::vector<float> logits(L);
    for (size_t i = 0; i < L; ++i) {
        const uint32_t id = sel[i];
        const float* k = K + size_t(id) * dim;
        float dot = 0.0f;
        for (uint32_t d = 0; d < dim; ++d) dot += q[d] * k[d];
        logits[i] = dot * scale;
        if (mask) logits[i] += mask[i];
    }
    bool have = false;
    float g_m = -std::numeric_limits<float>::infinity();
    float g_l = 0.0f;
    std::vector<float> g_acc(dim, 0.0f);
    uint32_t empty = 0;
    for (uint32_t s = 0; s < splits; ++s) {
        const size_t start = (L * s) / splits;
        const size_t end = (L * (s + 1u)) / splits;
        if (start >= end) ++empty;
        // Assign the sink to split zero exactly once, even if it has no keys.
        float m = s ? -std::numeric_limits<float>::infinity() : sink;
        for (size_t i=start; i<end; ++i) m = std::max(m,logits[i]);
        if (m == -std::numeric_limits<float>::infinity()) continue;
        float l = s ? 0.f : std::exp(sink-m);
        std::vector<float> acc(dim, 0.0f);
        for (size_t i = start; i < end; ++i) {
            const float w = std::exp(logits[i] - m);
            l += w;
            const float* v = V + size_t(sel[i]) * dim;
            for (uint32_t d = 0; d < dim; ++d) acc[d] += w * v[d];
        }
        if (!have) {
            have = true; g_m = m; g_l = l; g_acc = acc;
        } else {
            const float nm = std::max(g_m, m);
            const float a = std::exp(g_m - nm);
            const float b = std::exp(m - nm);
            g_l = g_l * a + l * b;
            for (uint32_t d = 0; d < dim; ++d) g_acc[d] = g_acc[d] * a + acc[d] * b;
            g_m = nm;
        }
    }
    out.assign(dim, 0.0f);
    if (have && g_l > 0.0f) {
        for (uint32_t d = 0; d < dim; ++d) out[d] = g_acc[d] / g_l;
    }
    if (logits_out) *logits_out = logits;
    if (empty_splits_out) *empty_splits_out = empty;
    // g_l is the merged unnormalized normalizer in the common max scale.
    if (rescaled_norm_out) *rescaled_norm_out = g_l;
}

inline AttnCompare compare_split_attention(std::span<const float> query, const std::vector<uint32_t>& sel,
                                           std::span<const float> keys, std::span<const float> values,
                                           uint32_t dim, uint32_t splits, std::span<const float> masks = {}, float sink = 0.f) {
    if (!dim || query.size()!=dim || keys.size()!=values.size() || keys.size()%dim ||
        (!masks.empty() && masks.size()!=sel.size())) throw std::invalid_argument("attention buffers");
    for (auto id : sel) if (id>=keys.size()/dim) throw std::invalid_argument("attention selection");
    for (auto x : masks) if (std::isnan(x) || x==INFINITY) throw std::invalid_argument("attention mask");
    auto q=query.data(), K=keys.data(), V=values.data(), mask=masks.empty()?nullptr:masks.data();
    std::vector<float> out_u, out_s, log_u, log_s;
    float norm_u = 0.0f, norm_s = 0.0f;
    uint32_t empty = 0;
    attn_unsplit(q, sel, K, V, dim, out_u, &log_u, &norm_u, mask, sink);
    attn_split_k(q, sel, K, V, dim, splits, out_s, &log_s, &empty, &norm_s, mask, sink);
    const size_t L = sel.size();
    const float sum_u=norm_u, sum_s=norm_s;
    AttnCompare c;
    c.heads_or_calls = 1;
    c.selected = uint32_t(L);
    c.splits = splits;
    c.empty_splits = empty;
    c.total_values = dim;
    c.logits_identical = true;
    for (size_t i=0; i<L; ++i) {
        if (!same_bits(log_u[i],log_s[i])) c.logits_identical=false;
        if (!std::isfinite(log_u[i]) && (!mask || mask[i]!=-INFINITY)) c.finite_output=false;
    }
    for (uint32_t d = 0; d < dim; ++d) {
        const float a = out_u[d], b = out_s[d];
        if (!std::isfinite(a) || !std::isfinite(b)) c.finite_output = false;
        if (fbits(a) != fbits(b)) ++c.value_bit_diffs;
        const double diff = std::fabs(double(a) - double(b));
        c.max_abs_diff = std::max(c.max_abs_diff, diff);
        const double denom = std::max(std::fabs(double(a)), 1e-12);
        c.max_rel_diff = std::max(c.max_rel_diff, diff / denom);
    }
    if (L) {
        if (!(std::isfinite(sum_u) && std::isfinite(sum_s) && sum_u > 0.0f && sum_s > 0.0f)) c.finite_normalizer = false;
        else c.normalizer_max_rel_diff = std::fabs(double(sum_u) - double(sum_s)) / double(sum_u);
    }
    c.exact_fraction = c.total_values ? double(c.total_values - c.value_bit_diffs) / double(c.total_values) : 1.0;
    c.strict_target_ok = c.logits_identical && c.finite_output && c.finite_normalizer && c.value_bit_diffs == 0 && same_bits(sum_u,sum_s);
    return c;
}

inline AttnCompare attention_trial(const TrialFlags& flags, std::span<const float> q,
                                   const std::vector<uint32_t>& sel, std::span<const float> k,
                                   std::span<const float> v, uint32_t splits, float sink) {
    return compare_split_attention(q,sel,k,v,uint32_t(q.size()),flags.d08?splits:1,{},sink);
}

// ---- fused draft projections vs separate -------------------------------------
struct FusedProjConfig {
    uint32_t in_dim = 64;
    std::vector<uint32_t> seg_rows;  // e.g. q_a 64 rows, kv_a 160 rows, gate 64 rows
    uint32_t tile_rows = 64;
};

struct ProjectionResourceModel {
    uint64_t launch_count = 0;
    uint64_t weight_bytes = 0;
    uint64_t activation_read_bytes = 0;
    uint64_t workgroups = 0;
    // Logical FP32 traffic only. No register, LDS, spill or occupancy prediction.
};

struct FusedProjectionResult {
    bool outputs_bit_identical = true;
    uint64_t output_values = 0;
    uint64_t bit_diffs = 0;
    uint64_t draft_token_matches = 0, draft_token_total = 0;
    double argmax_agreement = 0.0; // not target acceptance
    ProjectionResourceModel separate, fused;
};

inline ProjectionResourceModel projection_resources(const FusedProjConfig& c, uint32_t total_rows, uint32_t launches) {
    ProjectionResourceModel r;
    r.launch_count = launches;
    r.weight_bytes = uint64_t(total_rows) * c.in_dim * sizeof(float);
    if (!c.tile_rows) throw std::invalid_argument("zero tile");
    r.workgroups = (uint64_t(total_rows) + c.tile_rows - 1u) / c.tile_rows;
    if (launches > 1) {
        r.workgroups=0;
        for (auto rows : c.seg_rows) r.workgroups+=(uint64_t(rows)+c.tile_rows-1)/c.tile_rows;
    }
    r.activation_read_bytes = r.workgroups * c.in_dim * sizeof(float);
    return r;
}

// Separate: one dot pass per segment; fused: concatenates segments into one launch.
// Each output value is the same ascending dot product in both paths. Optional draft
// token check compares argmax of the concatenated outputs (tie to lower id).
inline FusedProjectionResult run_fused_projection(const FusedProjConfig& c,
                                                  const std::vector<float>& input,
                                                  const std::vector<std::vector<float>>& seg_weights,
                                                  uint32_t draft_vocab_rows = 0) {
    FusedProjectionResult res;
    uint32_t total_rows = 0;
    res.outputs_bit_identical=false;
    if (!c.in_dim || !c.tile_rows || c.seg_rows.empty() || input.size()!=c.in_dim ||
        !finite_vec(input) || seg_weights.size()!=c.seg_rows.size()) return res;
    for (size_t i=0; i<c.seg_rows.size(); ++i) {
        const auto rows=c.seg_rows[i];
        if (!rows || rows>UINT32_MAX-total_rows || size_t(rows)*c.in_dim!=seg_weights[i].size() ||
            !finite_vec(seg_weights[i])) return res;
        total_rows+=rows;
    }
    if (draft_vocab_rows>total_rows) return res;
    std::vector<float> out_sep(total_rows), out_fused(total_rows);
    uint32_t row_off = 0;
    for (size_t s = 0; s < c.seg_rows.size(); ++s) {
        const uint32_t rows = c.seg_rows[s];
        const auto& w = seg_weights[s];
        for (uint32_t r = 0; r < rows; ++r) {
            float x = 0.0f;
            const float* wr = w.data() + size_t(r) * c.in_dim;
            for (uint32_t k = 0; k < c.in_dim; ++k) x += wr[k] * input[k];
            out_sep[row_off + r] = x;
        }
        row_off += rows;
    }
    // Fused tiles can cross segment boundaries. Broadcast one input element
    // across the tile, preserving ascending accumulation order for each row.
    std::vector<const float*> tile(std::min(total_rows,c.tile_rows));
    size_t seg=0, row=0;
    for (size_t first=0; first<total_rows; first+=tile.size()) {
        const size_t count=std::min(tile.size(),total_rows-first);
        for (size_t j=0; j<count; ++j) {
            if (row==c.seg_rows[seg]) { ++seg; row=0; }
            tile[j]=seg_weights[seg].data()+row++*c.in_dim;
        }
        for (size_t k=0; k<c.in_dim; ++k) {
            const float x=input[k];
            for (size_t j=0; j<count; ++j) out_fused[first+j]+=tile[j][k]*x;
        }
    }
    if (!finite_vec(out_sep) || !finite_vec(out_fused)) return res;
    res.outputs_bit_identical=true;
    res.output_values = total_rows;
    for (uint32_t r = 0; r < total_rows; ++r)
        if (fbits(out_sep[r]) != fbits(out_fused[r])) { ++res.bit_diffs; res.outputs_bit_identical = false; }
    res.separate = projection_resources(c, total_rows, uint32_t(c.seg_rows.size()));
    res.fused = projection_resources(c, total_rows, 1u);
    if (draft_vocab_rows && draft_vocab_rows <= total_rows) {
        const uint32_t a = argmax_lowest(out_sep.data(), draft_vocab_rows);
        const uint32_t b = argmax_lowest(out_fused.data(), draft_vocab_rows);
        res.draft_token_total = 1;
        res.draft_token_matches = (a == b) ? 1 : 0;
        res.argmax_agreement = res.draft_token_matches ? 1.0 : 0.0;
    }
    return res;
}

}  // namespace vegajet::hy41::trials
