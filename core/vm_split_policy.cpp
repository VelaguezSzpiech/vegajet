// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_split_policy.hpp"

#include "core/tp_shares.hpp"

#include <algorithm>
#include <cstdlib>

namespace vegajet::vmsplit {

namespace {

std::vector<double> weights_of(const Context& c) {
    if (c.weights.size() == c.tp) return c.weights;
    return std::vector<double>(c.tp, 1.0 / double(std::max(c.tp, 1u)));
}

std::vector<shard::Range> scale(const std::vector<shard::Range>& r, uint64_t k) {
    std::vector<shard::Range> o;
    for (const auto& x : r) o.push_back({x.begin * k, x.end * k});
    return o;
}

// the layer-relative role: "blk.12.ffn_down_exps.weight" -> "ffn_down_exps.weight"
std::string role_of(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return name;
    const size_t dot = name.find('.', 4);
    return dot == std::string::npos ? name : name.substr(dot + 1);
}

bool starts(const std::string& s, const char* p) { return s.rfind(p, 0) == 0; }

}  // namespace

bool head_ranges(const Context& c, std::vector<shard::Range>* q, std::vector<shard::Range>* kv, std::string* why) {
    const auto& D = *c.dims;
    const uint32_t kvh = D.n_kv_heads ? D.n_kv_heads : D.n_q_heads;
    q->clear();
    kv->clear();
    tpshare::QkvSplit s;
    std::string sw;
    if (tpshare::split_q_kv(D.n_q_heads, kvh, weights_of(c), &s, &sw)) {
        uint64_t qa = 0, ka = 0;
        for (uint32_t t = 0; t < c.tp; ++t) {
            q->push_back({qa, qa + s.q[t]});
            kv->push_back({ka, ka + s.kv[t]});
            qa += s.q[t];
            ka += s.kv[t];
        }
        return true;
    }
    // Fewer KV heads than ranks (24q / 2kv at TP=3): split the query heads, and give each rank the KV heads that
    // cover its query heads -- a KV head on a rank boundary is replicated (its cache lives on both ranks). The flash
    // descriptor's head offset (VjVmFlashDesc::reserved) maps a local query head to its local KV head.
    if (!kvh || D.n_q_heads % kvh || D.n_q_heads < c.tp) {
        if (why) *why = sw;
        return false;
    }
    const uint32_t group = D.n_q_heads / kvh;
    const auto qs = tpshare::split_heads_weighted(D.n_q_heads, weights_of(c));
    uint64_t qa = 0;
    for (uint32_t t = 0; t < c.tp; ++t) {
        const uint64_t qb = qa + qs[t];
        q->push_back({qa, qb});
        kv->push_back(qb > qa ? shard::Range{qa / group, (qb - 1) / group + 1} : shard::Range{0, 0});
        qa = qb;
    }
    return true;
}

std::vector<shard::Range> ff_ranges(const Context& c, uint64_t ff) {
    return tpshare::plan_rows(ff, 0, weights_of(c), std::max(c.ff_unit, 1u), 0).ranges;
}

Split split_for(const Context& c, const std::string& name, uint64_t rows, uint64_t cols, bool vector) {
    Split s;
    if (c.tp <= 1 || vector) {
        s.why = c.tp <= 1 ? "TP=1" : "vector: replicated";
        if (c.tp <= 1 && !vector) {
            s.mode = Mode::Rows;
            s.ranges = {{0, rows}};
        }
        return s;
    }
    const std::string r = role_of(name);
    const auto& D = *c.dims;
    // replicated: the router (every rank needs every expert's logit), the head and the embedding
    if (starts(r, "ffn_gate_inp") || starts(r, "exp_probs_b") || r == "output.weight" || r == "token_embd.weight") {
        s.why = "replicated (router / head / embedding)";
        return s;
    }
    std::vector<shard::Range> qh, kvh;
    std::string hw;
    const bool heads_ok = D.n_q_heads && head_ranges(c, &qh, &kvh, &hw);
    if (r == "attn_q.weight" || r == "attn_gate.weight" || r == "attn_k.weight" || r == "attn_v.weight" ||
        r == "attn_output.weight") {
        // only GQA / SWA layers split by heads; MLA (shared latent) and the others have no defined TP split yet
        int32_t layer = -1;
        if (name.rfind("blk.", 0) == 0) layer = std::atoi(name.c_str() + 4);
        const bool gqa_layer = c.desc && layer >= 0 && size_t(layer) < c.desc->mixer.size() &&
                               (c.desc->mixer[size_t(layer)] == blueprint::Mixer::Gqa ||
                                c.desc->mixer[size_t(layer)] == blueprint::Mixer::Swa);
        const bool swa_heads = c.desc && layer >= 0 && size_t(layer) < c.desc->mixer.size() &&
                               c.desc->mixer[size_t(layer)] == blueprint::Mixer::Swa && D.swa_kv_heads &&
                               D.swa_kv_heads != D.n_kv_heads;
        if (!gqa_layer || swa_heads) {
            s.mode = Mode::Rows;
            s.ranges = shard::split_rows(rows, weights_of(c), shard::kRowUnit);
            s.gap = true;
            s.why = std::string("no TP split defined for ") + (gqa_layer ? "SWA heads" : "a non-GQA") + " attention projection";
            return s;
        }
        if (!heads_ok) {
            s.mode = Mode::Rows;
            s.ranges = shard::split_rows(rows, weights_of(c), shard::kRowUnit);
            s.gap = true;
            s.why = "attention heads cannot be split at this TP: " + hw;
            return s;
        }
        const bool kv = r == "attn_k.weight" || r == "attn_v.weight";
        const uint32_t heads = kv ? (D.n_kv_heads ? D.n_kv_heads : D.n_q_heads) : D.n_q_heads;
        const uint64_t width = r == "attn_output.weight" ? cols : rows;  // per-head width of the split dimension
        if (width % heads) {
            s.mode = Mode::Rows;
            s.ranges = shard::split_rows(rows, weights_of(c), shard::kRowUnit);
            s.gap = true;
            s.why = r + ": " + std::to_string(width) + " is not a whole number of " + std::to_string(heads) + " heads";
            return s;
        }
        s.mode = r == "attn_output.weight" ? Mode::Cols : Mode::Rows;
        s.ranges = scale(kv ? kvh : qh, width / heads);
        if (s.mode == Mode::Cols)
            for (const auto& x : s.ranges)
                if (x.begin % std::max(c.attn_out_block, 1u) || x.end % std::max(c.attn_out_block, 1u)) {
                    s.mode = Mode::Rows;
                    s.ranges = shard::split_rows(rows, weights_of(c), shard::kRowUnit);
                    s.gap = true;
                    s.why = "attn_output head slices are not aligned to its " + std::to_string(c.attn_out_block) +
                            "-element disk block";
                    return s;
                }
        s.why = r == "attn_output.weight" ? "input columns of the local query heads" : "whole heads";
        return s;
    }
    const bool up = starts(r, "ffn_gate.") || starts(r, "ffn_up.") || starts(r, "ffn_gate_exps") ||
                    starts(r, "ffn_up_exps") || starts(r, "ffn_gate_shexp") || starts(r, "ffn_up_shexp");
    const bool down = starts(r, "ffn_down.") || starts(r, "ffn_down_exps") || starts(r, "ffn_down_shexp");
    if (up || down) {
        const uint64_t ff = up ? rows : cols;
        s.ranges = ff_ranges(c, ff);
        s.mode = up ? Mode::Rows : Mode::Cols;
        s.why = up ? "FF rows" : "input columns of the local FF rows";
        return s;
    }
    s.mode = Mode::Rows;
    s.ranges = shard::split_rows(rows, weights_of(c), shard::kRowUnit);
    s.gap = true;
    s.why = "no TP split defined for " + r + " (32-row output cut)";
    return s;
}

}  // namespace vegajet::vmsplit
