// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_split_policy.hpp"

#include "core/ds41_woa_tp3.hpp"
#include "core/tp_shares.hpp"
#include "core/vm_plan_audit.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace vegajet::vmsplit {

namespace {

std::vector<double> weights_of(const Context& c) {
    if (c.weights.size() == c.tp) return c.weights;
    return std::vector<double>(c.tp, 1.0 / double(std::max(c.tp, 1u)));
}

// Match weights_of's implicit equal split. Reject malformed explicit rank shares
// before either head allocator can round them into a usable-looking partition.
bool explicit_weights_ok(const Context& c, std::string* why) {
    if (c.weights.size() != c.tp) return true;
    for (size_t t = 0; t < c.weights.size(); ++t)
        if (!std::isfinite(c.weights[t]) || !(c.weights[t] > 0.0)) {
            if (why) *why = "rank " + std::to_string(t) + " has a non-positive or non-finite weight";
            return false;
        }
    return true;
}

bool kv_heads_optional(const Context& c) {
    if (!c.desc || c.desc->mixer.empty()) return false;
    for (const auto m : c.desc->mixer)
        if (m == blueprint::Mixer::Gqa || m == blueprint::Mixer::Swa) return false;
    return true;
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

constexpr int32_t kNoLayer = -1;       // the name carries no layer ("output.weight")
constexpr int32_t kBadLayer = -2;      // "blk." prefix with a malformed, signed, padded or overflowing layer id

// Strict "blk.<canonical decimal>.": digits only, no sign/space/leading zero, terminated by '.', within int32.
int32_t layer_of(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return kNoLayer;
    size_t i = 4;
    uint64_t v = 0;
    const size_t b = i;
    while (i < name.size() && name[i] >= '0' && name[i] <= '9') {
        v = v * 10 + uint64_t(name[i] - '0');
        if (v > uint64_t(INT32_MAX)) return kBadLayer;
        ++i;
    }
    if (i == b || i >= name.size() || name[i] != '.') return kBadLayer;
    if (name[b] == '0' && i - b > 1) return kBadLayer;
    return int32_t(v);
}

// The mixer of a tensor's layer. known = false when the name carries no layer or the description has no per-layer
// list, in which case only the unambiguous role names (ssm_*, attn_q_b, ...) pick the family.
blueprint::Mixer mixer_of(const Context& c, int32_t layer, bool* known) {
    *known = c.desc && layer >= 0 && size_t(layer) < c.desc->mixer.size();
    return *known ? c.desc->mixer[size_t(layer)] : blueprint::Mixer::Gqa;
}

uint64_t block_unit(const Context& c) { return std::max(c.attn_out_block, 1u); }

// A K-split consumer keeps whole disk blocks of its input columns: core/vm_weight_upload.cpp refuses the rest.
bool block_aligned(const std::vector<shard::Range>& r, uint64_t block) {
    return std::all_of(r.begin(), r.end(), [block](const shard::Range& x) {
        return x.begin % block == 0 && x.end % block == 0;
    });
}

// GDN geometry and head plan: K groups by bandwidth, each owning gdn_v_heads / gdn_k_groups V heads.
struct GdnPlan {
    uint32_t nk = 0, nv = 0, dk = 0, dv = 0, per = 0;
    std::vector<shard::Range> kg;               // per rank: its K groups
    std::vector<std::vector<shard::Range>> vh;  // per rank: its V head bands
};

bool fill_gdn(const Context& c, GdnPlan* g, std::string* why) {
    const auto& D = *c.dims;
    g->nk = D.gdn_k_groups;
    g->nv = D.gdn_v_heads;
    g->dk = D.gdn_k_dim;
    g->dv = D.gdn_v_dim;
    g->kg.clear();
    g->vh.clear();
    if (!g->nk || !g->nv || !g->dk || !g->dv) {
        if (why) *why = "no GDN geometry (ssm.group_count / ssm.time_step_rank / ssm.state_size / ssm.inner_size)";
        return false;
    }
    if (g->nv % g->nk) {
        if (why)
            *why = std::to_string(g->nv) + " V heads are not a multiple of " + std::to_string(g->nk) +
                   " K groups: a V head belongs to exactly one group";
        return false;
    }
    g->per = g->nv / g->nk;
    if (c.tp <= 1) {
        g->kg.push_back({0, g->nk});
        g->vh.push_back({{0, g->nv}});
        return true;
    }
    std::vector<shard::GdnShard> sh;
    std::string w;
    if (!shard::split_gdn_heads(g->nk, g->nv, weights_of(c), &sh, &w)) {
        if (why) *why = w;
        return false;
    }
    for (const auto& s : sh) {
        if (s.k_groups.size() == 0) {
            if (why)
                *why = std::to_string(g->nk) + " K groups cannot cover " + std::to_string(c.tp) +
                       " ranks: a group held by two ranks would have its V channels summed twice by the block "
                       "AllReduce, so the geometry is refused instead of replicated";
            g->kg.clear();
            g->vh.clear();
            return false;
        }
        g->kg.push_back(s.k_groups);
        // V head h lives in K group h % n_k_groups, so the V heads of a contiguous group band are one contiguous
        // band per V slot: per slots of them, in V head order.
        std::vector<shard::Range> v;
        for (uint32_t slot = 0; slot < g->per; ++slot)
            v.push_back({uint64_t(slot) * g->nk + s.k_groups.begin, uint64_t(slot) * g->nk + s.k_groups.end});
        g->vh.push_back(v);
    }
    return true;
}

// The V head bands of one rank as element ranges of width unit (1 for a per-head scalar, v_dim for v rows).
std::vector<shard::Range> v_bands(const GdnPlan& g, uint32_t rank, uint64_t unit) {
    std::vector<shard::Range> p;
    if (rank >= g.vh.size()) return p;
    for (const auto& b : g.vh[rank]) p.push_back({b.begin * unit, b.end * unit});
    return p;
}

// attn_qkv rows of one rank: [q | k | v | gate], each block at its global head offset.
std::vector<shard::Range> qkv_bands(const GdnPlan& g, uint32_t rank, bool gate) {
    std::vector<shard::Range> p;
    if (rank >= g.kg.size()) return p;
    const uint64_t qk = uint64_t(g.nk) * g.dk;
    const uint64_t vbase = 2 * qk;
    const uint64_t gbase = vbase + uint64_t(g.nv) * g.dv;
    p.push_back({g.kg[rank].begin * g.dk, g.kg[rank].end * g.dk});
    p.push_back({qk + g.kg[rank].begin * g.dk, qk + g.kg[rank].end * g.dk});
    for (const auto& b : g.vh[rank]) p.push_back({vbase + b.begin * g.dv, vbase + b.end * g.dv});
    if (gate)
        for (const auto& b : g.vh[rank]) p.push_back({gbase + b.begin * g.dv, gbase + b.end * g.dv});
    return p;
}

}  // namespace

std::vector<shard::Range> Split::of_rank(uint32_t rank) const {
    if (!pieces.empty()) return rank < pieces.size() ? pieces[rank] : std::vector<shard::Range>{};
    if (mode == Mode::Replicate || rank >= ranges.size()) return {};
    return {ranges[rank]};
}

bool head_ranges(const Context& c, std::vector<shard::Range>* q, std::vector<shard::Range>* kv, std::string* why) {
    const auto& D = *c.dims;
    q->clear();
    kv->clear();
    if (!D.n_kv_heads && !kv_heads_optional(c)) {
        if (why) *why = "attention.head_count_kv is absent but GQA / SWA layers require it";
        return false;
    }
    if (!explicit_weights_ok(c, why)) return false;
    const uint32_t kvh = D.n_kv_heads ? D.n_kv_heads : D.n_q_heads;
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

bool gdn_heads(const Context& c, GdnHeads* out, std::string* why) {
    if (!out) {
        if (why) *why = "no output";
        return false;
    }
    GdnPlan g;
    out->k_groups.clear();
    out->v_heads.clear();
    if (!fill_gdn(c, &g, why)) return false;
    out->n_k_groups = g.nk;
    out->n_v_heads = g.nv;
    out->k_dim = g.dk;
    out->v_dim = g.dv;
    out->k_groups = g.kg;
    out->v_heads = g.vh;
    return true;
}

// Whole contiguous query-head ranges of an MLA layer that has n_heads query heads.
bool mla_heads_n(const Context& c, uint32_t n_heads, std::vector<shard::Range>* q, std::string* why) {
    q->clear();
    if (!n_heads) {
        if (why) *why = "no query heads (attention.head_count)";
        return false;
    }
    if (c.tp <= 1) {
        q->push_back({0, n_heads});
        return true;
    }
    if (n_heads < c.tp) {
        if (why) *why = std::to_string(n_heads) + " query heads cannot cover " + std::to_string(c.tp) + " ranks";
        return false;
    }
    if (!explicit_weights_ok(c, why)) return false;
    *q = shard::split_heads(n_heads, weights_of(c));
    for (const auto& h : *q)
        if (h.size() == 0) {
            if (why) *why = "a rank would own no query head";
            q->clear();
            return false;
        }
    return true;
}

namespace {

// Query heads of one layer from the per-layer description (Description::q_heads). An empty list (or no description)
// is a uniform model: the global dims.n_q_heads applies. With a non-empty list the layer must index it; a malformed
// layer id, a missing layer or a layer beyond the list is incomplete metadata: false. A zero entry or one above the
// global width is invalid too.
bool layer_q_heads(const Context& c, int32_t layer, uint32_t* n, std::string* why) {
    *n = c.dims->n_q_heads;
    // no description or an empty list = uniform model: the global width applies to every layer
    if (!c.desc || c.desc->q_heads.empty()) return layer != kBadLayer;
    // a per-layer list exists: the layer must be a valid index into it, else the metadata is incomplete
    if (layer < 0 || size_t(layer) >= c.desc->q_heads.size()) {
        if (why)
            *why = layer == kBadLayer ? "malformed layer id in tensor name"
                   : layer < 0        ? "per-layer query heads declared but the tensor name has no layer"
                                      : "layer " + std::to_string(layer) + " is outside the per-layer query-head list (" +
                                            std::to_string(c.desc->q_heads.size()) + " entries)";
        return false;
    }
    const uint32_t h = c.desc->q_heads[size_t(layer)];
    if (!h || (c.dims->n_q_heads && h > c.dims->n_q_heads)) {
        if (why)
            *why = "layer " + std::to_string(layer) + " declares " + std::to_string(h) +
                   " query heads, outside 1.." + std::to_string(c.dims->n_q_heads);
        return false;
    }
    *n = h;
    return true;
}

}  // namespace

bool mla_heads(const Context& c, std::vector<shard::Range>* q, std::string* why) {
    if (!q) {
        if (why) *why = "no output";
        return false;
    }
    return mla_heads_n(c, c.dims->n_q_heads, q, why);
}

Split split_for(const Context& c, const std::string& name, uint64_t rows, uint64_t cols, bool vector) {
    Split s;
    // a 1-D tensor (a per-head vector, a bias, a norm): its element count is rows, split by element, never by row
    const bool vec = vector || cols <= 1;
    if (c.tp <= 1) {
        s.why = "TP=1";
        if (!vec) {
            s.mode = Mode::Rows;
            s.ranges.push_back({0, rows});
        }
        return s;
    }
    const std::string r = role_of(name);
    const auto& D = *c.dims;
    const uint32_t tp = c.tp;
    // the cut a gap falls back to: 32-row output ranges, reported, never silent
    const auto gap = [&](const std::string& why) {
        s.mode = Mode::Rows;
        s.k_family = KFamily::None;
        s.ranges = shard::split_rows(rows, weights_of(c), shard::kRowUnit);
        s.pieces.clear();
        s.gap = true;
        s.why = why;
        return s;
    };
    const int32_t layer = layer_of(name);
    if (layer == kBadLayer) return gap("malformed layer id in tensor name " + name);
    bool known = false;
    const blueprint::Mixer mx = mixer_of(c, layer, &known);
    const bool gdn_layer = known && mx == blueprint::Mixer::Gdn;
    const bool mla_layer = known && mx == blueprint::Mixer::Mla;

    // ---- VJ_DS41_WOA_TP3: wo_a rows / wo_b K columns as the same per-group 32-aligned R strips on every rank
    if (c.woa_R && c.woa_groups && (r == "attn_o_a.weight" || r == "attn_o_b.weight")) {
        const bool a_side = r == "attn_o_a.weight";
        const uint64_t axis = uint64_t(c.woa_groups) * c.woa_R;
        if ((a_side ? rows : cols) != axis) return gap(r + ": " + std::to_string(a_side ? rows : cols) + " is not groups x R = " +
                                                         std::to_string(axis) + " (VJ_DS41_WOA_TP3)");
        s.pieces.assign(tp, {});
        const std::vector<double> woa_w = weights_of(c);
        for (uint32_t rk = 0; rk < tp; ++rk) {
            for (const auto& sp : woa_tp3::strips_weighted(c.woa_groups, c.woa_R, tp, rk, woa_w))
                s.pieces[rk].push_back({sp.begin, sp.end});
            if (s.pieces[rk].empty()) { s.pieces.clear(); return gap(r + ": a rank gets no 32-unit R strip (VJ_DS41_WOA_TP3)"); }
        }
        s.mode = a_side ? Mode::Rows : Mode::Cols;
        if (!a_side) s.k_family = KFamily::Head;
        for (uint32_t rk = 0; rk < tp; ++rk) s.ranges.push_back({s.pieces[rk].front().begin, s.pieces[rk].back().end});  // hull
        s.why = a_side ? "wo_a rows: this rank's 32-aligned R strip of every group (whole-image-per-rank native FP8)"
                       : "wo_b input columns: the same R strips (partial sums, one AllReduce)";
        return s;
    }
    // ---- replicated: the router (every rank needs every expert's logit) and the output head / embedding
    if (starts(r, "ffn_gate_inp") || starts(r, "exp_probs_b") || r == "output.weight" || r == "token_embd.weight") {
        s.why = "replicated (router / head / embedding)";
        return s;
    }
    // ---- replicated: a selection every rank must agree on, and the stream mixers. None of their output is summed
    // by the block AllReduce, which is what lets them be computed redundantly instead of split.
    if (starts(r, "indexer.") || starts(r, "indexer_")) { VJ_AUDIT_AT(
                    vmaudit::active, "replicated_mixer", "starts(r, \"indexer.\") || starts(r, \"indexer_\")",
                    "replicated", "rank-local indexer with common global top-k", layer, r);
        s.why = "replicated: the indexer only ranks keys and IndexerTopK must select the same keys on every rank "
                "(a split would need its scores reduced before the top-k)";
        return s;
    }
    if (starts(r, "hc_") || starts(r, "output_hc_") || starts(r, "nextn.hc_head_")) { VJ_AUDIT_AT(
                    vmaudit::active, "replicated_mixer", "starts(r, \"hc_\") || starts(r, \"output_hc_\") || starts(r, \"nextn.hc_head_\")",
                    "replicated", "sharded hyper-connection stream", layer, r);
        s.why = "replicated: the hyper-connection mix runs on the replicated hc x d stream stack, and HcReduce writes "
                "that stack whole";
        return s;
    }
    if (starts(r, "ple_") || r == "per_layer_token_embd.weight") { VJ_AUDIT_AT(
                    vmaudit::active, "replicated_mixer", "starts(r, \"ple_\") || r == \"per_layer_token_embd.weight\"",
                    "replicated", "sharded PLE stream", layer, r);
        s.why = "replicated: the PLE gate adds the full-width per-layer input to the replicated stream";
        return s;
    }
    if (starts(r, "engram_")) { VJ_AUDIT_AT(vmaudit::active, "replicated_mixer", "starts(r, \"engram_\")",
                    "replicated", "sharded Engram stream", layer, r);
        s.why = "replicated: EngramDelta adds its keys and values into the replicated hc stream stack";
        return s;
    }
    if (r == "attn_q_a.weight" || r == "attn_q_a_norm.weight" || r == "attn_kv_a_mqa.weight" ||
        r == "attn_kv_a_norm.weight") { VJ_AUDIT_AT(vmaudit::active, "replicated_mixer",
                    "r is attn_q_a.weight, attn_q_a_norm.weight, attn_kv_a_mqa.weight, or attn_kv_a_norm.weight",
                    "replicated single shared KV latent", "share latent computation without redundant projection", layer, r);
        s.why = "replicated: the MLA latent (q_a / kv_a and their norms) is the one shared KV head, and every rank "
                "needs the same low-rank basis for its q_b head slice";
        return s;
    }
    if (r == "ssm_norm.weight") {
        s.why = "replicated: one per-channel gamma shared by every V head";
        return s;
    }

    // ---- KDA (bailingmoe3): by head. One K group per V head (32 x 128 at Ling-3.2-Air), separate q / k / v / f_a /
    // g_a projections and depthwise convs of 128 channels per head, a per-channel dt_bias, a per-head ssm_a / beta.
    // vj_kda_recur_chunk_kernel runs this rank's heads only (d_inner = gridDim.x * 128); attn_output is cut on the
    // same head columns and summed by the block's ArTile.
    if (known && mx == blueprint::Mixer::Kda &&
        (starts(r, "ssm_") || r == "attn_q.weight" || r == "attn_k.weight" || r == "attn_v.weight" ||
         r == "attn_output.weight")) {
        GdnPlan g;
        std::string why;
        if (!fill_gdn(c, &g, &why)) return gap("KDA " + r + ": " + why);
        if (g.per != 1 || g.dk != g.dv) return gap("KDA " + r + ": not one square 128-channel state per head");
        const uint64_t ch = uint64_t(g.nv) * g.dv;
        const auto bands = [&](uint64_t unit) {
            for (uint32_t t = 0; t < tp; ++t) s.pieces.push_back(v_bands(g, t, unit));
        };
        if (r == "ssm_a" || r == "ssm_dt.bias") {
            const uint64_t unit = r == "ssm_a" ? 1 : g.dv;
            if (rows != uint64_t(g.nv) * unit)
                return gap(r + " has " + std::to_string(rows) + " elements, expected " +
                           std::to_string(uint64_t(g.nv) * unit));
            s.mode = Mode::Vector;
            bands(unit);
            s.why = r == "ssm_a" ? "one scalar per KDA head" : "dt_bias channels of this rank's KDA heads";
            return s;
        }
        if (r == "attn_q.weight" || r == "attn_k.weight" || r == "attn_v.weight" || r == "ssm_f_a.weight" ||
            r == "ssm_g_a.weight" || r == "ssm_conv1d_q.weight" || r == "ssm_conv1d_k.weight" ||
            r == "ssm_conv1d_v.weight" || r == "ssm_beta.weight") {
            const uint64_t unit = r == "ssm_beta.weight" ? 1 : g.dv;
            if (rows != uint64_t(g.nv) * unit)
                return gap(r + " has " + std::to_string(rows) + " rows, expected " + std::to_string(uint64_t(g.nv) * unit) +
                           " (KDA heads x " + std::to_string(unit) + ")");
            s.mode = Mode::Rows;
            bands(unit);
            s.why = "rows of this rank's KDA heads";
            return s;
        }
        if (r == "attn_output.weight") {
            if (cols != ch)
                return gap(r + " has " + std::to_string(cols) + " input columns, expected " + std::to_string(ch));
            bands(g.dv);
            for (const auto& pc : s.pieces)
                if (!block_aligned(pc, block_unit(c))) {
                    s.pieces.clear();
                    return gap("KDA attn_output head columns are not aligned to its " + std::to_string(block_unit(c)) +
                               "-element disk block");
                }
            s.mode = Mode::Cols;
            s.k_family = KFamily::Head;
            s.why = "input columns of this rank's KDA heads: partial sums, summed by the block's ArTile";
            return s;
        }
        return gap("no KDA TP split defined for " + r);
    }

    // ---- 1-D vectors: the GDN per-head scalars and the MLA sinks follow their heads
    if (vec) {
        if (r == "ssm_dt.bias" || r == "ssm_a") {
            GdnPlan g;
            std::string why;
            if (!fill_gdn(c, &g, &why)) return gap("GDN vector " + r + ": " + why);
            if (rows != g.nv)
                return gap(r + " has " + std::to_string(rows) + " elements, expected one per V head (" +
                           std::to_string(g.nv) + ")");
            s.mode = Mode::Vector;
            for (uint32_t t = 0; t < tp; ++t) s.pieces.push_back(v_bands(g, t, 1));
            s.why = "one scalar per V head: this rank's V head bands";
            return s;
        }
        if (r == "attn_sinks.weight") {
            std::vector<shard::Range> q;
            std::string why;
            uint32_t nh = 0;
            if (!layer_q_heads(c, layer, &nh, &why) || !mla_heads_n(c, nh, &q, &why))
                return gap("MLA sinks: " + why);
            if (rows != nh)
                return gap(r + " has " + std::to_string(rows) + " sinks, expected one per query head (" +
                           std::to_string(nh) + ")");
            s.mode = Mode::Vector;
            s.ranges = q;
            s.why = "one sink per query head";
            return s;
        }
        s.why = "vector: replicated";
        return s;
    }

    // ---- GDN: by K group, and the V heads each group owns
    if (starts(r, "attn_qkv") || starts(r, "ssm_") || (r == "attn_gate.weight" && gdn_layer)) {
        GdnPlan g;
        std::string why;
        if (!fill_gdn(c, &g, &why)) return gap("GDN " + r + ": " + why);
        const uint64_t qk = uint64_t(g.nk) * g.dk;  // the Q block and the K block are the same width
        const uint64_t v = uint64_t(g.nv) * g.dv;
        if (starts(r, "attn_qkv")) {
            const bool gate = rows == 2 * qk + 2 * v;  // attn_qkv_gate packs [q|k|v|gate]
            if (rows != 2 * qk + v && !gate)
                return gap(r + " has " + std::to_string(rows) + " rows, the GDN layout is [q|k|v] = " +
                           std::to_string(2 * qk + v));
            s.mode = Mode::Rows;
            for (uint32_t t = 0; t < tp; ++t) s.pieces.push_back(qkv_bands(g, t, gate));
            s.why = "q and k rows of this rank's K groups, v rows of the V heads those groups own" +
                    std::string(gate ? ", and its own gate rows" : "");
            return s;
        }
        if (r == "ssm_conv1d.weight") {
            if (rows != 2 * qk + v)
                return gap(r + " has " + std::to_string(rows) + " channels, the GDN layout is [q|k|v] = " +
                           std::to_string(2 * qk + v));
            s.mode = Mode::Rows;
            for (uint32_t t = 0; t < tp; ++t) s.pieces.push_back(qkv_bands(g, t, false));
            s.why = "conv channels follow the q|k|v row pieces (depthwise: no reduction)";
            return s;
        }
        if (r == "ssm_out.weight") {
            if (cols != v)
                return gap(r + " has " + std::to_string(cols) + " input columns, expected " + std::to_string(v) +
                           " (V heads x v_dim)");
            const uint64_t block = block_unit(c);
            s.pieces.clear();
            for (uint32_t t = 0; t < tp; ++t) {
                s.pieces.push_back(v_bands(g, t, g.dv));
                if (!block_aligned(s.pieces.back(), block)) {
                    s.pieces.clear();
                    return gap("ssm_out K slices follow the V heads (" + std::to_string(g.dv) +
                               " columns each) and are not aligned to its " + std::to_string(block) +
                               "-element disk block");
                }
            }
            s.mode = Mode::Cols;
            s.k_family = KFamily::Head;
            s.why = "input columns of this rank's V heads: partial sums, summed by the block's AllReduce";
            return s;
        }
        if (r == "attn_gate.weight" || r == "ssm_alpha.weight" || r == "ssm_beta.weight") {
            const uint64_t unit = r == "attn_gate.weight" ? g.dv : 1;
            if (rows != uint64_t(g.nv) * unit)
                return gap(r + " has " + std::to_string(rows) + " rows, expected " +
                           std::to_string(uint64_t(g.nv) * unit) + " (one per V head)");
            s.mode = Mode::Rows;
            for (uint32_t t = 0; t < tp; ++t) s.pieces.push_back(v_bands(g, t, unit));
            s.why = r == "attn_gate.weight" ? "gate rows of this rank's V heads" : "rows of this rank's V heads";
            return s;
        }
        if (r == "ssm_beta_alpha.weight") {  // merged [beta | alpha]: both blocks of this rank's V heads
            if (rows != 2 * uint64_t(g.nv))
                return gap(r + " has " + std::to_string(rows) + " rows, expected beta | alpha = " +
                           std::to_string(2 * uint64_t(g.nv)));
            s.mode = Mode::Rows;
            for (uint32_t t = 0; t < tp; ++t) {
                std::vector<shard::Range> p = v_bands(g, t, 1);
                for (const auto& b : v_bands(g, t, 1))
                    p.push_back({b.begin + uint64_t(g.nv), b.end + uint64_t(g.nv)});
                s.pieces.push_back(p);
            }
            s.why = "beta | alpha rows of this rank's V heads";
            return s;
        }
        return gap("no GDN TP split defined for " + r);
    }

    // ---- MLA: by query head. The latent KV head is shared by every query head, so it never splits.
    if (r == "attn_q_b.weight" || r == "attn_k_b.weight" || r == "attn_v_b.weight" ||
        (mla_layer && (r == "attn_output.weight" || r == "attn_gate.weight"))) {
        std::vector<shard::Range> h;
        std::string why;
        uint32_t nh = 0;
        if (!layer_q_heads(c, layer, &nh, &why) || !mla_heads_n(c, nh, &h, &why)) return gap("MLA " + r + ": " + why);
        const uint64_t k_mla = uint64_t(D.qk_nope) + D.qk_rope;  // qk_nope | qk_rope, one block per head
        uint64_t unit = D.v_head_dim;                            // attn_v_b / attn_gate rows, attn_output columns
        if (r == "attn_q_b.weight") unit = k_mla;
        else if (r == "attn_k_b.weight") unit = (D.kv_lora && rows == uint64_t(nh) * D.kv_lora) ? D.kv_lora : D.qk_nope;
        if (!unit) return gap("MLA " + r + ": no qk_nope / v_head_dim geometry");
        const bool cols_split = r == "attn_output.weight";
        const uint64_t width = cols_split ? cols : rows;
        if (width != uint64_t(nh) * unit)
            return gap(r + " has " + std::to_string(width) + (cols_split ? " input columns" : " rows") + ", expected " +
                       std::to_string(nh) + " heads x " + std::to_string(unit));
        s.mode = cols_split ? Mode::Cols : Mode::Rows;
        if (cols_split) s.k_family = KFamily::Head;
        s.ranges = scale(h, unit);
        if (cols_split && !block_aligned(s.ranges, block_unit(c)))
            return gap("attn_output head slices (" + std::to_string(unit) +
                       " columns per head) are not aligned to its " + std::to_string(block_unit(c)) +
                       "-element disk block");
        s.why = cols_split ? "input columns of this rank's query heads (partial sums, one AllReduce per block)"
                           : "whole query heads (" + std::to_string(unit) + " rows each)";
        return s;
    }

    std::vector<shard::Range> qh, kvh;
    std::string hw;
    const bool heads_ok = D.n_q_heads && head_ranges(c, &qh, &kvh, &hw);
    if (r == "attn_q.weight" || r == "attn_gate.weight" || r == "attn_k.weight" || r == "attn_v.weight" ||
        r == "attn_output.weight") {
        // only GQA / SWA layers split by heads; the other mixers have their own family above
        const bool gqa_layer = known && (mx == blueprint::Mixer::Gqa || mx == blueprint::Mixer::Swa);
        const bool swa_heads = known && mx == blueprint::Mixer::Swa && D.swa_kv_heads && D.swa_kv_heads != D.n_kv_heads;
        if (!gqa_layer || swa_heads) {
            s.mode = Mode::Rows;
            s.ranges = shard::split_rows(rows, weights_of(c), shard::kRowUnit);
            s.gap = true;
            s.why = std::string("no TP split defined for ") + (gqa_layer ? "SWA heads" : "a non-GQA") +
                    " attention projection";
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
        if (s.mode == Mode::Cols) s.k_family = KFamily::Head;
        s.ranges = scale(kv ? kvh : qh, width / heads);
        if (s.mode == Mode::Cols)
            for (const auto& x : s.ranges)
                if (x.begin % std::max(c.attn_out_block, 1u) || x.end % std::max(c.attn_out_block, 1u)) {
                    s.mode = Mode::Rows;
                    s.k_family = KFamily::None;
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
        if (!up) s.k_family = KFamily::Ff;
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
