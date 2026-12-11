// SPDX-License-Identifier: AGPL-3.0-only
#include "core/tp3_plan.hpp"

#include "core/hw_profile.hpp"
#include "core/tp_shares.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

namespace vegajet::tp3 {

namespace {

std::string fmt(const char* f, double a, double b = 0.0, double c = 0.0) {
    char buf[160];
    std::snprintf(buf, sizeof buf, f, a, b, c);
    return buf;
}

std::vector<double> weights(const Tp3Config& cfg) { return {cfg.share[0], cfg.share[1], cfg.share[2]}; }

// shard::split_rows with a configurable unit (contiguous ranges, multiples of `unit` except the last).
std::vector<shard::Range> split_rows_unit(uint64_t rows, const std::vector<double>& bw, uint32_t unit) {
    unit = std::max<uint32_t>(1, unit);
    const auto u = shard::apportion((rows + unit - 1) / unit, bw);
    std::vector<shard::Range> r(u.size());
    uint64_t pos = 0;
    for (size_t i = 0; i < u.size(); ++i) {
        r[i].begin = std::min(pos, rows);
        pos += u[i] * unit;
        r[i].end = std::min(pos, rows);
    }
    return r;
}

// b=32 quant block of every native target format. core/vm_engine.cpp slices a repacked down projection at 32 and
// only follows a coarser disk block for a bit-exact VJ_IQ_PACKED projection, so 32 is the block floor here;
// Tp3Config carries no disk type to refine it with.
constexpr uint32_t kQuantBlock = 32;

// One tensor's row split plus the facts the plan has to report about it.
struct RowSplit {
    std::vector<shard::Range> ranges;
    uint64_t quantum = 1;  // every range but the clamped final one is a whole multiple of this
    uint64_t unit = 1;     // the requested row unit the quantum was derived from
    bool fine = false;     // the requested unit is finer than the quant block (reported, never coarsened)
    std::string note;      // non-empty: the quantum could not be honoured, and this is why
};

// shard::minimax_rows at whole-quantum boundaries: the quantum is the row unit widened to the quant block, so it is
// the row unit itself for every whole-block unit (32, 64, 128 ...) and coarser only for a unit the block does not
// divide. The leftover rows go to the rank that keeps the slowest rank's load lowest -- that rank sets the layer
// time, which is why this is minimax and not largest remainder.
RowSplit rows_at_quantum(uint64_t rows, const std::vector<double>& bw, uint32_t row_unit) {
    RowSplit s;
    s.unit = std::max<uint32_t>(1, row_unit);
    s.quantum = s.unit >= kQuantBlock ? std::lcm(s.unit, static_cast<uint64_t>(kQuantBlock)) : s.unit;
    s.fine = s.unit < kQuantBlock;
    s.ranges = shard::minimax_rows(rows, s.quantum, bw);
    size_t workers = 0;
    for (double w : bw) workers += w > 0.0 ? 1u : 0u;
    const uint64_t tiles = rows / s.quantum + (rows % s.quantum ? 1 : 0);
    // Fewer whole quanta than ranks with work: minimax would leave a card idle, so fall back to the old split at the
    // finer row unit and report that the coarser quantum was not reachable instead of idling a rank.
    if (s.quantum > s.unit && tiles < workers) {
        s.note = std::to_string(tiles) + " whole " + std::to_string(s.quantum) + "-row quanta cannot cover " +
                 std::to_string(workers) + " ranks; fell back to the " + std::to_string(s.unit) + "-row unit";
        s.quantum = s.unit;
        s.ranges = split_rows_unit(rows, bw, row_unit);
    }
    // QUANTUM-ALIGNMENT LAW: a boundary that is not a whole quantum would hand a rank a partial row unit, and the
    // down projection's matching K slice with it. Never emit one: drop to the old split at the row unit, which every
    // boundary is a multiple of by construction, and let the check say the coarser quantum was refused.
    for (const auto& r : s.ranges) {
        if (r.end == rows || r.size() % s.quantum == 0) continue;
        s.note = "range [" + std::to_string(r.begin) + ", " + std::to_string(r.end) + ") is not a whole " +
                 std::to_string(s.quantum) + "-row quantum; refused, fell back to the " + std::to_string(s.unit) +
                 "-row unit";
        s.quantum = s.unit;
        s.ranges = split_rows_unit(rows, bw, row_unit);
        break;
    }
    return s;
}

std::string sizes_of(const std::vector<shard::Range>& r) {
    std::string s;
    for (size_t i = 0; i < r.size(); ++i) s += (i ? " / " : "") + std::to_string(r[i].size());
    return s;
}

std::string q_heads_of(const shard::AttnShardPlan& p) {
    std::vector<shard::Range> r;
    r.reserve(p.gpus.size());
    for (const auto& g : p.gpus) r.push_back(g.q_heads);
    return sizes_of(r);
}

std::string k_groups_of(const std::vector<shard::GdnShard>& g) {
    std::vector<shard::Range> r;
    r.reserve(g.size());
    for (const auto& s : g) r.push_back(s.k_groups);
    return sizes_of(r);
}

// A row split is a check of its own so that the quantum it honours, the per-rank sizes and any reason it could not
// honour it are reported instead of being buried in the byte totals.
Check rows_check(const std::string& name, const char* what, uint64_t rows, const RowSplit& s) {
    Check c{name, s.note.empty(), std::string(what) + " " + std::to_string(rows) + " rows -> " + sizes_of(s.ranges) +
                                      " at a " + std::to_string(s.quantum) + "-row quantum"};
    if (s.fine)
        c.detail += " (row unit " + std::to_string(s.unit) + " is finer than the " + std::to_string(kQuantBlock) +
                    "-element quant block: the gate/up rows stay whole, the matching down-projection K slice is not)";
    if (!s.note.empty()) c.detail += "; " + s.note;
    return c;
}

// One entry per rank in `bw`: the shard geometry that rank owns and the resident weight bytes it costs. TP=3 (the
// detailed planner) and the N-generic placement layer share this accounting, so a DP replica and a TP rank can
// never disagree about what the model costs. The token embedding stays on the host and is not counted.
// `split_checks` receives the quantum / size report of every discrete split (null: the caller has no split to
// report, e.g. a DP replica holding the whole model).
void fill_gpu_weights(const ops::ModelDesc& m, const std::vector<double>& bw, double bits_dense, double bits_expert,
                      double bits_head, uint32_t row_unit, std::vector<GpuPlan>* out,
                      std::vector<Check>* split_checks) {
    const double d = m.d_model;
    const auto attn = shard::plan_attention(m.attn.n_q_heads, m.attn.n_kv_heads, bw, false,
                                            shard::OrnithPolicy::Auto, shard::Alloc::Minimax);
    const uint32_t L = m.n_layers();
    uint32_t n_gqa = 0, n_gdn = 0, n_dense = 0, n_moe = 0;
    for (uint32_t l = 0; l < L; ++l) {
        (m.mixer[l] == ops::MixerKind::Gdn ? n_gdn : n_gqa)++;
        (m.ffn[l] == ops::FfnKind::Moe ? n_moe : n_dense)++;
    }
    std::vector<shard::GdnShard> gdn;
    if (n_gdn) gdn = shard::plan_gdn(m.gdn.n_k_groups, m.gdn.n_v_heads, bw, shard::Alloc::Minimax);
    const RowSplit ffn = rows_at_quantum(m.dense_ff, bw, row_unit);
    const RowSplit erows = rows_at_quantum(m.moe.expert_ff, bw, row_unit);
    const RowSplit srows = rows_at_quantum(m.moe.shared_ff, bw, row_unit);
    const RowSplit vocab = rows_at_quantum(m.vocab, bw, row_unit);
    // Whole experts are the unit (one expert per quantum), apportioned by the same minimax rule as everything else.
    const auto whole = shard::minimax_rows(m.moe.n_experts, 1, bw);
    const double bd = bits_dense / 8, be = bits_expert / 8, bh = bits_head / 8;

    if (split_checks) {
        if (n_dense && m.dense_ff)
            split_checks->push_back(rows_check("split.ffn_rows", "dense FF rows:", m.dense_ff, ffn));
        if (n_moe) split_checks->push_back(rows_check("split.expert_rows", "expert FF rows:", m.moe.expert_ff, erows));
        if (n_moe && m.moe.shared_ff)
            split_checks->push_back(rows_check("split.shared_rows", "shared expert rows:", m.moe.shared_ff, srows));
        if (m.vocab) split_checks->push_back(rows_check("split.vocab_rows", "vocab rows:", m.vocab, vocab));
        std::string detail = "q heads " + q_heads_of(attn) + " at a 1-head quantum";
        if (n_gdn) detail += ", gdn K groups " + k_groups_of(gdn) + " at a 1-group quantum";
        split_checks->push_back(Check{"split.heads", true, detail});
    }

    out->assign(bw.size(), GpuPlan{});
    for (size_t g = 0; g < bw.size(); ++g) {
        GpuPlan& gp = (*out)[g];
        gp.q_heads = attn.gpus[g].q_heads;
        gp.kv_heads = attn.gpus[g].kv_heads;
        gp.seq_fraction = attn.gpus[g].seq_fraction;
        const double hd = m.attn.head_dim, qd = double(gp.q_heads.size()) * hd, kvd = double(gp.kv_heads.size()) * hd;
        double bytes = n_gqa * (2.0 * d * qd + 2.0 * d * kvd) * bd;  // q, o + k, v
        if (n_gdn) {
            gp.gdn_groups = gdn[g].k_groups;
            const double nk = double(gdn[g].k_groups.size()), nv = double(gdn[g].v_heads.size());
            const double qkv = d * (2.0 * nk * m.gdn.head_k_dim + nv * m.gdn.head_v_dim);
            bytes += n_gdn * (qkv + 2.0 * d * nv * m.gdn.head_v_dim + 2.0 * d * nv) * bd;  // qkv, z + out, a/b
        }
        gp.ffn_rows = ffn.ranges[g];
        bytes += n_dense * 3.0 * d * double(ffn.ranges[g].size()) * bd;
        if (n_moe) {
            if (m.moe.shard == ops::ExpertShard::WholeExperts) {
                gp.experts = whole[g];
                bytes += n_moe * double(whole[g].size()) * 3.0 * d * m.moe.expert_ff * be;
            } else {
                gp.expert_rows = erows.ranges[g];
                gp.experts = {0, m.moe.n_experts};
                bytes += n_moe * double(m.moe.n_experts) * 3.0 * d * double(erows.ranges[g].size()) * be;
            }
            // shared expert, router
            bytes += n_moe * (3.0 * d * double(srows.ranges[g].size()) + d * m.moe.n_experts) * bd;
        }
        gp.vocab_rows = vocab.ranges[g];
        bytes += double(vocab.ranges[g].size()) * d * bh;
        gp.weight_bytes = bytes;
    }
}

} // namespace

std::vector<Check> check_power(const Tp3Config& cfg) {
    std::vector<Check> out;
    double sum = 0.0;
    for (uint32_t g = 0; g < kGpus; ++g) {
        const double w = cfg.power_cap_w[g];
        sum += w;
        Check c{"power.cap.gpu" + std::to_string(g), true, fmt("%.0f W", w)};
        if (!(w <= cfg.cap_ceiling_w)) { c.ok = false; c.detail = fmt("%.0f W exceeds the %.0f W per-GPU ceiling for 3 GPUs", w, cfg.cap_ceiling_w); }
        else if (!(w >= cfg.cap_floor_w)) { c.ok = false; c.detail = fmt("%.0f W is below the %.0f W floor", w, cfg.cap_floor_w); }
        out.push_back(c);
    }
    if (cfg.psu_budget_w > 0.0) {
        Check c{"power.psu_budget", sum + cfg.host_w <= cfg.psu_budget_w,
                fmt("caps %.0f W + host %.0f W vs budget %.0f W", sum, cfg.host_w, cfg.psu_budget_w)};
        out.push_back(c);
    }
    return out;
}

bool load_power_caps_from_profile(Tp3Config* cfg, std::string* err, const std::string& path) {
    if (!cfg) {
        if (err) *err = "null config";
        return false;
    }
    const std::string forced = path.empty() ? hw::forced_profile_path() : path;
    const std::string file = forced.empty() ? hw::default_path() : forced;
    hw::Profile prof;
    std::string why;
    if (!hw::load(file, prof, &why)) {
        if (err) *err = "no usable hw profile at " + file + ": " + why;
        return false;
    }
    // A TP=3 plan needs a profile that describes exactly the three slots being planned. Accepting a
    // short profile would leave the untouched slots at their previous values while cap_ceiling_w came
    // from the overwritten ones, producing a config that fails its own power checks after a load that
    // reported success; accepting a long one would silently drop the extra cards.
    if (prof.gpus.size() != kGpus) {
        if (err)
            *err = "hw profile at " + file + " describes " + std::to_string(prof.gpus.size()) +
                   " GPUs; a TP=" + std::to_string(kGpus) + " config needs exactly " + std::to_string(kGpus);
        return false;
    }

    Tp3Config tmp = *cfg;
    double ceiling = 0.0;
    // Caps are matched by Gpu::index, never by array position: a profile holding a subset of cards would
    // otherwise attribute one card's measurement to a different slot, and every check would still pass on
    // a wrong per-card model. hw::Profile::normalize() sorts by index, but position is still not identity.
    for (uint32_t g = 0; g < kGpus; ++g) {
        const hw::Gpu* gp = prof.find(g);
        if (!gp) {
            if (err) *err = "hw profile at " + file + " has no entry with index " + std::to_string(g);
            return false;
        }
        const double cap = gp->power_cap_w;
        if (!(cap > 0.0)) {
            if (err) *err = "hw profile at " + file + " reports no positive power cap for gpu" + std::to_string(g);
            return false;
        }
        // hw_profile accepts any finite cap, so a nonsense value (1e9 W) would be adopted here and would
        // switch the power gate off. Bound it to a plausible per-card envelope.
        if (cap > kMaxSaneCapW) {
            if (err)
                *err = "hw profile at " + file + " reports " + std::to_string(cap) + " W for gpu" +
                       std::to_string(g) + ", above the " + std::to_string(kMaxSaneCapW) +
                       " W plausibility ceiling";
            return false;
        }
        tmp.power_cap_w[g] = cap;
        ceiling = std::max(ceiling, cap);
    }
    // A ceiling below the floor makes every value fail check_power(), so a load that reported success
    // would hand back a config that can never pass.
    if (!(ceiling >= tmp.cap_floor_w)) {
        if (err)
            *err = "highest measured cap " + std::to_string(ceiling) + " W is below the " +
                   std::to_string(tmp.cap_floor_w) + " W floor; no cap can pass";
        return false;
    }
    tmp.cap_ceiling_w = ceiling;
    *cfg = tmp;
    if (err) err->clear();
    return true;
}

bool load_shares_from_profile(Tp3Config* cfg, std::string* err, const std::string& path) {
    if (!cfg) {
        if (err) *err = "null config";
        return false;
    }
    const std::string forced = path.empty() ? hw::forced_profile_path() : path;
    const std::string file = forced.empty() ? hw::default_path() : forced;
    hw::Profile prof;
    std::string why;
    if (!hw::load(file, prof, &why)) {
        if (err) *err = "no usable hw profile at " + file + ": " + why;
        return false;
    }
    // Shares are a claim about the three cards being planned, so the profile has to describe exactly those; and they
    // are taken by hw::Profile index, never by array position (same rule as the caps above), because the bandwidth
    // measurement belongs to a card and not to a slot in the file.
    if (prof.gpus.size() != kGpus) {
        if (err)
            *err = "hw profile at " + file + " describes " + std::to_string(prof.gpus.size()) +
                   " GPUs; a TP=" + std::to_string(kGpus) + " config needs exactly " + std::to_string(kGpus);
        return false;
    }
    std::vector<uint32_t> cards(kGpus);
    for (uint32_t g = 0; g < kGpus; ++g) {
        if (!prof.find(g)) {
            if (err) *err = "hw profile at " + file + " has no entry with index " + std::to_string(g);
            return false;
        }
        cards[g] = g;
    }
    std::string bw_why;
    const std::vector<double> w = tpshare::bandwidth_weights(prof, cards, &bw_why);
    if (w.size() != kGpus || !bw_why.empty()) {
        if (err) *err = "no usable per-card bandwidth in the hw profile at " + file + ": " + bw_why;
        return false;
    }
    Tp3Config tmp = *cfg;
    for (uint32_t g = 0; g < kGpus; ++g) tmp.share[g] = w[g];
    *cfg = tmp;
    if (err) err->clear();
    return true;
}

std::string Plan::summary() const {
    std::string s;
    for (uint32_t g = 0; g < kGpus; ++g) {
        const GpuPlan& p = gpu[g];
        char buf[256];
        std::snprintf(buf, sizeof buf, "gpu%u: q heads %llu, kv heads %llu, ffn rows %llu, expert rows %llu, vocab rows %llu, "
                                       "%.2f GB (%.1f%%)\n",
                      g, (unsigned long long)p.q_heads.size(), (unsigned long long)p.kv_heads.size(),
                      (unsigned long long)p.ffn_rows.size(), (unsigned long long)p.expert_rows.size(),
                      (unsigned long long)p.vocab_rows.size(), p.weight_bytes / 1e9, 100.0 * p.realized_share);
        s += buf;
    }
    for (const auto& c : checks) s += (c.ok ? "  PASS " : "  FAIL ") + c.name + ": " + c.detail + "\n";
    return s;
}

Plan plan_tp3(const ops::ModelDesc& m, const Tp3Config& cfg) {
    Plan p;
    double tot = 0.0;
    bool shares_ok = true;
    for (double s : cfg.share) { shares_ok = shares_ok && s > 0.0; tot += s; }
    p.checks.push_back({"shares", shares_ok, fmt("%.3f / %.3f / %.3f", cfg.share[0], cfg.share[1], cfg.share[2])});
    const uint32_t L = m.n_layers();
    const bool model_ok = m.d_model > 0 && L > 0 && m.ffn.size() == L && m.attn.n_q_heads > 0 && m.attn.n_kv_heads > 0 &&
                          m.attn.head_dim > 0 && m.attn.n_q_heads % m.attn.n_kv_heads == 0;
    p.checks.push_back({"model", model_ok, model_ok ? m.arch : "incomplete ModelDesc (dims, heads or per-layer kinds)"});
    for (const auto& c : check_power(cfg)) p.checks.push_back(c);
    if (!shares_ok || !model_ok) return p;

    std::vector<GpuPlan> geo;
    fill_gpu_weights(m, weights(cfg), cfg.bits_dense, cfg.bits_expert, cfg.bits_head, cfg.row_unit, &geo,
                     &p.checks);
    for (uint32_t g = 0; g < kGpus; ++g) {
        p.gpu[g] = geo[g];
        p.total_weight_bytes += geo[g].weight_bytes;
    }
    for (uint32_t g = 0; g < kGpus; ++g) {
        GpuPlan& gp = p.gpu[g];
        gp.realized_share = p.total_weight_bytes > 0 ? gp.weight_bytes / p.total_weight_bytes : 0.0;
        p.max_share_error = std::max(p.max_share_error, std::fabs(gp.realized_share - cfg.share[g] / tot));
        p.checks.push_back({"vram.gpu" + std::to_string(g), gp.weight_bytes <= cfg.vram_bytes[g],
                            fmt("weights %.2f GB of %.2f GB (token embedding gathered on the host, not counted)",
                                gp.weight_bytes / 1e9, cfg.vram_bytes[g] / 1e9)});
    }
    p.checks.push_back({"balance", p.max_share_error <= cfg.balance_tolerance,
                        fmt("max |realized - target| share %.4f (tolerance %.3f, row unit %.0f)", p.max_share_error,
                            cfg.balance_tolerance, cfg.row_unit)});
    p.ok = std::all_of(p.checks.begin(), p.checks.end(), [](const Check& c) { return c.ok; });
    return p;
}

// ------------------------------------------------------------------------------------------------ placement
const char* mode_name(Mode m) { return m == Mode::Dp ? "dp" : "tp"; }

std::vector<double> shares_from_bandwidth(const std::vector<PlacementGpu>& gpus) {
    std::vector<double> w(gpus.size(), 0.0);
    double sum = 0.0;
    for (size_t i = 0; i < gpus.size(); ++i) {
        w[i] = gpus[i].bw_gbs > 0.0 ? gpus[i].bw_gbs : 0.0;
        sum += w[i];
    }
    if (sum <= 0.0) {  // no measurement: equal split rather than inventing a preference
        if (!gpus.empty()) w.assign(gpus.size(), 1.0 / static_cast<double>(gpus.size()));
        return w;
    }
    for (double& x : w) x /= sum;
    return w;
}

namespace {

// Ring all-reduce of `bytes` per layer over n ranks: 2(n-1) steps of bytes/n each, bounded by the slowest directed
// link. A pair without direct peer access bounces through host memory: twice the latency at half the bandwidth.
// Lower bound: it does not overlap with compute, and it ignores the chunking delay of the first steps.
double ring_allreduce_us(uint64_t bytes, uint32_t n, const PlacementRequest& req) {
    if (n < 2 || bytes == 0) return 0.0;
    const double step = static_cast<double>(bytes) / static_cast<double>(n);
    double worst = 0.0;
    for (uint32_t s = 0; s < n; ++s) {
        for (uint32_t d = 0; d < n; ++d) {
            if (s == d) continue;
            Link lk;
            lk.p2p = false;
            if (s < req.links.size() && d < req.links[s].size()) lk = req.links[s][d];
            const double gbs = (lk.p2p && lk.gbs > 0.0) ? lk.gbs : 0.5 * req.host_gbs;
            const double lat = lk.p2p ? lk.latency_us : 2.0 * lk.latency_us;
            if (gbs > 0.0) worst = std::max(worst, lat + step / (gbs * 1e3));  // GB/s -> bytes per us
        }
    }
    return 2.0 * static_cast<double>(n - 1) * worst;
}

std::string gb(double bytes) { return fmt("%.2f GB", bytes / 1e9); }

} // namespace

bool placement_request_from_profile(const hw::Profile& prof, Mode mode, PlacementRequest* out, std::string* err) {
    if (!out) {
        if (err) *err = "null request";
        return false;
    }
    if (prof.gpus.empty()) {
        if (err) *err = "hw profile describes no GPUs";
        return false;
    }
    PlacementRequest r;
    r.mode = mode;
    double ceiling = 0.0;
    for (const auto& g : prof.gpus) {
        PlacementGpu n;
        n.bw_gbs = g.bw_gbs;
        n.vram_bytes = static_cast<double>(g.vram_bytes);
        n.power_cap_w = g.power_cap_w;
        // The profile has no PCIe slot width, so host_gbs / link_width stay unknown here instead of being guessed.
        // A caller that knows the slots fills them in and plan_placement() then prefers the wider one.
        r.gpus.push_back(n);
        ceiling = std::max(ceiling, g.power_cap_w);
    }
    if (ceiling > 0.0) r.cap_ceiling_w = ceiling;  // the measured cap, exactly as load_power_caps_from_profile does
    if (prof.host_ram_gb > 0.0) r.host_ram_bytes = static_cast<uint64_t>(prof.host_ram_gb * 1e9);
    const size_t n = prof.gpus.size();
    r.links.assign(n, std::vector<Link>(n));
    for (size_t s = 0; s < n; ++s) {
        for (size_t d = 0; d < n; ++d) {
            Link& lk = r.links[s][d];
            lk = Link{};
            lk.p2p = false;  // unknown or none: the pair bounces through the host
            lk.gbs = 0.0;
            lk.latency_us = 0.0;
            if (s == d) continue;
            const hw::P2pLink l = prof.link(s, d);
            if (l.direct()) {
                lk.p2p = true;
                lk.gbs = l.gbs;
                lk.latency_us = l.latency_us;
                lk.xgmi = l.kind == hw::LinkKind::Xgmi;
            }
        }
    }
    *out = r;
    if (err) err->clear();
    return true;
}

std::string PlacementPlan::summary() const {
    std::string s = std::string(mode_name(mode)) + " over " + std::to_string(n_gpus) + " card(s): ";
    if (mode == Mode::Dp) {
        s += std::to_string(dp_replicas) + " replica(s) x " + gb(unique_weight_bytes) + " = " + gb(total_weight_bytes) +
             " of device weights (" + fmt("%.1fx", duplication) + " the model), no AllReduce";
    } else {
        s += "TP=" + std::to_string(tp_degree) + ", " + gb(total_weight_bytes) + " of device weights (" +
             fmt("%.1fx", duplication) + " the model)";
        if (allreduce)
            s += ", AllReduce " + fmt("%.0f B", double(allreduce_bytes_per_token)) + "/layer = " +
                 fmt("%.1f us/layer", allreduce_us_per_layer);
        else
            s += ", no AllReduce";
    }
    s += ", links " + std::to_string(links_pcie) + " PCIe / " + std::to_string(links_xgmi) + " XGMI / " +
         std::to_string(links_host_bounce) + " host-bounced";
    s += "\n";
    for (const auto& g : gpu) {
        s += "  gpu" + std::to_string(g.gpu) + ": " + gb(g.weight_bytes) + " (" + fmt("%.1f%%", 100.0 * g.share) + ")";
        if (g.host_load_s > 0.0) s += ", host load " + fmt("%.1f s", g.host_load_s);
        if (!g.fits) s += ", DOES NOT FIT " + gb(g.vram_bytes);
        s += "\n";
    }
    for (const auto& c : checks) s += (c.ok ? "  PASS " : "  FAIL ") + c.name + ": " + c.detail + "\n";
    return s;
}

PlacementPlan plan_placement(const ops::ModelDesc& m, const PlacementRequest& req) {
    PlacementPlan p;
    p.mode = req.mode;
    p.n_gpus = static_cast<uint32_t>(req.gpus.size());
    const uint32_t n = p.n_gpus;
    for (uint32_t s = 0; s < n; ++s) {  // census of the ordered pairs the plan may use
        for (uint32_t d = 0; d < n; ++d) {
            if (s == d) continue;
            const Link* lk = (s < req.links.size() && d < req.links[s].size()) ? &req.links[s][d] : nullptr;
            if (lk && lk->p2p && lk->gbs > 0.0) (lk->xgmi ? p.links_xgmi : p.links_pcie)++;
            else p.links_host_bounce++;
        }
    }
    p.checks.push_back({"gpus", n > 0, std::to_string(n) + " card(s)"});
    const uint32_t L = m.n_layers();
    const bool model_ok = m.d_model > 0 && L > 0 && m.ffn.size() == L && m.attn.n_q_heads > 0 &&
                          m.attn.n_kv_heads > 0 && m.attn.head_dim > 0 && m.attn.n_q_heads % m.attn.n_kv_heads == 0;
    p.checks.push_back({"model", model_ok, model_ok ? m.arch : "incomplete ModelDesc (dims, heads or per-layer kinds)"});
    double caps = 0.0;
    const double ceiling_w = std::min(req.cap_ceiling_w, policy_cap_ceiling_w(n));
    for (uint32_t g = 0; g < n; ++g) {
        const double w = req.gpus[g].power_cap_w;
        caps += w;
        Check c{"power.cap.gpu" + std::to_string(g), true, fmt("%.0f W", w)};
        if (w <= 0.0) { c.ok = false; c.detail = "no measured power cap: the card is not usable for planning"; }
        else if (!(w <= ceiling_w)) { c.ok = false; c.detail = fmt("%.0f W exceeds the %.0f W ceiling", w, ceiling_w) + " for " + std::to_string(n) + " cards"; }
        else if (!(w >= req.cap_floor_w)) { c.ok = false; c.detail = fmt("%.0f W is below the %.0f W floor", w, req.cap_floor_w); }
        p.checks.push_back(c);
    }
    if (req.psu_budget_w > 0.0)
        p.checks.push_back({"power.psu_budget", caps + req.host_w <= req.psu_budget_w,
                            fmt("caps %.0f W + host %.0f W vs budget %.0f W", caps, req.host_w, req.psu_budget_w)});
    p.shared_host_bytes = req.engram_bytes;
    if (req.engram_bytes && req.host_ram_bytes) {
        p.engram_resident_fraction = std::min(1.0, double(req.host_ram_bytes) / double(req.engram_bytes));
        p.checks.push_back({"host.engram", true,
                            p.engram_resident_fraction >= 1.0
                                ? gb(double(req.engram_bytes)) + " host table fits in " + gb(double(req.host_ram_bytes)) +
                                      " of host RAM"
                                : gb(double(req.engram_bytes)) + " host table exceeds " + gb(double(req.host_ram_bytes)) +
                                      fmt(" of host RAM: at most %.0f%% stays page-cache resident, the rest of each "
                                          "lookup is read from storage (MAP_SHARED, never mlock)",
                                          100.0 * p.engram_resident_fraction)});
    }
    if (!model_ok || n == 0) return p;

    if (req.mode == Mode::Tp) {
        p.tp_degree = n;
        p.dp_replicas = 1;
        p.allreduce = n > 1;
        const std::vector<double> shares = shares_from_bandwidth(req.gpus);
        std::string detail;
        for (uint32_t g = 0; g < n; ++g) detail += (g ? " / " : "") + fmt("%.3f", shares[g]);
        p.checks.push_back({"shares", true, detail + " (from measured per-card bandwidth)"});
        std::vector<GpuPlan> geo;
        fill_gpu_weights(m, shares, req.bits_dense, req.bits_expert, req.bits_head, req.row_unit, &geo,
                         &p.checks);
        p.gpu.assign(n, PlacementGpuPlan{});
        double total = 0.0;
        for (uint32_t g = 0; g < n; ++g) total += geo[g].weight_bytes;
        if (req.model_weight_bytes && total > 0.0) {
            const double k = double(req.model_weight_bytes) / total;
            for (uint32_t g = 0; g < n; ++g) geo[g].weight_bytes *= k;
            total = double(req.model_weight_bytes);
        }
        for (uint32_t g = 0; g < n; ++g) {
            PlacementGpuPlan& gp = p.gpu[g];
            gp.gpu = g;
            gp.weight_bytes = geo[g].weight_bytes;
            gp.vram_bytes = req.gpus[g].vram_bytes;
            gp.share = total > 0.0 ? gp.weight_bytes / total : 0.0;
            gp.host_load_s = req.gpus[g].host_gbs > 0.0 ? gp.weight_bytes / (req.gpus[g].host_gbs * 1e9) : 0.0;
            gp.fits = !(req.gpus[g].vram_bytes > 0.0) || gp.weight_bytes <= req.gpus[g].vram_bytes;
            p.checks.push_back({"vram.gpu" + std::to_string(g), gp.fits,
                                "rank needs " + gb(gp.weight_bytes) + " of " + gb(req.gpus[g].vram_bytes)});
            p.max_share_error = std::max(p.max_share_error, std::fabs(gp.share - shares[g]));
        }
        p.unique_weight_bytes = total;
        p.total_weight_bytes = total;
        p.duplication = 1.0;
        p.checks.push_back({"balance", p.max_share_error <= req.balance_tolerance,
                            fmt("max |realized - target| share %.4f (tolerance %.3f, row unit %.0f)", p.max_share_error,
                                req.balance_tolerance, req.row_unit)});
        p.allreduce_bytes_per_token = p.allreduce ? double(m.d_model) * 2.0 : 0.0;  // fp16 hidden state
        p.allreduce_us_per_layer = ring_allreduce_us(static_cast<uint64_t>(p.allreduce_bytes_per_token), n, req);
        for (uint32_t g = 0; g < n; ++g)
            if (p.gpu[g].host_load_s > p.gpu[p.slowest_gpu].host_load_s) p.slowest_gpu = g;
    } else {
        const uint32_t want = req.replicas ? req.replicas : n;
        p.tp_degree = 1;
        p.dp_replicas = want;
        p.allreduce = false;
        p.checks.push_back({"dp.replicas", want >= 1 && want <= n,
                            std::to_string(want) + " whole-model replica(s) on " + std::to_string(n) + " card(s)"});
        if (want < 1 || want > n) return p;
        // One replica per card, each streaming the whole model from the host: prefer the widest host slot, then the
        // lower index. This is the only place a slot width matters, and it is what keeps the shared Engram/PLE
        // reads off the narrow card.
        std::vector<uint32_t> order(n);
        for (uint32_t g = 0; g < n; ++g) order[g] = g;
        std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
            if (req.gpus[a].host_gbs != req.gpus[b].host_gbs) return req.gpus[a].host_gbs > req.gpus[b].host_gbs;
            if (req.gpus[a].link_width != req.gpus[b].link_width) return req.gpus[a].link_width > req.gpus[b].link_width;
            return a < b;
        });
        std::vector<GpuPlan> whole;
        // A DP replica holds every weight, so there is no split to report.
        fill_gpu_weights(m, {1.0}, req.bits_dense, req.bits_expert, req.bits_head, req.row_unit, &whole, nullptr);
        const double replica_bytes =
            req.model_weight_bytes ? double(req.model_weight_bytes) : (whole.empty() ? 0.0 : whole[0].weight_bytes);
        p.unique_weight_bytes = replica_bytes;
        p.total_weight_bytes = replica_bytes * want;
        p.duplication = replica_bytes > 0.0 ? p.total_weight_bytes / replica_bytes : 0.0;
        p.gpu.assign(want, PlacementGpuPlan{});
        bool any_host = false;
        for (uint32_t k = 0; k < want; ++k) {
            const uint32_t g = order[k];
            PlacementGpuPlan& gp = p.gpu[k];
            gp.gpu = g;
            gp.weight_bytes = replica_bytes;  // DP holds every weight
            gp.vram_bytes = req.gpus[g].vram_bytes;
            gp.share = 1.0;                   // of its own replica
            gp.host_load_s = req.gpus[g].host_gbs > 0.0 ? replica_bytes / (req.gpus[g].host_gbs * 1e9) : 0.0;
            any_host = any_host || req.gpus[g].host_gbs > 0.0;
            gp.fits = !(req.gpus[g].vram_bytes > 0.0) || replica_bytes <= req.gpus[g].vram_bytes;
            p.checks.push_back({"vram.gpu" + std::to_string(g), gp.fits,
                                "whole-model replica needs " + gb(replica_bytes) + " of " + gb(req.gpus[g].vram_bytes)});
            if (gp.host_load_s > p.gpu[p.slowest_gpu].host_load_s) p.slowest_gpu = k;
        }
        if (!any_host) p.slowest_gpu = 0;
        p.checks.push_back({"dp.duplication", true,
                            std::to_string(want) + " replicas x " + gb(replica_bytes) + " = " + gb(p.total_weight_bytes) +
                                fmt(" of device weights (%.1fx the model)", p.duplication)});
        p.checks.push_back({"dp.engram_shared", true,
                            gb(double(req.engram_bytes)) + " read-only host Engram/PLE mapping, mapped once for " +
                                std::to_string(want) + " replica(s)"});
        p.checks.push_back({"allreduce", true, "DP moves no activations between replicas"});
    }
    p.ok = std::all_of(p.checks.begin(), p.checks.end(), [](const Check& c) { return c.ok; });
    return p;
}

// ------------------------------------------------------------------------------------------------ all-reduce
const char* algo_name(ArAlgo a) { return a == ArAlgo::Direct ? "direct" : "ring"; }

namespace {

double phase_time(const std::vector<ArStep>& steps, uint32_t phase, uint32_t eb, const Tp3Config& cfg) {
    double t_max = 0.0;
    double tx_bytes_time[kGpus] = {0, 0, 0}, rx_bytes_time[kGpus] = {0, 0, 0}, tx_lat[kGpus] = {0, 0, 0}, rx_lat[kGpus] = {0, 0, 0};
    for (const auto& s : steps) {
        if (s.phase != phase || s.end == s.begin) continue;
        const Link& lk = cfg.link[s.src][s.dst];
        const double bytes = double(s.end - s.begin) * eb;
        const double lat = lk.p2p ? lk.latency_us : 2.0 * lk.latency_us;
        const double gbs = lk.p2p ? lk.gbs : 0.5 * cfg.host_gbs;
        const double xfer = bytes / (gbs * 1e3);  // GB/s -> bytes per us = gbs * 1e3
        t_max = std::max(t_max, lat + xfer);
        tx_bytes_time[s.src] += xfer;
        rx_bytes_time[s.dst] += xfer;
        tx_lat[s.src] = std::max(tx_lat[s.src], lat);
        rx_lat[s.dst] = std::max(rx_lat[s.dst], lat);
    }
    if (cfg.shared_egress)
        for (uint32_t g = 0; g < kGpus; ++g) t_max = std::max({t_max, tx_lat[g] + tx_bytes_time[g], rx_lat[g] + rx_bytes_time[g]});
    return t_max;
}

} // namespace

ArSchedule plan_allreduce(uint64_t elems, uint32_t elem_bytes, ArAlgo algo, const Tp3Config& cfg) {
    ArSchedule s;
    s.algo = algo;
    s.elems = elems;
    s.elem_bytes = elem_bytes;
    constexpr uint64_t kUnit = 64;  // 128 B at fp16: keeps every chunk boundary DMA-friendly
    const auto units = shard::apportion((elems + kUnit - 1) / kUnit, weights(cfg));
    uint64_t pos = 0;
    for (uint32_t g = 0; g < kGpus; ++g) {
        s.chunk[g].begin = std::min(pos, elems);
        pos += units[g] * kUnit;
        s.chunk[g].end = std::min(pos, elems);
    }
    if (algo == ArAlgo::Direct) {
        s.phases = 2;
        s.canonical_order = true;
        for (uint32_t j = 0; j < kGpus; ++j)
            for (uint32_t g = 0; g < kGpus; ++g)
                if (g != j) s.steps.push_back({0, g, j, s.chunk[j].begin, s.chunk[j].end, true});
        for (uint32_t j = 0; j < kGpus; ++j)
            for (uint32_t g = 0; g < kGpus; ++g)
                if (g != j) s.steps.push_back({1, j, g, s.chunk[j].begin, s.chunk[j].end, false});
    } else {
        s.phases = 2 * (kGpus - 1);
        for (uint32_t st = 0; st < kGpus - 1; ++st)  // reduce-scatter: rank r sends chunk (r - st) to r + 1
            for (uint32_t r = 0; r < kGpus; ++r) {
                const uint32_t c = (r + kGpus - st) % kGpus;
                s.steps.push_back({st, r, (r + 1) % kGpus, s.chunk[c].begin, s.chunk[c].end, true});
            }
        for (uint32_t st = 0; st < kGpus - 1; ++st)  // all-gather: rank r sends chunk (r + 1 - st) to r + 1
            for (uint32_t r = 0; r < kGpus; ++r) {
                const uint32_t c = (r + 1 + kGpus - st) % kGpus;
                s.steps.push_back({kGpus - 1 + st, r, (r + 1) % kGpus, s.chunk[c].begin, s.chunk[c].end, false});
            }
    }
    for (uint32_t ph = 0; ph < s.phases; ++ph) s.modeled_us += phase_time(s.steps, ph, elem_bytes, cfg);
    return s;
}

ArSchedule choose_allreduce(uint64_t elems, uint32_t elem_bytes, const Tp3Config& cfg) {
    ArSchedule d = plan_allreduce(elems, elem_bytes, ArAlgo::Direct, cfg);
    ArSchedule r = plan_allreduce(elems, elem_bytes, ArAlgo::Ring, cfg);
    return r.modeled_us < d.modeled_us ? r : d;
}

bool simulate_allreduce(const ArSchedule& s, std::array<std::vector<float>, kGpus>& bufs, std::string* err) {
    auto fail = [&](const char* m) { if (err) *err = m; return false; };
    for (const auto& b : bufs)
        if (b.size() != s.elems) return fail("buffer size != schedule elems");
    for (const auto& st : s.steps)
        if (st.src >= kGpus || st.dst >= kGpus || st.src == st.dst || st.begin > st.end || st.end > s.elems || st.phase >= s.phases)
            return fail("malformed step");
    for (uint32_t ph = 0; ph < s.phases; ++ph) {
        const auto snap = bufs;  // all transfers of a phase run concurrently and read phase-start data
        std::array<std::array<const std::vector<float>*, kGpus>, kGpus> staged{};
        std::array<shard::Range, kGpus> staged_range{};
        std::vector<std::vector<uint8_t>> touched(kGpus, std::vector<uint8_t>(s.elems, 0));
        for (const auto& st : s.steps) {
            if (st.phase != ph) continue;
            for (uint64_t i = st.begin; i < st.end; ++i) {
                if (touched[st.dst][i] && !(st.reduce && s.algo == ArAlgo::Direct)) return fail("overlapping writes in one phase");
                touched[st.dst][i] = 1;
            }
            if (st.reduce && s.algo == ArAlgo::Direct) {
                if (staged[st.dst][st.src]) return fail("duplicate staged partial");
                staged[st.dst][st.src] = &snap[st.src];
                staged_range[st.dst] = {st.begin, st.end};
            } else if (st.reduce) {
                for (uint64_t i = st.begin; i < st.end; ++i) bufs[st.dst][i] = snap[st.dst][i] + snap[st.src][i];
            } else {
                for (uint64_t i = st.begin; i < st.end; ++i) bufs[st.dst][i] = snap[st.src][i];
            }
        }
        for (uint32_t dst = 0; dst < kGpus; ++dst) {  // owner sums the three partials in rank order
            bool any = false;
            for (uint32_t r = 0; r < kGpus; ++r) any = any || staged[dst][r];
            if (!any) continue;
            for (uint32_t r = 0; r < kGpus; ++r)
                if (r != dst && !staged[dst][r]) return fail("owner is missing a partial");
            for (uint64_t i = staged_range[dst].begin; i < staged_range[dst].end; ++i) {
                float acc = (dst == 0 ? snap[0] : *staged[dst][0])[i];
                for (uint32_t r = 1; r < kGpus; ++r) acc += (dst == r ? snap[r] : *staged[dst][r])[i];
                bufs[dst][i] = acc;
            }
        }
    }
    if (err) err->clear();
    return true;
}

} // namespace vegajet::tp3
