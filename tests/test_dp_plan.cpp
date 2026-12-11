// SPDX-License-Identifier: AGPL-3.0-only
// Dynamic placement (core/tp3_plan) and ratio-independent head splitting (core/sharder).
//
// Against a hw_profile.json fixture shaped like the 3-card box (measured per-card bandwidth 839.772 / 745.105 /
// 841.528 GB/s, 175 W caps, PCIe peer links, no XGMI):
//   * TP=1..4: shares come from the measured bandwidth, not the old fixed 31.7 / 34.1 / 34.1 percent, the slowest
//     card carries the least, and N=1 pays no AllReduce;
//   * DP=1..3: N whole-model replicas, one per card, zero AllReduce, every weight duplicated N times, and the
//     read-only host Engram/PLE mapping counted once instead of once per replica;
//   * DP refuses a replica that does not fit the card it would land on;
//   * the link census of the fixture counts PCIe pairs only (an XGMI pair is never assumed).
//
// Head splitting: a Qwen4-style 16 K / 48 V GDN geometry and a 16 Q / 2 KV QSA attention geometry split exactly and
// completely, and Ornith's 16 K / 64 V policy (5/5/6, 32Q/2KV even split) does not leak onto them.
#include "core/hw_profile.hpp"
#include "core/sharder.hpp"
#include "core/tp3_plan.hpp"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <string>
#include <vector>

using namespace vegajet;

namespace {

int failures = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

void check_eq(double got, double want, double eps, const char* what) {
    check(std::fabs(got - want) <= eps, what, std::to_string(got) + " vs " + std::to_string(want));
}

// Schema-1 hw_profile.json, one GPU object per line, with the compatibility aliases the roofline reader still uses.
const char* kProfileJson = R"json({
  "schema": 1,
  "arch": "gfx906",
  "source": "mock",
  "generated_at": "",
  "measured": true,
  "gpus": [
    {"index": 0, "id": "gpu0", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096, "mem_clock_mhz": 1140, "mclk_mhz": 1140, "sclk_ghz": 1.725, "bw_gbs": 839.772, "bw_hbm_gbs": 839.772, "power_cap_w": 175, "eta": 0.55, "p2p": [{"kind": "none"}, {"kind": "pcie", "gbs": 12.0, "latency_us": 8.0}, {"kind": "pcie", "gbs": 12.0, "latency_us": 8.0}]},
    {"index": 1, "id": "gpu1", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096, "mem_clock_mhz": 1000, "mclk_mhz": 1000, "sclk_ghz": 1.725, "bw_gbs": 745.105, "bw_hbm_gbs": 745.105, "power_cap_w": 175, "eta": 0.55, "p2p": [{"kind": "pcie", "gbs": 12.0, "latency_us": 8.0}, {"kind": "none"}, {"kind": "pcie", "gbs": 12.0, "latency_us": 8.0}]},
    {"index": 2, "id": "gpu2", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096, "mem_clock_mhz": 1140, "mclk_mhz": 1140, "sclk_ghz": 1.725, "bw_gbs": 841.528, "bw_hbm_gbs": 841.528, "power_cap_w": 175, "eta": 0.55, "p2p": [{"kind": "pcie", "gbs": 12.0, "latency_us": 8.0}, {"kind": "pcie", "gbs": 12.0, "latency_us": 8.0}, {"kind": "none"}]}
  ]
})json";

// Hybrid GDN + GQA MoE with a Qwen4-style GDN geometry (16 K groups, 48 V heads) and 2 KV QSA attention heads.
ops::ModelDesc qwen4_style() {
    ops::ModelDesc m;
    m.arch = "qwen4-style-hybrid";
    m.d_model = 2048;
    m.vocab = 151936;
    m.dense_ff = 6144;
    m.attn = {16, 2, 128};
    m.gdn = {16, 48, 128, 128, 4};
    m.moe = {256, 8, 512, 512, ops::ExpertShard::SplitFf};
    for (uint32_t l = 0; l < 12; ++l) {
        m.mixer.push_back((l + 1) % 4 == 0 ? ops::MixerKind::Gqa : ops::MixerKind::Gdn);
        m.ffn.push_back(ops::FfnKind::Moe);
    }
    return m;
}

hw::Profile load_fixture() {
    const std::string path = "./test_dp_plan.tmp.json";
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f << kProfileJson;
    }
    hw::Profile prof;
    std::string err;
    const bool ok = hw::load(path, prof, &err);
    check(ok, "hw_profile fixture loads", err);
    std::remove(path.c_str());
    return prof;
}

tp3::PlacementRequest request_for(const hw::Profile& prof, tp3::Mode mode, uint32_t n) {
    hw::Profile sub;
    sub.arch = prof.arch;
    sub.gpus.assign(prof.gpus.begin(), prof.gpus.begin() + static_cast<long>(n));
    for (auto& g : sub.gpus) g.p2p.resize(n);  // normalize() keeps a row only when it is exactly one entry per card
    sub.normalize();
    tp3::PlacementRequest req;
    std::string err;
    const bool ok = tp3::placement_request_from_profile(sub, mode, &req, &err);
    check(ok, "placement request from the profile", err);
    req.row_unit = 16;  // 32-row units leave expert_ff = 512 at 5/6/5 and blow the balance tolerance
    req.engram_bytes = 512ull << 20;
    return req;
}

void print_plan(const char* tag, const tp3::PlacementPlan& p) {
    std::printf("  [%s] %s", tag, p.summary().c_str());
}

} // namespace

int main() {
    const hw::Profile prof = load_fixture();
    check(prof.gpus.size() == 3, "fixture describes three cards", std::to_string(prof.gpus.size()));
    const ops::ModelDesc m = qwen4_style();

    // ---- data-driven shares: the measured bandwidth, not the old hardcoded constants
    {
        tp3::PlacementRequest req = request_for(prof, tp3::Mode::Tp, 3);
        const std::vector<double> shares = tp3::shares_from_bandwidth(req.gpus);
        check(shares.size() == 3, "one share per card");
        check_eq(shares[0] + shares[1] + shares[2], 1.0, 1e-12, "shares sum to 1");
        check_eq(shares[0], 839.772 / 2426.405, 1e-6, "gpu0 share from its measured bandwidth");
        check_eq(shares[1], 745.105 / 2426.405, 1e-6, "gpu1 share from its measured bandwidth");
        check_eq(shares[2], 841.528 / 2426.405, 1e-6, "gpu2 share from its measured bandwidth");
        check(shares[1] < shares[0] && shares[1] < shares[2], "the slowest card carries the smallest share");
        check(std::fabs(shares[1] - 0.341) > 0.02, "the old 34.1 percent constant is not what drives the split",
              std::to_string(shares[1]));
        // No measurement at all: an equal split, not an invented preference.
        tp3::PlacementRequest blind = req;
        for (auto& g : blind.gpus) g.bw_gbs = 0.0;
        const std::vector<double> even = tp3::shares_from_bandwidth(blind.gpus);
        check_eq(even[0], 1.0 / 3.0, 1e-12, "no measured bandwidth falls back to an equal split");
    }

    // ---- TP=N
    for (uint32_t n = 1; n <= 3; ++n) {
        const tp3::PlacementRequest req = request_for(prof, tp3::Mode::Tp, n);
        const tp3::PlacementPlan p = tp3::plan_placement(m, req);
        print_plan(("tp" + std::to_string(n)).c_str(), p);
        check(p.ok, "TP plan is feasible", std::to_string(n) + " card(s)");
        check(p.tp_degree == n, "TP degree is the card count", std::to_string(p.tp_degree));
        check(p.dp_replicas == 1, "TP holds one copy of the model");
        check_eq(p.duplication, 1.0, 1e-12, "TP duplicates no weight");
        check(p.allreduce == (n > 1), "TP pays AllReduce only across two or more cards");
        check(p.gpu.size() == n, "one row per card");
        double sum = 0.0;
        for (uint32_t g = 0; g < n; ++g) sum += p.gpu[g].weight_bytes;
        check_eq(sum, p.unique_weight_bytes, sum * 1e-9, "per-card bytes add up to the model");
        check_eq(p.total_weight_bytes, p.unique_weight_bytes, p.unique_weight_bytes * 1e-9, "TP total == the model");
        check_eq(static_cast<double>(p.shared_host_bytes), static_cast<double>(512ull << 20), 1.0,
                 "the Engram/PLE mapping is counted once");
        if (n == 1) {
            check_eq(p.allreduce_us_per_layer, 0.0, 1e-12, "N=1 has no AllReduce cost");
            check_eq(p.allreduce_bytes_per_token, 0.0, 1e-12, "N=1 moves no hidden state");
        } else {
            check_eq(p.allreduce_bytes_per_token, 2.0 * m.d_model, 1e-9, "AllReduce payload is one fp16 hidden state");
            check(p.allreduce_us_per_layer > 0.0, "AllReduce over PCIe costs time",
                  std::to_string(p.allreduce_us_per_layer));
            check(p.gpu[1].weight_bytes < p.gpu[0].weight_bytes,
                  "the 745 GB/s card carries less than the 839 GB/s one");
        }
        // The link census is PCIe only: the fixture has no XGMI pair, so none may be assumed.
        check(p.links_xgmi == 0, "no XGMI link is assumed", std::to_string(p.links_xgmi));
        check(static_cast<uint32_t>(p.links_pcie) == n * (n - 1), "every ordered pair is a direct PCIe link",
              std::to_string(p.links_pcie) + " pairs");
        check(p.links_host_bounce == 0, "no pair bounces through the host", std::to_string(p.links_host_bounce));
        check(p.max_share_error <= req.balance_tolerance, "realized split is within the balance tolerance",
              std::to_string(p.max_share_error));
    }
    {
        // TP=4 on the same per-card data (three measured cards plus a fourth at the slowest measured bandwidth).
        tp3::PlacementRequest req = request_for(prof, tp3::Mode::Tp, 3);
        req.gpus.push_back(req.gpus[1]);
        for (auto& g : req.gpus) g.power_cap_w = 150.0;  // rig policy: 150 W per card from 4 cards (1200 W PSU)
        req.links.assign(4, std::vector<tp3::Link>(4));
        for (uint32_t s = 0; s < 4; ++s)
            for (uint32_t d = 0; d < 4; ++d)
                if (s != d) req.links[s][d] = tp3::Link{};
        const tp3::PlacementPlan p = tp3::plan_placement(m, req);
        print_plan("tp4", p);
        check(p.ok, "TP=4 plan is feasible");
        check(p.tp_degree == 4 && p.allreduce, "TP=4 splits across four cards with AllReduce");
        check(p.links_pcie == 12 && p.links_xgmi == 0, "four cards, twelve PCIe pairs, no XGMI",
              std::to_string(p.links_pcie));
        check(p.gpu[1].weight_bytes + p.gpu[3].weight_bytes < p.gpu[0].weight_bytes + p.gpu[2].weight_bytes,
              "the two slow cards carry less than the two fast ones");
    }

    // ---- DP=N
    {
        const tp3::PlacementRequest req = request_for(prof, tp3::Mode::Dp, 3);
        tp3::PlacementRequest one = req;
        one.replicas = 1;
        const tp3::PlacementPlan p1 = tp3::plan_placement(m, one);
        print_plan("dp1", p1);
        check(p1.ok, "DP=1 plan is feasible");
        check(p1.dp_replicas == 1 && p1.tp_degree == 1, "DP=1 is one whole-model replica");
        check(!p1.allreduce, "DP=1 has no AllReduce");
        check_eq(p1.duplication, 1.0, 1e-12, "DP=1 duplicates nothing");
        check_eq(p1.gpu[0].weight_bytes, p1.unique_weight_bytes, p1.unique_weight_bytes * 1e-9,
                 "a replica holds the whole model");

        const tp3::PlacementPlan p3 = tp3::plan_placement(m, req);
        print_plan("dp3", p3);
        check(p3.ok, "DP=3 plan is feasible");
        check(p3.dp_replicas == 3 && p3.tp_degree == 1, "DP=3 is three whole-model replicas");
        check(!p3.allreduce, "DP moves no activations between replicas");
        check_eq(p3.allreduce_us_per_layer, 0.0, 1e-12, "DP has zero AllReduce cost");
        check_eq(p3.duplication, 3.0, 1e-9, "DP duplicates every weight three times");
        check_eq(p3.total_weight_bytes, 3.0 * p3.unique_weight_bytes, p3.unique_weight_bytes * 1e-6,
                 "device weights are N copies of the model");
        check(p3.gpu.size() == 3, "one replica per card");
        for (const auto& g : p3.gpu) {
            check_eq(g.weight_bytes, p3.unique_weight_bytes, p3.unique_weight_bytes * 1e-9, "each replica is whole");
            check(g.fits, "replica fits its card");
            check_eq(g.share, 1.0, 1e-12, "a replica owns its whole model");
        }
        check_eq(static_cast<double>(p3.shared_host_bytes), static_cast<double>(512ull << 20), 1.0,
                 "Engram/PLE is mapped once for all replicas");
        check(p3.shared_host_bytes != p3.dp_replicas * (512ull << 20), "Engram/PLE is not multiplied by N");
        check(p3.links_xgmi == 0 && p3.links_pcie == 6, "DP still reports the PCIe-only link census",
              std::to_string(p3.links_pcie));
        bool has_dup = false, has_shared = false;
        for (const auto& c : p3.checks) {
            has_dup = has_dup || (c.name == "dp.duplication" && c.ok && c.detail.find("3 replicas") != std::string::npos);
            has_shared = has_shared || (c.name == "dp.engram_shared" && c.ok);
        }
        check(has_dup, "the plan states the duplication in bytes");
        check(has_shared, "the plan states the shared host mapping");

        // A replica that does not fit is refused, not planned into an out-of-memory start.
        tp3::PlacementRequest tight = req;
        for (auto& g : tight.gpus) g.vram_bytes = p3.unique_weight_bytes * 0.5;
        const tp3::PlacementPlan bad = tp3::plan_placement(m, tight);
        check(!bad.ok, "a replica larger than the card is refused");
        bool refused = false;
        for (const auto& c : bad.checks)
            if (!c.ok && c.name.compare(0, 8, "vram.gpu") == 0 &&
                c.detail.find("whole-model replica needs") != std::string::npos)
                refused = true;
        check(refused, "the refusal names the replica and the card capacity");

        // The rig policy ceiling follows the card count: 200 W is fine for three cards, refused for four.
        check(tp3::policy_cap_ceiling_w(3) == 200.0 && tp3::policy_cap_ceiling_w(4) == 150.0,
              "policy ceiling is 200 W up to 3 cards, 150 W from 4");
        tp3::PlacementRequest hot = req;
        hot.cap_ceiling_w = 300.0;  // a permissive request ceiling cannot lift the policy
        for (auto& g : hot.gpus) g.power_cap_w = 200.0;
        bool cap3_ok = true;
        for (const auto& c : tp3::plan_placement(m, hot).checks)
            if (c.name.compare(0, 13, "power.cap.gpu") == 0) cap3_ok = cap3_ok && c.ok;
        check(cap3_ok, "200 W per card passes with three cards");
        hot.gpus.push_back(hot.gpus.back());
        if (!hot.links.empty()) {
            for (auto& row : hot.links) row.push_back(row.back());
            hot.links.push_back(hot.links.back());
        }
        bool cap4_refused = false;
        for (const auto& c : tp3::plan_placement(m, hot).checks)
            if (c.name.compare(0, 13, "power.cap.gpu") == 0 && !c.ok) cap4_refused = true;
        check(cap4_refused, "200 W per card is refused with four cards");

        // More replicas than cards is refused.
        tp3::PlacementRequest over = req;
        over.replicas = 4;
        const tp3::PlacementPlan too_many = tp3::plan_placement(m, over);
        check(!too_many.ok, "four replicas on three cards is refused");
        bool named = false;
        for (const auto& c : too_many.checks) named = named || (c.name == "dp.replicas" && !c.ok);
        check(named, "the replica-count refusal is reported as dp.replicas");
    }

    // ---- GDN 16 K / 48 V: exact and complete, without Ornith's 16/64 policy
    {
        const std::vector<double> bw = {839.772, 745.105, 841.528};
        std::vector<shard::GdnShard> g;
        std::string why;
        check(shard::split_gdn_heads(16, 48, bw, &g, &why), "16 K / 48 V splits", why);
        check(g.size() == 3, "one shard per card", std::to_string(g.size()));
        uint64_t kpos = 0, vpos = 0;
        for (const auto& s : g) {
            check(s.k_groups.begin == kpos, "K groups are contiguous (no gap, no overlap)");
            check(s.v_heads.begin == vpos, "V heads are contiguous (no gap, no overlap)");
            check(s.v_heads.size() == 3 * s.k_groups.size(), "every K group owns exactly 3 of the 48 V heads",
                  std::to_string(s.v_heads.size()));
            kpos = s.k_groups.end;
            vpos = s.v_heads.end;
        }
        check(kpos == 16, "all 16 K groups are placed", std::to_string(kpos));
        check(vpos == 48, "all 48 V heads are placed", std::to_string(vpos));
        check(g[0].k_groups.size() == 5 && g[1].k_groups.size() == 5 && g[2].k_groups.size() == 6,
              "16 K groups split 5/5/6 by measured bandwidth, none to the Ornith policy",
              std::to_string(g[0].k_groups.size()) + "/" + std::to_string(g[1].k_groups.size()) + "/" +
                  std::to_string(g[2].k_groups.size()));
        check(g[1].k_groups.size() <= g[0].k_groups.size(), "the slower card never owns more K groups than a faster one");
        // plan_gdn() agrees with the explicit split for this geometry (no 16/64 special case fires).
        const auto via_plan = shard::plan_gdn(16, 48, bw);
        check(via_plan.size() == g.size(), "plan_gdn agrees on the shard count");
        for (size_t i = 0; i < g.size() && i < via_plan.size(); ++i)
            check(via_plan[i].k_groups.begin == g[i].k_groups.begin && via_plan[i].v_heads.end == g[i].v_heads.end,
                  "plan_gdn returns the same 16/48 partition");
        // Ornith 16/64 still gets its rig-verified layout.
        const auto ornith = shard::plan_gdn(16, 64, bw);
        check(ornith.size() == 3 && ornith[0].k_groups.size() == 5 && ornith[1].k_groups.size() == 5 &&
                  ornith[2].k_groups.size() == 6,
              "the 16/64 Ornith layout is untouched (5/5/6)");
        check(ornith[2].v_heads.size() == 24, "Ornith keeps 4 V heads per K group",
              std::to_string(ornith[2].v_heads.size()));
        // An inexact division is refused instead of dropping heads.
        std::vector<shard::GdnShard> uneven;
        why.clear();
        check(!shard::split_gdn_heads(16, 50, bw, &uneven, &why), "16 K / 50 V is refused");
        check(!why.empty() && why.find("not a multiple") != std::string::npos, "the refusal explains itself", why);
        check(uneven.empty(), "a refused split returns nothing");
    }

    // ---- QSA 2 KV heads: proportional, and the Ornith 32Q/2KV rule stays where it belongs
    {
        const std::vector<double> bw = {839.772, 745.105, 841.528};
        const auto p = shard::plan_attention(16, 2, bw);
        check(p.mode == shard::AttnShardMode::HeadParallel, "16Q/2KV stays head-parallel");
        check(p.group == 8, "16 Q heads over 2 KV heads is group 8", std::to_string(p.group));
        uint64_t q = 0;
        std::vector<uint64_t> sizes;
        for (const auto& g : p.gpus) {
            q += g.q_heads.size();
            sizes.push_back(g.q_heads.size());
            for (uint64_t h = g.q_heads.begin; h < g.q_heads.end; ++h)
                check(h / 8 >= g.kv_heads.begin && h / 8 < g.kv_heads.end, "every q head finds its KV head locally");
        }
        check(q == 16, "all 16 q heads are placed", std::to_string(q));
        check(p.total_kv_heads_stored() >= 2, "every KV head is stored somewhere",
              std::to_string(p.total_kv_heads_stored()));
        // Bandwidth-proportional, i.e. NOT the even 6/5/5 the 32Q/2KV Ornith rule would produce.
        check(sizes[0] == 5 && sizes[1] == 5 && sizes[2] == 6, "16Q/2KV is split by bandwidth, not evenly",
              std::to_string(sizes[0]) + "/" + std::to_string(sizes[1]) + "/" + std::to_string(sizes[2]));
        const auto off = shard::plan_attention(16, 2, bw, false, shard::OrnithPolicy::Off);
        for (size_t i = 0; i < sizes.size(); ++i)
            check(off.gpus[i].q_heads.size() == sizes[i], "OrnithPolicy::Off changes nothing for 16Q/2KV");
        // The policy is real for the geometry it was measured on: 32Q/2KV is even under Auto, proportional under Off.
        const auto on32 = shard::plan_attention(32, 2, bw);
        const auto off32 = shard::plan_attention(32, 2, bw, false, shard::OrnithPolicy::Off);
        check(on32.gpus[0].q_heads.size() == 11 && on32.gpus[1].q_heads.size() == 11 &&
                  on32.gpus[2].q_heads.size() == 10,
              "32Q/2KV keeps the even Ornith split under Auto");
        check(off32.gpus[1].q_heads.size() == 10, "32Q/2KV follows bandwidth under OrnithPolicy::Off",
              std::to_string(off32.gpus[1].q_heads.size()));
        check(on32.gpus[1].q_heads.size() != off32.gpus[1].q_heads.size(),
              "Auto and Off really differ for 32Q/2KV");
    }

    // ---- MLA / single latent KV: sequence sharded, fractions sum to 1
    {
        const std::vector<double> bw = {839.772, 745.105, 841.528};
        const auto p = shard::plan_attention(64, 1, bw, true);
        check(p.mode == shard::AttnShardMode::SequenceSharded, "MLA takes the sequence-sharded path");
        double s = 0.0;
        for (const auto& g : p.gpus) s += g.seq_fraction;
        check_eq(s, 1.0, 1e-12, "sequence fractions cover the KV exactly once");
    }

    // ---- profile translation: the request mirrors the profile and invents nothing
    {
        tp3::PlacementRequest req = request_for(prof, tp3::Mode::Tp, 3);
        check(req.gpus.size() == 3, "three cards in the request");
        check_eq(req.gpus[1].bw_gbs, 745.105, 1e-9, "measured bandwidth is carried over");
        check_eq(req.gpus[0].vram_bytes, 34359738368.0, 1.0, "card capacity is carried over");
        check_eq(req.cap_ceiling_w, 175.0, 1e-9, "the ceiling is the highest measured cap");
        check_eq(req.gpus[0].host_gbs, 0.0, 1e-12, "the profile has no slot width, so none is invented");
        bool all_pcie = true;
        for (size_t s = 0; s < req.links.size(); ++s)
            for (size_t d = 0; d < req.links[s].size(); ++d) {
                if (s == d) continue;
                all_pcie = all_pcie && req.links[s][d].p2p && !req.links[s][d].xgmi && req.links[s][d].gbs > 0.0;
            }
        check(all_pcie, "every peer pair is a direct 12 GB/s PCIe link and none is XGMI");
        // An empty profile fails closed.
        hw::Profile empty;
        tp3::PlacementRequest none;
        std::string err;
        check(!tp3::placement_request_from_profile(empty, tp3::Mode::Dp, &none, &err), "an empty profile is refused");
        check(!err.empty(), "the empty-profile refusal explains itself", err);
    }

    if (failures != 0) {
        std::printf("test_dp_plan: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_dp_plan: TP=1..4 and DP=1..3 placement, DP fit refusal, 16/48 GDN and 2 KV QSA splits, "
                "PCIe-only links OK\nPASS\n");
    return 0;
}
