// SPDX-License-Identifier: AGPL-3.0-only
// Bandwidth-proportional TP planner: measured weights, the row vs split-K decision, and the whole-head / GQA
// splits, checked against the rig's real measured shares (34.61 / 30.71 / 34.68 % over 3x MI50).
#include "core/hw_profile.hpp"
#include "core/sharder.hpp"
#include "core/tp_shares.hpp"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstdio>
#include <numeric>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::tpshare;

namespace {

constexpr uint64_t kUnit = shard::kRowUnit;

hw::Profile rig_profile() {
    hw::Profile p;
    const double bw[3] = {839.772, 745.105, 841.528};  // card on bus 45 is in an x8 slot
    for (uint32_t i = 0; i < 3; ++i) {
        hw::Gpu g;
        g.index = i;
        g.id = "gpu" + std::to_string(i);
        g.cu = 60;
        g.bw_gbs = bw[i];
        p.gpus.push_back(g);
    }
    return p;
}

std::vector<uint64_t> sizes(const std::vector<shard::Range>& r) {
    std::vector<uint64_t> s;
    for (const auto& x : r) s.push_back(x.size());
    return s;
}

uint64_t total(const std::vector<shard::Range>& r) { return std::accumulate(r.begin(), r.end(), uint64_t{0}, [](uint64_t a, const shard::Range& x) { return a + x.size(); }); }

uint32_t total(const std::vector<uint32_t>& v) {
    return std::accumulate(v.begin(), v.end(), uint32_t{0});
}

bool contiguous(const std::vector<shard::Range>& r, uint64_t limit) {
    if (r.empty()) return false;
    if (r.front().begin != 0 || r.back().end != limit) return false;
    for (size_t i = 1; i < r.size(); ++i)
        if (r[i].begin != r[i - 1].end) return false;
    return true;
}

bool unit_aligned(const std::vector<shard::Range>& r, uint64_t unit, uint64_t limit) {
    for (const auto& x : r) {
        if (x.begin % unit != 0) return false;
        if (x.end != limit && x.end % unit != 0) return false;
    }
    return true;
}

std::string csv(const std::vector<uint64_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "/" : "") + std::to_string(v[i]);
    return s;
}

std::string csv(const std::vector<uint32_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) s += (i ? "/" : "") + std::to_string(v[i]);
    return s;
}

}  // namespace

int main() {
    const hw::Profile rig = rig_profile();
    const std::vector<uint32_t> gpus{0, 1, 2};
    std::string why;
    const std::vector<double> w = bandwidth_weights(rig, gpus, &why);

    // (a) measured weights: normalized, ordered like the request, card 45 lightest.
    VJ_CHECK(why.empty());
    VJ_CHECK((w.size() == 3));
    VJ_CHECK(std::fabs(std::accumulate(w.begin(), w.end(), 0.0) - 1.0) < 1e-12);
    const double shares[3] = {34.61, 30.71, 34.68};
    for (size_t i = 0; i < 3; ++i) VJ_CHECK(std::fabs(w[i] * 100.0 - shares[i]) < 0.02);
    VJ_CHECK(w[1] < w[0] && w[2] > w[1]);
    std::printf("[PASS] bandwidth_weights: %.2f / %.2f / %.2f %% (card 45 slowest)\n", w[0] * 100.0,
                w[1] * 100.0, w[2] * 100.0);

    // (a) fallback: unmeasured card and unknown card both fall back to equal weights with a reason.
    hw::Profile partial = rig;
    partial.gpus[1].bw_gbs = 0.0;
    why.clear();
    const auto eq = bandwidth_weights(partial, gpus, &why);
    VJ_CHECK(!why.empty() && why.find("bw_gbs") != std::string::npos);
    VJ_CHECK((eq.size() == 3));
    for (double e : eq) VJ_CHECK(std::fabs(e - 1.0 / 3.0) < 1e-12);
    const std::string unmeasured_why = why;
    why.clear();
    const auto eq2 = bandwidth_weights(rig, {0, 1, 7}, &why);
    VJ_CHECK(!why.empty() && why.find("not in the profile") != std::string::npos);
    VJ_CHECK((eq2.size() == 3 && std::fabs(eq2[2] - 1.0 / 3.0) < 1e-12));
    const std::string unknown_why = why;
    why.clear();
    VJ_CHECK(bandwidth_weights(rig, {}, &why).empty() && why.find("no ranks") != std::string::npos);
    std::printf("[PASS] bandwidth_weights fallback: %s | %s\n", unmeasured_why.c_str(),
                unknown_why.c_str());

    // (b) the rig's 1024 FF rows split 352 / 320 / 352 in 32-row units, no split-K.
    const auto ff = plan_rows(1024, 2048, w);
    VJ_CHECK((sizes(ff.ranges) == std::vector<uint64_t>{352, 320, 352}));
    VJ_CHECK(!ff.split_k && ff.k_parts == 1);
    VJ_CHECK(contiguous(ff.ranges, 1024) && unit_aligned(ff.ranges, kUnit, 1024));
    std::printf("[PASS] plan_rows 1024 rows: %s rows, split_k=%d\n", csv(sizes(ff.ranges)).c_str(),
                int(ff.split_k));

    // Equal weights reproduce shard::split_rows exactly (min_rows 0 keeps every geometry row-split).
    const std::vector<double> ones3(3, 1.0);
    for (uint64_t rows : {256ull, 512ull, 1024ull, 2048ull, 4096ull, 8192ull}) {
        const auto plan = plan_rows(rows, 2048, ones3, shard::kRowUnit, 0);
        VJ_CHECK(plan.ranges.size() == shard::split_rows(rows, ones3, shard::kRowUnit).size());
        for (size_t i = 0; i < plan.ranges.size(); ++i) {
            VJ_CHECK(plan.ranges[i].begin == shard::split_rows(rows, ones3, shard::kRowUnit)[i].begin);
            VJ_CHECK(plan.ranges[i].end == shard::split_rows(rows, ones3, shard::kRowUnit)[i].end);
        }
        VJ_CHECK(total(plan.ranges) == rows && !plan.split_k);
        VJ_CHECK(contiguous(plan.ranges, rows) && unit_aligned(plan.ranges, kUnit, rows));
    }
    std::printf("[PASS] equal weights == shard::split_rows for 256..8192 rows\n");

    // Monotonic in the weights, and the row budget is always exactly spent.
    uint64_t prev = 0;
    for (int k = 0; k <= 20; ++k) {
        const std::vector<double> mw{1.0, 1.0 + 0.1 * k, 1.0};
        const auto p = plan_rows(8192, 2048, mw, shard::kRowUnit, 0);
        VJ_CHECK(total(p.ranges) == 8192);
        VJ_CHECK(p.ranges[1].size() >= prev);
        prev = p.ranges[1].size();
    }
    std::printf("[PASS] rows monotonic in weight: rank1 grows to %llu of 8192 rows\n",
                static_cast<unsigned long long>(prev));

    // (b) split-K: 512 rows cannot fill 240 rows per rank, so K is split 704 / 640 / 704 columns.
    const auto sk = plan_rows(512, 2048, w);
    VJ_CHECK(sk.split_k && sk.k_parts == 3);
    VJ_CHECK((sizes(sk.ranges) == std::vector<uint64_t>{704, 640, 704}));
    VJ_CHECK(total(sk.ranges) == 2048 && contiguous(sk.ranges, 2048));
    VJ_CHECK(unit_aligned(sk.ranges, kUnit, 2048));
    VJ_CHECK(sk.ranges[1].size() >= kMinRowsPerRank);
    const auto row_only = plan_rows(512, 2048, w, shard::kRowUnit, 0);
    VJ_CHECK((sizes(row_only.ranges) == std::vector<uint64_t>{160, 160, 192}));
    VJ_CHECK(row_only.ranges[0].size() < kMinRowsPerRank);
    // The same rows with a wide reduction: still split-K, still proportional.
    const auto wide = plan_rows(128, 8192, w);
    VJ_CHECK(wide.split_k && wide.k_parts == 3 && total(wide.ranges) == 8192);
    VJ_CHECK(wide.ranges[1].size() < wide.ranges[0].size());
    std::printf("[PASS] split_k at 512x2048: %s cols (row split would be %s rows, min %llu < 240)\n",
                csv(sizes(sk.ranges)).c_str(), csv(sizes(row_only.ranges)).c_str(),
                static_cast<unsigned long long>(row_only.ranges[0].size()));
    std::printf("[PASS] split_k keeps the reduction split at 128x8192: %s cols\n",
                csv(sizes(wide.ranges)).c_str());

    // 64-tile alignment: unit=64 gives 64-aligned slices.
    const auto t64 = plan_rows(1024, 2048, w, 64);
    VJ_CHECK((sizes(t64.ranges) == std::vector<uint64_t>{320, 320, 384}));
    VJ_CHECK(unit_aligned(t64.ranges, 64, 1024) && !t64.split_k);
    std::printf("[PASS] unit=64 alignment: %s rows (all %% 64)\n", csv(sizes(t64.ranges)).c_str());

    // Degenerate geometry: neither dimension covers every rank, the row split is kept verbatim.
    const auto tiny = plan_rows(32, 32, w);
    VJ_CHECK(!tiny.split_k && tiny.k_parts == 1 && total(tiny.ranges) == 32);
    uint32_t served = 0;
    for (uint64_t s : sizes(tiny.ranges)) served += s ? 1u : 0u;
    VJ_CHECK(served == 1);  // one 32-row unit, the other ranks idle: no split exists to invent
    const auto empty_plan = plan_rows(0, 2048, w);
    VJ_CHECK(!empty_plan.split_k && total(empty_plan.ranges) == 0);
    std::printf("[PASS] degenerate 32x32: %s rows, split_k=0\n", csv(sizes(tiny.ranges)).c_str());

    // (c) whole heads: sum preserved, every rank served, proportional to bandwidth.
    const auto h32 = split_heads_weighted(32, w);
    VJ_CHECK((h32 == std::vector<uint32_t>{11, 10, 11}));
    VJ_CHECK(total(h32) == 32);
    const auto h64 = split_heads_weighted(64, w);
    VJ_CHECK((h64 == std::vector<uint32_t>{22, 20, 22}));
    VJ_CHECK(total(h64) == 64);
    const auto h8 = split_heads_weighted(8, w);
    VJ_CHECK((h8 == std::vector<uint32_t>{3, 2, 3}) && total(h8) == 8);
    for (uint32_t h : h8) VJ_CHECK(h >= 1);
    const auto h2 = split_heads_weighted(2, w);
    VJ_CHECK(total(h2) == 2);  // fewer heads than ranks: sum preserved, one rank idle
    const auto h0 = split_heads_weighted(0, w);
    VJ_CHECK(total(h0) == 0);
    uint32_t hprev = 0;
    for (int k = 0; k <= 20; ++k) {
        const auto hh = split_heads_weighted(64, {1.0, 1.0 + 0.1 * k, 1.0});
        VJ_CHECK(total(hh) == 64 && hh[1] >= hprev);
        hprev = hh[1];
    }
    std::printf("[PASS] split_heads_weighted: 32 -> %s, 64 -> %s, 8 -> %s\n", csv(h32).c_str(),
                csv(h64).c_str(), csv(h8).c_str());

    // (c) GQA: kv heads by bandwidth, q follows, ratio integral.
    QkvSplit s;
    std::string qwhy = "stale";
    VJ_CHECK(split_q_kv(32, 8, w, &s, &qwhy));
    VJ_CHECK(qwhy.empty() && s.group == 4);
    VJ_CHECK((s.kv == std::vector<uint32_t>{3, 2, 3}));
    VJ_CHECK((s.q == std::vector<uint32_t>{12, 8, 12}));
    VJ_CHECK(total(s.q) == 32 && total(s.kv) == 8);
    for (size_t i = 0; i < s.q.size(); ++i) VJ_CHECK(s.kv[i] >= 1 && s.q[i] == s.kv[i] * s.group);
    std::printf("[PASS] split_q_kv 32q/8kv TP=3: kv %s, q %s (group %u)\n", csv(s.kv).c_str(),
                csv(s.q).c_str(), s.group);

    QkvSplit s64;
    VJ_CHECK(split_q_kv(64, 8, w, &s64));
    VJ_CHECK(s64.group == 8 && (s64.kv == std::vector<uint32_t>{3, 2, 3}));
    VJ_CHECK((s64.q == std::vector<uint32_t>{24, 16, 24}) && total(s64.q) == 64);
    std::printf("[PASS] split_q_kv 64q/8kv TP=3: kv %s, q %s\n", csv(s64.kv).c_str(), csv(s64.q).c_str());

    // 16q/2kv over 3 ranks: 2 kv heads cannot cover 3 ranks without duplicating KV cache -> refused.
    QkvSplit s16;
    std::string refused;
    VJ_CHECK(!split_q_kv(16, 2, w, &s16, &refused));
    VJ_CHECK(refused.find("cannot cover") != std::string::npos && s16.q.empty() && s16.kv.empty());
    std::printf("[PASS] split_q_kv 16q/2kv TP=3 infeasible: %s\n", refused.c_str());
    std::string iwhy;
    VJ_CHECK(split_q_kv(16, 2, {1.0, 1.0}, &s16, &iwhy));  // 2 ranks: feasible, 8 q / 1 kv each
    VJ_CHECK(iwhy.empty() && s16.group == 8);
    VJ_CHECK((s16.kv == std::vector<uint32_t>{1, 1}) && (s16.q == std::vector<uint32_t>{8, 8}));
    std::printf("[PASS] split_q_kv 16q/2kv TP=2 feasible: q %s kv %s\n", csv(s16.q).c_str(),
                csv(s16.kv).c_str());

    // Refusals: non-integral group, zero geometry, null output.
    VJ_CHECK(!split_q_kv(16, 3, w, &s16, &iwhy));
    VJ_CHECK(iwhy.find("whole multiple") != std::string::npos);
    VJ_CHECK(!split_q_kv(16, 0, w, &s16, &iwhy) && iwhy.find("no kv heads") != std::string::npos);
    VJ_CHECK(!split_q_kv(16, 2, w, nullptr, &iwhy) && iwhy.find("null output") != std::string::npos);
    VJ_CHECK(!split_q_kv(16, 2, {}, &s16, &iwhy) && iwhy.find("no ranks") != std::string::npos);
    std::printf("[PASS] split_q_kv refusals: %s\n", iwhy.c_str());

    std::printf("[PASS] tp_shares: all checks passed\n");
    return 0;
}
