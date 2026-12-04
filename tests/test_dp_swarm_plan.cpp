// SPDX-License-Identifier: AGPL-3.0-only
// Placement plans for the two ways to use three cards, from one measured profile:
//   TP=3  every tensor split by measured bandwidth, one AllReduce per layer, one weight copy;
//   DP=3  three whole-model replicas, no AllReduce, three weight copies, one shared host Engram.
// The Engram line is checked at plan level (core/tp3_plan.hpp models the read-only host blob as a
// single mapping shared by every replica). The offload::Engram streamer still opens a private file
// descriptor per process, so there is no cross-process shared-mmap path to assert against yet.
#include "core/hw_profile.hpp"
#include "core/swarm_router.hpp"
#include "core/tp3_plan.hpp"
#include "ops/layer_plan.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

std::string fmt1(double v) {
    char b[64];
    std::snprintf(b, sizeof(b), "%.2f", v);
    return b;
}

// Three MI50-shaped cards with the rig's calibrated per-card ceilings: the middle card streams less,
// which is exactly what makes an asymmetric TP split the right answer.
const char* kProfileJson = R"json({
  "schema": 1,
  "arch": "gfx906",
  "source": "mock",
  "generated_at": "",
  "measured": true,
  "host_ram_gb": 67.289,
  "gpus": [
    {"index": 0, "id": "gpu0", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096,
     "mem_clock_mhz": 1140, "mclk_mhz": 1140, "sclk_ghz": 1.725, "bw_gbs": 839.772, "bw_hbm_gbs": 839.772,
     "power_cap_w": 175, "eta": 0.55},
    {"index": 1, "id": "gpu1", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096,
     "mem_clock_mhz": 1000, "mclk_mhz": 1000, "sclk_ghz": 1.725, "bw_gbs": 745.105, "bw_hbm_gbs": 745.105,
     "power_cap_w": 175, "eta": 0.55},
    {"index": 2, "id": "gpu2", "n_cu": 60, "cu": 60, "vram_bytes": 34359738368, "mem": "HBM2", "bus_bits": 4096,
     "mem_clock_mhz": 1140, "mclk_mhz": 1140, "sclk_ghz": 1.725, "bw_gbs": 841.528, "bw_hbm_gbs": 841.528,
     "power_cap_w": 175, "eta": 0.55}
  ]
})json";

// Dense GQA family: no experts, so the split is decided by the projections alone.
vegajet::ops::ModelDesc dense_family() {
    vegajet::ops::ModelDesc m;
    m.arch = "qwen2";
    m.d_model = 4096;
    m.vocab = 32000;
    m.dense_ff = 14336;
    m.attn.n_q_heads = 32;
    m.attn.n_kv_heads = 8;
    m.attn.head_dim = 128;
    for (int i = 0; i < 4; ++i) {
        m.mixer.push_back(vegajet::ops::MixerKind::Gqa);
        m.ffn.push_back(vegajet::ops::FfnKind::Dense);
    }
    return m;
}

const vegajet::tp3::Check* find_check(const vegajet::tp3::PlacementPlan& p, const std::string& name) {
    for (const auto& c : p.checks)
        if (c.name == name) return &c;
    return nullptr;
}

bool load_fixture(vegajet::hw::Profile* prof) {
    const std::string path = "./test_dp_swarm_plan.tmp.json";
    {
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        f << kProfileJson;
    }
    std::string err;
    const bool ok = vegajet::hw::load(path, *prof, &err);
    std::remove(path.c_str());
    if (!ok) std::printf("FAIL profile fixture does not load -- %s\n", err.c_str());
    return ok;
}

void test_tp3_plan_follows_measured_bandwidth(const vegajet::hw::Profile& prof) {
    vegajet::tp3::PlacementRequest req;
    std::string err;
    check(vegajet::tp3::placement_request_from_profile(prof, vegajet::tp3::Mode::Tp, &req, &err),
          "a TP request comes from the measured profile", err);
    check(req.gpus.size() == 3, "three cards enter the plan", std::to_string(req.gpus.size()));
    req.engram_bytes = 2ull * 1024 * 1024 * 1024;

    const auto plan = vegajet::tp3::plan_placement(dense_family(), req);
    check(plan.ok, "TP=3 plan is accepted", plan.summary());
    check(plan.mode == vegajet::tp3::Mode::Tp, "the plan stays TP");
    check(plan.tp_degree == 3 && plan.dp_replicas == 1, "TP=3 is three ranks of one model");
    check(plan.allreduce, "TP=3 pays an AllReduce");
    check(plan.allreduce_bytes_per_token > 0.0, "the AllReduce volume is modelled");
    check(plan.gpu.size() == 3, "every card gets a plan entry");
    check(std::fabs(plan.duplication - 1.0) < 1e-9, "TP keeps one copy of the weights", fmt1(plan.duplication));
    check(std::fabs(plan.total_weight_bytes - plan.unique_weight_bytes) < 1.0,
          "TP total equals the single copy", fmt1(plan.total_weight_bytes));
    double sum = 0.0;
    for (const auto& g : plan.gpu) sum += g.weight_bytes;
    check(std::fabs(sum - plan.total_weight_bytes) < 1.0, "per-card bytes sum to the plan total", fmt1(sum));
    for (const auto& g : plan.gpu) check(g.fits, "every rank fits its card", fmt1(g.weight_bytes));

    // Asymmetry: the middle card streams less, so it must carry less.
    check(plan.gpu[1].weight_bytes < plan.gpu[0].weight_bytes && plan.gpu[1].weight_bytes < plan.gpu[2].weight_bytes,
          "the slower card carries the smaller split",
          fmt1(plan.gpu[0].weight_bytes) + " / " + fmt1(plan.gpu[1].weight_bytes) + " / " + fmt1(plan.gpu[2].weight_bytes));
    const auto* balance = find_check(plan, "balance");
    check(balance != nullptr && balance->ok, "the realized split meets the balance tolerance",
          balance ? balance->detail : "no balance check");
    check(plan.shared_host_bytes == req.engram_bytes, "TP maps the host Engram once for the whole plan",
          std::to_string(plan.shared_host_bytes));
}

void test_dp3_plan_duplicates_weights_not_the_engram(const vegajet::hw::Profile& prof) {
    vegajet::tp3::PlacementRequest req;
    std::string err;
    check(vegajet::tp3::placement_request_from_profile(prof, vegajet::tp3::Mode::Dp, &req, &err),
          "a DP request comes from the measured profile", err);
    req.engram_bytes = 2ull * 1024 * 1024 * 1024;

    const auto plan = vegajet::tp3::plan_placement(dense_family(), req);
    check(plan.ok, "DP=3 plan is accepted", plan.summary());
    check(plan.mode == vegajet::tp3::Mode::Dp, "the plan stays DP");
    check(plan.tp_degree == 1, "DP has no tensor split");
    check(plan.dp_replicas == 3, "DP=3 is three whole-model replicas", std::to_string(plan.dp_replicas));
    check(!plan.allreduce, "DP moves no activations between replicas");
    check(plan.allreduce_bytes_per_token == 0.0, "DP has no AllReduce volume");
    check(plan.gpu.size() == 3, "one replica per card");
    check(std::fabs(plan.duplication - 3.0) < 1e-6, "DP holds three copies of the weights", fmt1(plan.duplication));
    check(std::fabs(plan.total_weight_bytes - 3.0 * plan.unique_weight_bytes) < 1.0,
          "DP total is three times one copy", fmt1(plan.total_weight_bytes));
    for (const auto& g : plan.gpu) {
        check(std::fabs(g.weight_bytes - plan.unique_weight_bytes) < 1.0, "every replica holds the whole model");
        check(std::fabs(g.share - 1.0) < 1e-9, "a replica owns 100 % of its own weights");
    }
    // The Engram is the only thing DP does not duplicate.
    check(plan.shared_host_bytes == req.engram_bytes, "the host Engram is mapped once, not once per replica",
          std::to_string(plan.shared_host_bytes));
    const auto* shared = find_check(plan, "dp.engram_shared");
    check(shared != nullptr && shared->ok, "the plan reports the shared Engram",
          shared ? shared->detail : "no dp.engram_shared check");
    check(find_check(plan, "dp.duplication") != nullptr, "the plan reports the weight duplication");
}

void test_replica_that_does_not_fit_is_refused(const vegajet::hw::Profile& prof) {
    vegajet::tp3::PlacementRequest req;
    std::string err;
    check(vegajet::tp3::placement_request_from_profile(prof, vegajet::tp3::Mode::Dp, &req, &err),
          "DP request for the squeeze test", err);
    for (auto& g : req.gpus) g.vram_bytes = 8.0 * 1024 * 1024;  // far too small for a whole model
    const auto plan = vegajet::tp3::plan_placement(dense_family(), req);
    check(!plan.ok, "a replica larger than its card is refused instead of planned into OOM");
    bool any_bad = false;
    for (const auto& g : plan.gpu) any_bad = any_bad || !g.fits;
    check(any_bad, "the refusal is reported per card");
}

void test_allreduce_is_canonical() {
    vegajet::tp3::Tp3Config cfg;
    const uint64_t elems = 4096;
    const auto sched = vegajet::tp3::choose_allreduce(elems, 2, cfg);
    check(sched.canonical_order, "the chosen schedule sums every element in rank order");
    check(sched.elems == elems && sched.elem_bytes == 2, "the schedule covers the request");

    std::array<std::vector<float>, vegajet::tp3::kGpus> bufs;
    for (auto& b : bufs) b.assign(elems, 0.0f);
    for (uint64_t i = 0; i < elems; ++i) {
        bufs[0][i] = 1.0f;
        bufs[1][i] = 2.0f;
        bufs[2][i] = 3.0f;
    }
    std::string err;
    check(vegajet::tp3::simulate_allreduce(sched, bufs, &err), "the schedule executes", err);
    bool identical = true;
    for (uint64_t i = 0; i < elems; ++i)
        identical = identical && bufs[0][i] == 6.0f && bufs[1][i] == 6.0f && bufs[2][i] == 6.0f;
    check(identical, "every rank ends bit-identical to ((x0 + x1) + x2)");
}

void test_dp3_routing_spreads_replicas() {
    std::vector<vegajet::swarm::WorkerSpec> workers;
    for (int i = 0; i < 3; ++i) workers.push_back(vegajet::swarm::WorkerSpec{"replica" + std::to_string(i), 1});
    vegajet::swarm::RouterConfig cfg;
    vegajet::swarm::SwarmRouter router(workers, cfg);

    // Three concurrent requests must land on three distinct replicas, one slot each.
    std::vector<uint64_t> tickets;
    for (int i = 0; i < 3; ++i) {
        const auto hashes = vegajet::swarm::block_hashes(std::vector<int32_t>{100 + i, 200 + i, 300 + i}, 2);
        tickets.push_back(router.submit(hashes, 0));
        check(tickets.back() != 0, "the replica router accepts a request");
    }
    int seen[3] = {0, 0, 0};
    for (uint64_t t : tickets) {
        int w = -1;
        const auto st = router.status(t, &w);
        check(st == vegajet::swarm::Status::Assigned, "each of the three requests is assigned");
        check(w >= 0 && w < 3, "the assignment names a replica");
        if (w >= 0 && w < 3) ++seen[w];
    }
    check(seen[0] == 1 && seen[1] == 1 && seen[2] == 1, "the three replicas each take exactly one request");

    // A fourth request has no free replica: it queues rather than overfilling a worker.
    const auto more = vegajet::swarm::block_hashes(std::vector<int32_t>{7, 8, 9}, 2);
    const uint64_t fourth = router.submit(more, 0);
    check(fourth != 0, "the queued request is accepted");
    check(router.status(fourth) == vegajet::swarm::Status::Queued, "with every replica busy the request waits");

    router.release(tickets[0]);
    const auto st4 = router.status(fourth, nullptr);
    check(st4 == vegajet::swarm::Status::Assigned, "releasing a slot admits the waiting request");
    check(router.check_invariants(), "the router stays consistent (active <= slots)");
    check(router.workers().size() == 3, "three replicas stay registered");
}

} // namespace

int main() {
    vegajet::hw::Profile prof;
    if (!load_fixture(&prof)) return 1;
    check(prof.size() == 3, "the fixture describes three cards");
    test_tp3_plan_follows_measured_bandwidth(prof);
    test_dp3_plan_duplicates_weights_not_the_engram(prof);
    test_replica_that_does_not_fit_is_refused(prof);
    test_allreduce_is_canonical();
    test_dp3_routing_spreads_replicas();
    if (failures != 0) {
        std::printf("test_dp_swarm_plan: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_dp_swarm_plan: all checks passed\n");
    return 0;
}
