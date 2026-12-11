// SPDX-License-Identifier: AGPL-3.0-only
// Pure TP=3 planner: every layer split across three gfx906 GPUs (no pipeline stages), asymmetric shares
// (default 33.4 / 33.3 / 33.3 %: the warm-calibrated HBM split, docs/RIG_POLICY.md), power-cap checks, and a P2P
// all-reduce schedule (direct all-to-all or ring) with a cost model and an exact CPU simulation.
//
// Sharding reuses core/sharder (HEAD): attention by query heads with GQA KV replication (sequence sharding for a
// single latent KV), gated-delta-net by K groups, FFN / split-FF experts by row units, whole experts by count,
// LM head by vocab rows. Every one of those discrete splits is apportioned by shard::minimax_tiles (through
// shard::minimax_rows for rows and shard::Alloc::Minimax for heads and K groups), not by largest remainder: the
// leftover rows / heads have to go to the rank that keeps the *slowest* rank's share lowest, since that rank sets
// the layer time. The plan reports per-GPU weight bytes, how far the realized split is from the target (head
// granularity makes attention coarse; FFN rows are fine-grained), and the quantum every row boundary is a multiple
// of (Tp3Config::row_unit), so a split that cannot honour it is reported instead of silently truncated.
//
// The shares are weights: the 33.4 / 33.3 / 33.3 % default (all cards ~841 GB/s), or the measured per-card bandwidth once
// load_shares_from_profile() has run (core/tp_shares.hpp bandwidth_weights). An absent or invalid profile returns
// false and leaves the config alone, so a plan without a profile keeps exactly the fixed split.
//
// Power: with three cards the per-GPU cap ceiling is 200 W (the rule release/contrib/hardware/set_power_cap.sh
// enforces on the 1200 W reference PSU: 200 W for <= 3 GPUs, 150 W for 4+), floor 50 W, and optionally caps + host draw <= PSU budget.
//
// All-reduce of a row-parallel output (B bytes, partial sums on every GPU):
//   Direct: phase 0 reduce-scatter (each GPU sends chunk_j of its partial to owner j; the owner sums the three
//           partials in rank order 0,1,2), phase 1 all-gather (each owner sends its reduced chunk to both peers).
//           2 latency steps; every chunk is summed in the same order -> bit-identical on all ranks and equal to a
//           canonical ((x0 + x1) + x2).
//   Ring:   2 (N - 1) = 4 steps, each GPU sends one chunk to its successor per step. Bit-identical on all ranks
//           (each chunk is reduced once, then forwarded), but the summation order depends on the chunk.
// Balance: with split-FF experts the row unit decides the granularity. expert_ff = 512 at 32-row units is only
// 16 units -> 5 / 6 / 5, so one GPU streams 37.5 % of the expert bytes (target 34.1 %) and sets the layer time;
// 16-row units or whole-expert sharding bring it within 1 %. The balance check reports this instead of hiding it.
//
// Chunks are proportional to the GPU shares (in 64-element units). For N = 3 both algorithms move 4/3 B per GPU,
// so Direct wins whenever latency matters; the cost model also covers asymmetric links, shared egress and pairs
// without peer-to-peer access (bounced through host memory).
#pragma once

#include "core/sharder.hpp"
#include "ops/layer_plan.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::hw {
struct Profile;  // core/hw_profile.hpp: only the placement loader needs the definition
}

namespace vegajet::tp3 {

constexpr uint32_t kGpus = 3;

// Plausibility bound on an adopted per-card power cap. hw::Profile accepts any finite cap, so without a
// bound a nonsense measurement (1e9 W) would be read from the profile and would disable the power gate
// by making every cap look legal.
constexpr double kMaxSaneCapW = 1000.0;

struct Link {
    double gbs = 12.0;        // sustained P2P write bandwidth, GB/s
    double latency_us = 8.0;  // per message (doorbell + DMA setup + completion)
    bool p2p = true;          // false: bounced through host memory (two transfers, host_gbs)
    bool xgmi = false;        // direct peer access over XGMI rather than PCIe: reported, never assumed
};

struct Tp3Config {
    std::array<double, kGpus> share = {0.334, 0.333, 0.333};
    std::array<double, kGpus> power_cap_w = {200.0, 200.0, 200.0};
    // Per-GPU ceiling with three cards: the repo rule (release/contrib/hardware/set_power_cap.sh: 200 W for up to
    // 3 GPUs on the 1200 W reference PSU); call load_power_caps_from_profile() to adopt the rig's measured caps from
    // hw_profile.json (200 W per card on the MI50 x3 box) instead of changing this by hand.
    double cap_ceiling_w = 200.0;
    double cap_floor_w = 50.0;
    double psu_budget_w = 0.0;      // 0: not checked
    double host_w = 0.0;            // non-GPU draw counted against the PSU budget
    std::array<double, kGpus> vram_bytes = {32e9, 32e9, 32e9};
    Link link[kGpus][kGpus];        // [src][dst]
    double host_gbs = 10.0;         // host-bounce bandwidth for non-P2P pairs
    bool shared_egress = true;      // a GPU's concurrent sends share its uplink
    double bits_dense = 4.5, bits_expert = 3.0, bits_head = 8.5;
    uint32_t row_unit = shard::kRowUnit;  // row quantum of the FFN / expert / vocab splits (32 = one b=32 block)
    double balance_tolerance = 0.03;      // max |realized - target| share before the balance check fails
};

struct Check {
    std::string name;
    bool ok = true;
    std::string detail;
};

struct GpuPlan {
    shard::Range q_heads, kv_heads, gdn_groups, ffn_rows, expert_rows, experts, vocab_rows;
    double seq_fraction = 0.0;
    double weight_bytes = 0.0;
    double realized_share = 0.0;
};

struct Plan {
    bool ok = false;
    std::vector<Check> checks;
    std::array<GpuPlan, kGpus> gpu;
    double total_weight_bytes = 0.0;
    double max_share_error = 0.0;   // max |realized - target| over GPUs (absolute fraction)
    std::string summary() const;
};

Plan plan_tp3(const ops::ModelDesc& m, const Tp3Config& cfg);
std::vector<Check> check_power(const Tp3Config& cfg);

// Adopt the rig's measured per-card caps from hw_profile.json: fills power_cap_w[] from each GPU
// (up to kGpus) and sets cap_ceiling_w to the highest measured cap. Reading a profile that is
// absent, unreadable or missing a positive cap returns false and leaves cfg untouched, so a caller
// falls back to the 200 W repo default instead of silently loosening the check.
// Empty path -> VEGAJET_HW_PROFILE, else hw::default_path().
bool load_power_caps_from_profile(Tp3Config* cfg, std::string* err = nullptr, const std::string& path = {});

// Adopt the rig's measured per-card bandwidth as the plan's shares: bw_hbm_gbs of the profile's gpu0..gpu{kGpus-1},
// matched by hw::Profile index and normalised by core/tp_shares.hpp bandwidth_weights. Reading a profile that is
// absent, unreadable, sized for a different rank count, or missing a usable bandwidth for any of the cards returns
// false with the reason and leaves cfg untouched, so the caller keeps the fixed default split instead of planning
// against a guess. Empty path -> VEGAJET_HW_PROFILE, else hw::default_path().
bool load_shares_from_profile(Tp3Config* cfg, std::string* err = nullptr, const std::string& path = {});

// ---- dynamic placement: N=1, TP=2..4, DP=N
//
// TP=N splits every tensor across the cards (bandwidth-proportional, asymmetric: the slower card carries less) and
// pays one AllReduce per layer. DP=N instead runs N independent whole-model replicas, one per card: zero AllReduce,
// zero cross-card traffic, but every weight exists N times in device memory. Both share one read-only host
// Engram/PLE mapping, so the host side does not grow with N; every replica still reads that mapping over its own
// host link, which is why the widest slot is preferred when there are fewer replicas than cards.
//
// The choice is data driven: shares come from the measured per-card bandwidth in hw_profile.json (not the fixed
// 33.4 / 33.3 / 33.3 %), capacity from its per-card VRAM, and the AllReduce model from its link matrix (a pair
// without direct peer access bounces through the host, which costs twice the bytes at half the bandwidth).
// A replica that does not fit its card is refused rather than planned into an out-of-memory start.
enum class Mode : uint8_t { Tp = 0, Dp = 1 };
const char* mode_name(Mode m);

struct PlacementGpu {
    double bw_gbs = 0.0;        // measured sustained streaming bandwidth
    double vram_bytes = 0.0;    // card capacity
    double power_cap_w = 0.0;
    double host_gbs = 0.0;      // sustained host -> VRAM streaming of this card's slot (0 = unknown)
    uint32_t link_width = 0;    // host slot width in lanes (0 = unknown); x16 beats x8 for weight load and PLE reads
};

// Per-card power ceiling of the reference rig (docs/RIG_POLICY.md, set_power_cap.sh): a 1200 W PSU allows 200 W per
// card for up to 3 cards and 150 W from 4. Planning checks every card against min(request ceiling, this).
inline double policy_cap_ceiling_w(size_t n_gpus) { return n_gpus <= 3 ? 200.0 : 150.0; }

struct PlacementRequest {
    Mode mode = Mode::Tp;
    uint32_t replicas = 0;              // DP only: whole-model replicas, 0 = one per GPU
    std::vector<PlacementGpu> gpus;
    std::vector<std::vector<Link>> links;  // links[src][dst]; empty = every pair bounces through the host
    double host_gbs = 10.0;             // host bounce bandwidth
    double cap_ceiling_w = 200.0;       // repo rule (3 GPUs, 1200 W PSU); placement_request_from_profile adopts the measured cap
    double cap_floor_w = 50.0;
    double psu_budget_w = 0.0;          // 0: not checked
    double host_w = 0.0;
    double bits_dense = 4.5, bits_expert = 3.0, bits_head = 8.5;
    uint32_t row_unit = shard::kRowUnit;
    double balance_tolerance = 0.03;
    uint64_t engram_bytes = 0;          // read-only host Engram/PLE blob, mapped once and shared by every replica
    uint64_t host_ram_bytes = 0;        // host RAM (from the profile's host_ram_gb); 0 = unknown, not checked
    // One copy of the model's device weights at the formats the support gate settled (universal::Executor::
    // model_bytes). When set it replaces the bits_* estimate: per-rank shares keep the planner's row/expert split
    // pattern and are scaled to this total, so placement and the format gate agree on every byte. 0 = estimate.
    uint64_t model_weight_bytes = 0;
};

struct PlacementGpuPlan {
    uint32_t gpu = 0;                   // index into PlacementRequest::gpus
    double weight_bytes = 0.0;          // resident weight bytes on this card
    double share = 0.0;                 // weight_bytes / total_weight_bytes
    double host_load_s = 0.0;           // modelled seconds to stream those weights in (0: slot width unknown)
    double vram_bytes = 0.0;
    bool fits = true;
};

struct PlacementPlan {
    Mode mode = Mode::Tp;
    bool ok = false;
    uint32_t n_gpus = 0;
    uint32_t tp_degree = 1;             // TP: number of cards holding one split model
    uint32_t dp_replicas = 1;           // DP: number of whole-model replicas
    bool allreduce = false;             // TP: n_gpus > 1; DP: never
    uint32_t links_pcie = 0, links_xgmi = 0, links_host_bounce = 0;
    uint64_t shared_host_bytes = 0;     // Engram/PLE mapped once for the whole plan, not per replica
    // Host-table residency. A table larger than host RAM is still mapped MAP_SHARED read-only, but only part of it
    // can stay in the page cache: the rest is read from storage on demand (the host.engram check says how much).
    // Never a refusal and never mlock'd; 1.0 when it fits or when host RAM is unknown.
    double engram_resident_fraction = 1.0;
    double unique_weight_bytes = 0.0;   // one copy of the model
    double total_weight_bytes = 0.0;    // sum over cards (DP: N copies)
    double duplication = 1.0;           // total_weight_bytes / unique_weight_bytes
    double allreduce_bytes_per_token = 0.0;  // fp16 hidden state one rank sends per layer; 0 without AllReduce
    double allreduce_us_per_layer = 0.0;     // ring model over the request's link matrix; 0 without AllReduce
    double max_share_error = 0.0;
    uint32_t slowest_gpu = 0;           // index into gpu[]: the card that streams its weights in last
    std::vector<PlacementGpuPlan> gpu;
    std::vector<Check> checks;
    std::string summary() const;
};

// Per-card weight share implied by measured bandwidth (sums to 1; equal split when no card reports bandwidth).
std::vector<double> shares_from_bandwidth(const std::vector<PlacementGpu>& gpus);

// hw_profile.json -> placement request: bandwidth, VRAM, caps and the link matrix. The profile carries no PCIe slot
// width, so host_gbs / link_width stay 0 (unknown) here; a caller that knows the slots fills them in and the plan
// then prefers the wider slot for the heaviest host transfers. Fails closed on an empty or invalid profile.
bool placement_request_from_profile(const hw::Profile& prof, Mode mode, PlacementRequest* out,
                                    std::string* err = nullptr);

PlacementPlan plan_placement(const ops::ModelDesc& m, const PlacementRequest& req);

// ---- all-reduce
enum class ArAlgo : uint8_t { Direct = 0, Ring = 1 };
const char* algo_name(ArAlgo a);

struct ArStep {
    uint32_t phase = 0;
    uint32_t src = 0, dst = 0;
    uint64_t begin = 0, end = 0;   // element range [begin, end)
    bool reduce = false;           // true: dst accumulates (Direct: staged, summed in rank order); false: copy
};

struct ArSchedule {
    ArAlgo algo = ArAlgo::Direct;
    uint64_t elems = 0;
    uint32_t elem_bytes = 2;
    uint32_t phases = 0;
    std::array<shard::Range, kGpus> chunk;  // owner ranges
    std::vector<ArStep> steps;
    double modeled_us = 0.0;
    bool canonical_order = false;           // every element summed as ((x0 + x1) + x2)
};

ArSchedule plan_allreduce(uint64_t elems, uint32_t elem_bytes, ArAlgo algo, const Tp3Config& cfg);
ArSchedule choose_allreduce(uint64_t elems, uint32_t elem_bytes, const Tp3Config& cfg);  // lower modeled time
// Executes the schedule on three float buffers (partials in, reduced result out). Returns false on a malformed
// schedule (overlapping / out-of-range steps).
bool simulate_allreduce(const ArSchedule& s, std::array<std::vector<float>, kGpus>& bufs, std::string* err = nullptr);

} // namespace vegajet::tp3
