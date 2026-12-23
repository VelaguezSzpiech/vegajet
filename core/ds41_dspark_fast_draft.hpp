// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_DSPARK_FAST_DRAFT=1 (default OFF): compile the three DSpark draft stages (mtp.0 / mtp.1 / mtp.2,
// 128 routed experts, top-3, shared expert), the sequential intra-block fixup and the balanced 3-way striped
// 32K FR-Spec draft head (10944 / 10944 / 10880 rows) into ONE pre-baked AQL replay:
//   * one submission (dispatches < 1536, the AQL chunk cap), zero host waits / roundtrips between stages 0..2;
//   * AMDA §2.3 fences: system_collective=1 only on cross-GPU AllReduce / BAR0 head-mailbox packets, AGENT
//     acquire/release on every same-GPU packet;
//   * direct_push_3() BAR0 push on the DSpark FFN AllReduce packets;
//   * lean <= 40 VGPR 6-wave W4/Q3 draft kernels with no bytecode fallback inside mtp.0/1/2.
//
// This header is pure host logic (no device / KFD ioctl) so the planner, preflight guards and the CPU parity
// paths are exercised offline.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace vegajet::vmplan {
struct TokenPlan;
}

namespace vegajet::ds41_dspark_fast_draft {

inline constexpr const char* kEnvVar = "VJ_DS41_DSPARK_FAST_DRAFT";
inline constexpr uint32_t kStages = 3u;             // mtp.0 / mtp.1 / mtp.2
inline constexpr uint32_t kDraftRows = 5u;          // dspark_block_size = 5 draft rows
inline constexpr uint32_t kDraftVerifyRows = 6u;    // anchor + 5 drafts
inline constexpr uint32_t kExperts = 128u;
inline constexpr uint32_t kTopK = 3u;
inline constexpr uint32_t kMaxVgpr = 40u;           // 6 waves/SIMD ceiling
inline constexpr uint32_t kTargetWaves = 6u;
inline constexpr uint32_t kMaxSingleSubmissionDispatches = 1536u;  // strict < (AQL chunk cap)
inline constexpr uint32_t kBar0FlagTiles = 64u;
inline constexpr uint32_t kShortlistRows = 32768u;
inline constexpr uint32_t kTpRanks = 3u;
inline constexpr uint32_t kShortlistGranule = 64u;
// Balanced 3-way striped 32K FR-Spec draft-head rows on TP=3: 10944 / 10944 / 10880.
inline constexpr uint32_t kShortlistRankRows[kTpRanks] = {10944u, 10944u, 10880u};

// Opt-in reader: unset / empty / 0 / off / false / no -> false; 1 / on / true / yes -> true.
// `getenv_fn` is injectable for tests (same convention as ds41_toggles_from_env).
inline bool env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    const char* v = getenv_fn ? getenv_fn(kEnvVar) : std::getenv(kEnvVar);
    return v && (std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 ||
                 std::strcmp(v, "true") == 0 || std::strcmp(v, "yes") == 0);
}

enum class FenceScope : uint8_t { Agent = 0, System = 1 };
enum class PacketKind : uint8_t {
    SameGpu = 0,              // intra-rank dispatch, AGENT fence, system_collective=0
    CrossGpuAllReduce = 1,    // BAR0 AllReduce + direct_push_3, SYSTEM fence, system_collective=1
    CrossGpuHeadMailbox = 2,  // BAR0 tropical-argmax head mailbox, SYSTEM fence, system_collective=1
};

const char* fence_scope_name(FenceScope s);
const char* packet_kind_name(PacketKind k);

// Lean kernel path required for each DSpark draft stage (mtp_attn_m4/m6, mtp_ffn_m4/m6).
struct StageKernelPath {
    uint32_t stage = 0;
    std::string tag;      // "mtp_attn_m4" / "mtp_attn_m6" / "mtp_ffn_m4" / "mtp_ffn_m6"
    std::string object;   // expected code object (diagnostic only, offline)
    bool w4_q3 = true;    // routed VJ_Q3_DOT8 + shared VJ_Q4_DOT8
    uint32_t vgpr_max = kMaxVgpr;
    uint32_t waves = kTargetWaves;
    bool bytecode_fallback = false;
    bool direct_push_3 = true;
};

struct Packet {
    uint32_t stage = 0;  // 0..2 = mtp stages, 3 = sequential intra-block fixup, 4 = striped head
    PacketKind kind = PacketKind::SameGpu;
    FenceScope acquire = FenceScope::Agent;
    FenceScope release = FenceScope::Agent;
    bool system_collective = false;
    bool bar0_push = false;
    bool direct_push_3 = false;
    bool host_wait_before = false;  // must stay false: zero host roundtrips between stages
    uint64_t kernel_object = 0;
    uint64_t va = 0;
    uint32_t ar_tiles = 0;
    uint32_t epoch = 0;
    uint32_t epoch_stream = 0;
    uint32_t grid_x = 1, grid_y = 1, grid_z = 1;
    uint32_t wg_x = 256, wg_y = 1, wg_z = 1;
    uint32_t kernarg_bytes = 0;
};

struct ReplayPlan {
    bool enabled = false;
    bool prebaked = false;
    bool single_submission = false;
    bool zero_host_waits_between_stages = false;
    uint32_t host_roundtrips_between_stages = 0;
    uint32_t stages = 0;
    std::vector<uint32_t> shortlist_rank_rows;
    std::vector<StageKernelPath> kernels;
    std::vector<Packet> packets;
    std::vector<std::pair<size_t, size_t>> stage_ranges;  // [begin,end) per stage 0..2
    size_t fixup_begin = 0, fixup_end = 0;
    size_t head_begin = 0, head_end = 0;
    size_t dispatch_count() const { return packets.size(); }
};

struct ReplayConfig {
    uint32_t tp = kTpRanks;
    uint32_t draft_rows = kDraftRows;
    uint32_t verify_rows = kDraftVerifyRows;
    uint32_t experts = kExperts;
    uint32_t top_k = kTopK;
    uint32_t dim = 5120u;
    uint32_t inter = 2304u;
    uint32_t shortlist_rows = kShortlistRows;
    uint64_t base_va = 0x100000ull;
    uint64_t kernel_va_base = 0x400000ull;
    uint32_t start_epoch = 1u;
    bool include_fixup = true;
    bool include_head = true;
};

std::vector<uint32_t> balanced_shortlist_rows(uint32_t rows = kShortlistRows, uint32_t tp = kTpRanks);

// Build the single pre-baked AQL replay for the three DSpark stages + fixup + striped head.
ReplayPlan build_replay(const ReplayConfig& cfg, std::string* why = nullptr);

struct PreflightResult {
    bool ok = true;
    std::string why;
    uint64_t dispatches = 0;
};

// Host preflight: dispatches < 1536, non-zero VAs / kernel objects, monotonic non-zero BAR0 epochs,
// ar_tiles <= 64, system_collective=1 ONLY on cross-GPU AR/mailbox packets, AGENT fences on same-GPU
// packets, lean <=40 VGPR / 6-wave W4/Q3 kernels with no bytecode fallback, balanced 32K head stripes.
PreflightResult preflight_replay(const ReplayPlan& plan, uint64_t prev_epoch_stream0 = 0,
                                 uint64_t prev_epoch_stream1 = 0);

// Validate a lowered TokenPlan when VJ_DS41_DSPARK_FAST_DRAFT=1: every mtp.0/1/2 launch carries the
// fast-draft attrs (single prebaked replay, zero host waits, lean W4/Q3, no bytecode fallback) and the
// DSpark head is the balanced 3-way striped 32K shortlist.
bool validate_lowered_plan(const vmplan::TokenPlan& plan, std::string* why = nullptr);

// ------------------------------------------------------------------------------------------------
// CPU numerical parity (offline, no device): the standard bytecode/host-roundtrip DSpark path vs the
// fast single-replay path. Both run the same 3-stage 128-expert top-3 MoE math at the model's dims;
// the fast path batches the 3 stages + sequential intra-block fixup + balanced 3-way striped head.
// ------------------------------------------------------------------------------------------------
struct DsparkCpuStageWeights {
    std::vector<float> norm_w;         // [dim]
    std::vector<float> attn_w;         // [dim][dim]
    std::vector<float> router_w;       // [experts][dim]
    std::vector<float> gate_w;         // [experts][inter][dim] (Q3 routed)
    std::vector<float> up_w;           // [experts][inter][dim] (Q3 routed)
    std::vector<float> down_w;         // [experts][dim][inter] (Q3 routed)
    std::vector<float> shared_gate_w;  // [inter][dim] (W4 shared)
    std::vector<float> shared_up_w;    // [inter][dim] (W4 shared)
    std::vector<float> shared_down_w;  // [dim][inter] (W4 shared)
};

struct DsparkCpuModel {
    uint32_t dim = 16u, inter = 8u, experts = 8u, top_k = 3u, draft_rows = 5u;
    uint32_t vocab = 32768u, shortlist_rows = kShortlistRows;
    float swiglu_limit = 10.0f, route_scale = 1.5f, norm_eps = 1e-20f;
    std::vector<DsparkCpuStageWeights> stage;  // exactly 3
    std::vector<float> fixup_alpha;            // [draft_rows]
    std::vector<float> head_norm_w;            // [dim]
    std::vector<float> head_w;                 // [vocab][dim]
    std::vector<float> head_bias;              // [draft_rows]
    std::vector<uint32_t> rowmap;              // [shortlist_rows] shortlist row -> global token id
};

struct DsparkCpuInput {
    std::vector<float> hidden;  // [draft_rows][dim]
};

struct DsparkCpuOutput {
    std::vector<float> hidden;         // [draft_rows][dim]
    std::vector<float> logits;         // [draft_rows][vocab]
    std::vector<int32_t> tokens;       // [draft_rows]
    std::vector<float> confidence;     // [draft_rows]
    uint32_t host_roundtrips_between_stages = 0;
    uint32_t stages = 0;
    uint32_t head_shard_rows[3] = {0u, 0u, 0u};
    bool used_prebaked_single_replay = false;
};

DsparkCpuModel make_cpu_model(const ReplayConfig& cfg, uint64_t seed = 0x9E3779B97F4A7C15ull);
DsparkCpuOutput standard_draft_cpu(const DsparkCpuModel& m, const DsparkCpuInput& in);
DsparkCpuOutput fast_draft_cpu(const DsparkCpuModel& m, const DsparkCpuInput& in);
double rel_l2(const std::vector<float>& got, const std::vector<float>& ref);

}  // namespace vegajet::ds41_dspark_fast_draft
