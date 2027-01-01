// SPDX-License-Identifier: AGPL-3.0-only
// Equation 2 MoE union dispatch: the host half that turns routing into launched work.
//
// The frozen ABI (ops/kernels/vj_moe_eq2_desc.hpp) plus the CPU planner (core/eq2_union_planner.hpp) describe
// WHAT one union batch is. This module is the layer between them and the runtime:
//
//   prepare_eq2_dispatch()   validates geometry, batch shape and plane layout, builds the Eq2ExpertUnionPlan,
//                            picks the union kernel that serves the plane format and derives the launch shape
//                            (grid, block, static LDS) plus whether the k_start stagger applies. Nothing is
//                            submitted when it refuses, and the refusal is a static reason, so a caller can
//                            fail closed with a diagnosable message instead of a silent per-slot fallback.
//   eq2_dispatch_moe_batch() prepare + submit through the installed sink. Used by the VM.
//   run_eq2_expert_union_cpu() the CPU execution of the three union kernels: same planes, same int32 dot,
//                            same FP32 accumulation order, same Tsz ordering, so a CPU call and a device launch
//                            of the same dispatch compute the same numbers.
//
// Three orchestrator watchpoints are enforced here, each independently switchable so an A/B measures one
// change at a time:
//
//   A  k_start TCC stagger      : OFF by default. VEGAJET_EQ2_STAGGER=1 turns the per-workgroup K-tile rotation
//                                 on. With it off the union pass is measured as dedup + cache hints only.
//   B  single-token union       : OFF by default. M == 1 keeps the raw M=1 super-kernel fusion; VEGAJET_EQ2_M1=1
//                                 opts a 1-token batch into the union path for parity/experiment only.
//   C  VJ_Q3_DOT8 role          : VJ_Q3_DOT8 is only legal on ROUTED MoE expert planes. The hard refusal lives in
//                                 the repacker (core/eq2_quant_repack.cpp, eq2_plane_layout), which is the only
//                                 place a plane format is ever requested; this module re-exports the same rule
//                                 (eq2_q3_role_violation) so a caller that already knows the role can apply it
//                                 before paying for a repack, and so bind can check the structural half.
#pragma once

#include "core/eq2_moe_union.hpp"
#include "core/eq2_union_planner.hpp"
#include "ops/kernels/vj_moe_eq2_desc.hpp"

#include <cstddef>
#include <cstdint>

namespace vegajet::eq2 {

// ---------------------------------------------------------------------------------------------------
// Watchpoints A and B: independent sub-toggles, all resolved once per process (no getenv in a decode loop).
// ---------------------------------------------------------------------------------------------------
// Watchpoint A: k_start TCC stagger. Default OFF.
bool stagger_enabled();
void stagger_set_enabled_for_test(int value);

// Watchpoint B: a single-token (M == 1) union batch. Default OFF: the raw M=1 super-kernel owns that shape.
bool m1_union_enabled();
void m1_set_enabled_for_test(int value);

// The smallest token batch the union path serves unless watchpoint B explicitly opts M == 1 in.
inline constexpr uint32_t kMinUnionM = 2u;

// ---------------------------------------------------------------------------------------------------
// Kernel roles and plane roles
// ---------------------------------------------------------------------------------------------------
enum class Eq2Kernel : uint8_t { GuDot8 = 0, GuQ3 = 1, DownDot8 = 2 };

// Exported kernel symbol of a role; the names are the ones ops/kernels/hsaco_gates.txt pins.
const char* eq2_kernel_symbol(Eq2Kernel k) noexcept;

// The GU kernel that decodes a plane of this format: VJ_Q3_DOT8 needs the zero-LUT merge path.
Eq2Kernel eq2_gu_kernel_for(WeightFormat f) noexcept;

// Role of a plane inside the artifact (mirrors quant::Eq2Role without dragging the repacker into the VM).
enum class Eq2PlaneRole : uint8_t {
    RoutedExpertGateUp = 0,
    RoutedExpertDown = 1,
    SharedExpert = 2,
    Dense = 3,
    Router = 4,
    LmHead = 5,
};

bool eq2_role_is_routed_expert(Eq2PlaneRole role) noexcept;
const char* eq2_role_name(Eq2PlaneRole role) noexcept;

// Watchpoint C: nullptr when a VJ_Q3_DOT8 plane may have this role, otherwise the static refusal reason.
const char* eq2_q3_role_violation(Eq2PlaneRole role) noexcept;

// True when `role` is one either union kernel may serve at all (routed expert gate/up or down).
const char* eq2_union_role_violation(Eq2PlaneRole role) noexcept;

// ---------------------------------------------------------------------------------------------------
// Dispatch request / dispatch
// ---------------------------------------------------------------------------------------------------
// Geometry of one routed-MoE expert layer on this rank, in the units the frozen ABI uses.
struct Eq2LayerShape {
    uint32_t experts = 0;    // routed experts per layer
    uint32_t d_model = 0;    // model width
    uint32_t ff_local = 0;   // expert intermediate width carried by THIS rank
    uint32_t top_k = 0;      // experts per token
    uint32_t tp_rank = 0;    // 0 .. tp_world-1
    uint32_t tp_world = 1;   // 1 (replicated) or 3 (expert + column parallel)
    WeightFormat format = WeightFormat::VJ_Q4_DOT8;  // code format of the expert planes on this rank
};

struct Eq2DispatchRequest {
    Eq2LayerShape shape{};
    Eq2RoutingInput routing{};
    Eq2PlaneRole role = Eq2PlaneRole::RoutedExpertGateUp;
};

// Everything one union launch needs. `ok == false` means nothing may be submitted and `why` says why; on
// refusal every derived field is left zeroed so a caller cannot launch a half-built batch.
struct Eq2Dispatch {
    bool ok = false;
    const char* why = nullptr;

    Eq2Kernel gu_kernel = Eq2Kernel::GuDot8;
    WeightFormat format = WeightFormat::VJ_Q4_DOT8;
    Eq2ExpertUnionPlan plan{};
    Eq2WeightLayout gu{};    // gate/up planes: rows = ff_local, cols = d_model
    Eq2WeightLayout down{};  // down plane: rows = d_model, cols = ff_local at the shard's column offset

    uint32_t M = 0;
    uint32_t top_k = 0;
    uint32_t n_union = 0;
    uint32_t n_slots = 0;

    // Launch shape of the two passes. block is kEq2Threads for every union kernel.
    uint32_t gu_grid[3] = {0u, 0u, 0u};
    uint32_t down_grid[3] = {0u, 0u, 0u};
    uint32_t block = 0;
    uint32_t gu_lds_bytes = 0;    // static LDS the GU kernel reserves
    uint32_t down_lds_bytes = 0;  // static LDS the down kernel reserves

    bool stagger = false;         // watchpoint A: is the k_start rotation active for this dispatch
    uint32_t k_tiles = 0;         // TCC K tiles the stagger would rotate over
    uint32_t k_start_wg0 = 0;     // k_start for workgroup 0 (0 whenever the stagger is off)
};

// Validates, plans and derives the launch shape. Pure: no allocation beyond the plan, no I/O, no submission.
Eq2Dispatch prepare_eq2_dispatch(const Eq2DispatchRequest& req) noexcept;

// k_start of a workgroup for this dispatch: 0 when the stagger is off, otherwise the frozen rotation.
inline uint32_t eq2_dispatch_k_start(const Eq2Dispatch& d, uint32_t wg_id) noexcept {
    return d.stagger ? k_start(wg_id, d.k_tiles) : 0u;
}

// ---------------------------------------------------------------------------------------------------
// Submit seam
// ---------------------------------------------------------------------------------------------------
// Installed by whatever can actually enqueue the union kernels. A boolean sink: true = the batch was
// submitted, false = it was not, and the caller must treat the batch as unserviceable (fail closed).
// A CPU-only build installs nothing, so enabling the toggle without a device sink refuses every batch
// instead of pretending the batch ran.
using Eq2SubmitFn = bool (*)(const Eq2Dispatch& dispatch, void* user);

void eq2_install_submit(Eq2SubmitFn fn, void* user) noexcept;

// True when this process can actually service a union batch right now: the toggle is on and a sink is installed.
// The VM consults this before it commits a layer to the union path, so an enabled toggle without a device sink
// fails closed and says so instead of silently running the per-slot path under a flag that claims otherwise.
bool eq2_union_serviceable() noexcept;

struct Eq2SubmitStats {
    uint64_t prepared = 0;   // dispatches that passed every check
    uint64_t submitted = 0;  // dispatches handed to the sink that accepted them
    uint64_t refused = 0;    // requests the planner refused
    uint64_t no_sink = 0;    // prepared, but no sink installed: refused rather than silently per-slot
    uint64_t sink_rejected = 0;
    uint64_t batches = 0;    // total calls
};
Eq2SubmitStats eq2_submit_stats() noexcept;
void eq2_submit_stats_reset() noexcept;

// prepare + submit. nullptr on success, else the static refusal reason (also the "no sink" case).
const char* eq2_dispatch_moe_batch(const Eq2DispatchRequest& req) noexcept;

// ---------------------------------------------------------------------------------------------------
// CPU execution of the union kernels
// ---------------------------------------------------------------------------------------------------
// One plane as the kernels see it: `code` holds rows * code_row_stride bytes, `scale` holds
// rows * (scale_row_stride / 2) FP16 values. Both are the plane's OWN base pointers (row 0).
struct Eq2PlaneView {
    const uint8_t* code = nullptr;
    const uint16_t* scale = nullptr;
    Eq2WeightLayout lay{};
    bool ok() const { return code != nullptr && scale != nullptr && lay_ok(); }
    bool lay_ok() const { return layout_ok(lay); }
};

enum class Eq2Mat : uint8_t { Gate = 0, Up = 1, Down = 2 };

// Plane lookup for one (rank, matrix, expert). Returns false when that plane does not exist, which the union
// pass treats as a malformed batch rather than as zeros.
using Eq2PlaneFn = bool (*)(void* user, uint32_t rank, Eq2Mat mat, uint32_t expert_id, Eq2PlaneView* out);

struct Eq2PlanSource {
    Eq2PlaneFn fn = nullptr;
    void* user = nullptr;
};

// Q8 quantization of an activation row, exactly as the VM's quantizer produces it: one FP16-free scale
// (FP32 here, matching GemvQ8 scratch) per 32-weight group, nearest-integer codes clamped to [-127, 127].
struct Eq2Q8Row {
    int8_t* q = nullptr;   // groups * 32 entries
    float* d = nullptr;    // groups entries
    uint32_t groups = 0;
};

void eq2_quantize_q8(const float* x, uint32_t n, Eq2Q8Row row) noexcept;

struct Eq2CpuCall {
    uint32_t nranks = 1;            // TP ranks this batch runs over (1 or 3)
    const float* x = nullptr;       // [M][d_model] FP32 activations
    const float* route_w = nullptr; // [M][top_k] routing weights
    float* out = nullptr;           // [M][d_model], ACCUMULATED into (the layer's weighted combine adds)
};

// Runs the dispatch on the CPU. Returns nullptr on success, otherwise the static reason it refused (malformed
// planes, non-finite intermediate, missing plane). All scratch is local to the call.
const char* run_eq2_expert_union_cpu(const Eq2Dispatch& dispatch, const Eq2PlanSource& src, const Eq2CpuCall& call,
                                     uint64_t* profile_dots = nullptr) noexcept;

// ---------------------------------------------------------------------------------------------------
// Workgroup shape and static LDS of the union kernels.
//
// These are properties of ops/kernels/vj_moe_eq2.hip, mirrored here so the host can size and validate a
// launch without including a HIP translation unit. Both sides pin the same literals with static_asserts, so
// a change on either side fails to compile on the other instead of quietly disagreeing about a grid.
// ---------------------------------------------------------------------------------------------------
inline constexpr uint32_t kEq2Threads = 256u;        // 4 waves of 16-lane groups
inline constexpr uint32_t kEq2ActSlice = 512u;       // bytes of one K chunk of activations (16 x 32-weight blocks)
inline constexpr uint32_t kEq2HitStage = 4u;         // down: routed slots staged per pass
inline constexpr uint32_t kEq2TileCols = 32u;        // GU output columns per workgroup (one INT8 block)
inline constexpr uint32_t kEq2DownRowsPerWg = 16u;   // down output rows per workgroup

// GU: activations of all M tokens, their scale words, both accumulator planes, and the quantized product tile.
// Down: the activation staging of kEq2HitStage routed slots plus lane-private LDS partials.
inline constexpr uint32_t eq2_gu_lds_bytes() {
    return kMaxM * kEq2ActSlice + kMaxM * 16u * 4u + 2u * kMaxM * kEq2Threads * 4u + kLdsTileBytes;
}
inline constexpr uint32_t eq2_down_lds_bytes() { return kEq2HitStage * kEq2ActSlice + down_partial_count() * sizeof(float); }

static_assert(eq2_gu_lds_bytes() == 25216u, "GU kernel static LDS drifted from ops/kernels/vj_moe_eq2.hip");
static_assert(eq2_down_lds_bytes() == 10240u, "down kernel static LDS drifted from ops/kernels/vj_moe_eq2.hip");

} // namespace vegajet::eq2
