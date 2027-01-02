// SPDX-License-Identifier: AGPL-3.0-only
#include "core/eq2_moe_dispatch.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace vegajet::eq2 {
namespace {

// -1 = not resolved yet, 0 = off, 1 = on. Resolved once: a decode loop must never call getenv() per token, and a
// toggle that moved under the runtime's feet would make the two arms of an A/B unmeasurable.
int g_stagger = -1;
int g_m1 = -1;

// `v` is the value of a getenv("VEGAJET_...") written at the call site, so every variable this module reads stays a
// literal in the source (tests/test_cli_reference.py can only check release/docs/CLI_REFERENCE.md against literals).
int read_flag(const char* v) {
    return (v && std::strcmp(v, "1") == 0) ? 1 : 0;
}

Eq2Dispatch refused(Eq2Dispatch d, const char* why) noexcept {
    d.ok = false;
    d.why = why;
    d.plan = Eq2ExpertUnionPlan{};
    d.gu = Eq2WeightLayout{};
    d.down = Eq2WeightLayout{};
    d.n_union = 0;
    d.n_slots = 0;
    d.gu_grid[0] = d.gu_grid[1] = d.gu_grid[2] = 0;
    d.down_grid[0] = d.down_grid[1] = d.down_grid[2] = 0;
    d.k_start_wg0 = 0;
    return d;
}

uint32_t ceil_div(uint32_t a, uint32_t b) { return b ? (a + b - 1u) / b : 0u; }

float silu(float x) { return x / (1.0f + std::exp(-x)); }

// IEEE binary16 -> binary32. The plane scales are FP16 in every Eq2WeightLayout, and this module must not depend
// on the repacker (a kernel-adjacent header) to decode one.
float fp16_to_f32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t expo = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (expo == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 127u - 15u + 1u;
            uint32_t m = mant;
            while ((m & 0x400u) == 0u) {
                m <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (expo == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((expo + 127u - 15u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof f);
    return f;
}

// The per-32-weight block dot of one plane row against one quantized activation row: int32 products of the stored
// codes against the Q8 codes, scaled by the weight scale and the activation scale, accumulated in FP32 in block
// order -- the order both union kernels use, so the CPU result is the launch result.
float dot_plane(const Eq2PlaneView& v, uint32_t row, const int8_t* q, const float* qd) {
    const bool q4 = v.lay.format == static_cast<uint32_t>(WeightFormat::VJ_Q4_DOT8);
    const uint32_t groups = v.lay.scale_row_bytes / 2u;
    const uint8_t* code_row = v.code + static_cast<size_t>(row) * v.lay.code_row_stride;
    const uint16_t* scale_row = v.scale + static_cast<size_t>(row) * (v.lay.scale_row_stride / 2u);
    const uint32_t group_bytes = q4 ? 16u : 12u;
    float acc = 0.0f;
    for (uint32_t g = 0; g < groups; ++g) {
        const uint8_t* block = code_row + g * group_bytes;
        int32_t dot = 0;
        for (uint32_t c = 0; c < 32u; ++c) {
            int32_t w;
            if (q4) {
                const uint8_t byte = block[c % 16u];
                w = static_cast<int32_t>(((c >= 16u) ? (byte >> 4) : (byte & 0x0Fu)) ^ 8u) - 8;  // two's complement, as repacked
            } else {
                const uint32_t lw = (c / 16u) * 4u + ((c % 16u) / 4u);
                uint32_t u = (block[lw] >> (2u * (c % 4u))) & 0x3u;
                if (block[8u + c / 8u] & (1u << (c % 8u))) u |= 0x4u;
                w = static_cast<int32_t>(u ^ 4u) - 4;
            }
            dot += w * static_cast<int32_t>(q[g * 32u + c]);
        }
        acc += static_cast<float>(dot) * fp16_to_f32(scale_row[g]) * qd[g];
    }
    return acc;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

} // namespace

// ---------------------------------------------------------------------------------------------------
// Watchpoints A and B
// ---------------------------------------------------------------------------------------------------
bool stagger_enabled() {
    if (g_stagger < 0) g_stagger = read_flag(std::getenv("VEGAJET_EQ2_STAGGER"));
    return g_stagger == 1;
}

void stagger_set_enabled_for_test(int value) { g_stagger = value > 0 ? 1 : (value == 0 ? 0 : -1); }

bool m1_union_enabled() {
    if (g_m1 < 0) g_m1 = read_flag(std::getenv("VEGAJET_EQ2_M1"));
    return g_m1 == 1;
}

void m1_set_enabled_for_test(int value) { g_m1 = value > 0 ? 1 : (value == 0 ? 0 : -1); }

// ---------------------------------------------------------------------------------------------------
// Roles
// ---------------------------------------------------------------------------------------------------
const char* eq2_kernel_symbol(Eq2Kernel k) noexcept {
    switch (k) {
        case Eq2Kernel::GuDot8: return "vj_moe_eq2_gu_dot8_kernel";
        case Eq2Kernel::GuQ3: return "vj_moe_eq2_gu_q3_kernel";
        case Eq2Kernel::DownDot8: return "vj_moe_eq2_down_dot8_kernel";
    }
    return "";
}

Eq2Kernel eq2_gu_kernel_for(WeightFormat f) noexcept {
    return f == WeightFormat::VJ_Q3_DOT8 ? Eq2Kernel::GuQ3 : Eq2Kernel::GuDot8;
}

bool eq2_role_is_routed_expert(Eq2PlaneRole role) noexcept {
    return role == Eq2PlaneRole::RoutedExpertGateUp || role == Eq2PlaneRole::RoutedExpertDown;
}

const char* eq2_role_name(Eq2PlaneRole role) noexcept {
    switch (role) {
        case Eq2PlaneRole::RoutedExpertGateUp: return "routed expert gate/up";
        case Eq2PlaneRole::RoutedExpertDown: return "routed expert down";
        case Eq2PlaneRole::SharedExpert: return "shared expert";
        case Eq2PlaneRole::Dense: return "dense mixer";
        case Eq2PlaneRole::Router: return "router";
        case Eq2PlaneRole::LmHead: return "LM head";
    }
    return "";
}

// Watchpoint C. VJ_Q3_DOT8 carries 3 bits per weight in 12 B blocks; on a tensor whose output is not re-routed
// through a top-k combine the extra error is not averaged over experts and lands directly in the logits, so the
// role guard is a hard refusal rather than a warning.
const char* eq2_q3_role_violation(Eq2PlaneRole role) noexcept {
    if (eq2_role_is_routed_expert(role)) return nullptr;
    return "moe union: VJ_Q3_DOT8 is only legal on routed MoE expert planes";
}

const char* eq2_union_role_violation(Eq2PlaneRole role) noexcept {
    if (eq2_role_is_routed_expert(role)) return nullptr;
    return "moe union: only routed MoE expert planes are served by the union kernels";
}

// ---------------------------------------------------------------------------------------------------
// Dispatch preparation
// ---------------------------------------------------------------------------------------------------
Eq2Dispatch prepare_eq2_dispatch(const Eq2DispatchRequest& req) noexcept {
    Eq2Dispatch d{};
    const Eq2LayerShape& s = req.shape;

    if (const char* why = eq2_union_role_violation(req.role)) return refused(d, why);
    if (s.format == WeightFormat::VJ_Q3_DOT8) {
        if (const char* why = eq2_q3_role_violation(req.role)) return refused(d, why);
    }
    // Watchpoint B: a single-token batch stays on the raw M=1 super-kernel unless it is explicitly opted in.
    if (req.routing.M == 1u && !m1_union_enabled())
        return refused(d, "moe union: M=1 is served by the raw super-kernel (set VEGAJET_EQ2_M1=1 to opt in)");

    const UnionGeometry geom{s.experts, s.ff_local, s.d_model, s.top_k, s.tp_world};
    if (const char* why = union_geometry_violation(geom)) return refused(d, why);
    if (req.routing.top_k != s.top_k) return refused(d, "moe union: routing top_k disagrees with the layer shape");
    if (!union_slots_fit(req.routing.M, s.top_k))
        return refused(d, "moe union: token batch does not fit the frozen slot bound");

    // One rank carries a whole plane or a quantum-32 column shard of it, so the shard must be the frozen width.
    if (s.tp_world == 3u) {
        if (s.ff_local != tp3_shard_cols(s.tp_rank))
            return refused(d, "moe union: expert width is not this rank's frozen TP=3 shard");
    } else if ((s.ff_local % kQuantumCols) != 0u) {
        return refused(d, "moe union: expert width is not a whole number of 32-column scale groups");
    }

    // Every rank carries a column shard of the SAME experts, so the planned union is the full one and the rank
    // only changes the column range each plane decodes.
    const uint32_t col_begin = s.tp_world == 3u ? tp3_shard_begin(s.tp_rank) : 0u;
    Eq2WeightLayout gu = make_layout(s.format, s.ff_local, s.d_model, 0u, 1u, 0u);
    Eq2WeightLayout down = make_layout(s.format, s.d_model, s.ff_local, s.tp_world == 3u ? s.tp_rank : 0u,
                                       s.tp_world == 3u ? 3u : 1u, col_begin);
    if (!layout_ok(gu)) return refused(d, "moe union: the gate/up plane layout is not serviceable");
    if (!layout_ok(down)) return refused(d, "moe union: the down plane layout is not serviceable");

    Eq2RoutingInput in = req.routing;
    in.tp_world = s.tp_world;
    in.tp_rank = s.tp_rank;
    const Eq2UnionBuildResult built = build_union_plan(in);
    if (!built.ok) return refused(d, built.why ? built.why : "moe union: routing was refused");
    if (const char* why = packed_plan_violation(built.plan)) return refused(d, why);

    d.ok = true;
    d.why = nullptr;
    d.format = s.format;
    d.gu_kernel = eq2_gu_kernel_for(s.format);
    d.plan = built.plan;
    d.gu = gu;
    d.down = down;
    d.M = built.plan.M;
    d.top_k = s.top_k;
    d.n_union = built.plan.n_union;
    d.n_slots = built.plan.n_slots;
    d.block = kEq2Threads;
    d.gu_lds_bytes = eq2_gu_lds_bytes();
    d.down_lds_bytes = eq2_down_lds_bytes();
    // GU: one workgroup per 32-column output tile per union expert. Down: one workgroup per 16 output rows, and the
    // kernel walks the whole union itself so the row grid is the only dimension.
    d.gu_grid[0] = ceil_div(s.ff_local, kEq2TileCols);
    d.gu_grid[1] = built.plan.n_union;
    d.gu_grid[2] = 1u;
    d.down_grid[0] = ceil_div(s.d_model, kEq2DownRowsPerWg);
    d.down_grid[1] = 1u;
    d.down_grid[2] = 1u;
    d.k_tiles = gu.num_k_tiles;
    // Watchpoint A: the TCC stagger is off unless asked for, so a union benchmark measures dedup + cache hints.
    d.stagger = stagger_enabled() && d.k_tiles > 0u;
    d.k_start_wg0 = eq2_dispatch_k_start(d, 0u);
    return d;
}

// ---------------------------------------------------------------------------------------------------
// Submit seam
// ---------------------------------------------------------------------------------------------------
namespace {

Eq2SubmitFn g_submit = nullptr;
void* g_submit_user = nullptr;
Eq2SubmitStats g_stats{};

} // namespace

void eq2_install_submit(Eq2SubmitFn fn, void* user) noexcept {
    g_submit = fn;
    g_submit_user = user;
}

Eq2SubmitStats eq2_submit_stats() noexcept { return g_stats; }
void eq2_submit_stats_reset() noexcept { g_stats = Eq2SubmitStats{}; }

bool eq2_union_serviceable() noexcept { return moe_union_enabled() && g_submit != nullptr; }

const char* eq2_dispatch_moe_batch(const Eq2DispatchRequest& req) noexcept {
    ++g_stats.batches;
    if (!moe_union_enabled()) {
        ++g_stats.refused;
        return "moe union: VEGAJET_EQ2_MOE_UNION is off";
    }
    const Eq2Dispatch d = prepare_eq2_dispatch(req);
    if (!d.ok) {
        ++g_stats.refused;
        return d.why ? d.why : "moe union: batch was refused";
    }
    ++g_stats.prepared;
    if (g_submit == nullptr) {
        // Fail closed: a CPU-only build has no sink, so an enabled toggle refuses the batch instead of letting the
        // caller believe the union pass ran. Refusing is diagnosable; a silent fall-back is not.
        ++g_stats.no_sink;
        return "moe union: no device sink is installed for the union kernels";
    }
    if (!g_submit(d, g_submit_user)) {
        ++g_stats.sink_rejected;
        return "moe union: the device sink rejected the union batch";
    }
    ++g_stats.submitted;
    return nullptr;
}

// ---------------------------------------------------------------------------------------------------
// CPU execution of the union pass
// ---------------------------------------------------------------------------------------------------
void eq2_quantize_q8(const float* x, uint32_t n, Eq2Q8Row row) noexcept {
    const uint32_t groups = (n + 31u) / 32u;
    for (uint32_t b = 0; b < groups && b < row.groups; ++b) {
        float amax = 0.0f;
        for (uint32_t i = 0; i < 32u && b * 32u + i < n; ++i) amax = std::max(amax, std::fabs(x[b * 32u + i]));
        const float d = amax > 0.0f ? amax / 127.0f : 0.0f;
        row.d[b] = d;
        for (uint32_t i = 0; i < 32u && b * 32u + i < n; ++i) {
            long r = 0;
            if (d > 0.0f) r = std::lround(static_cast<double>(x[b * 32u + i] / d));
            row.q[b * 32u + i] = static_cast<int8_t>(std::max(-127L, std::min(127L, r)));
        }
    }
}

const char* run_eq2_expert_union_cpu(const Eq2Dispatch& dispatch, const Eq2PlanSource& src, const Eq2CpuCall& call,
                                     uint64_t* profile_dots) noexcept {
    if (!dispatch.ok) return dispatch.why ? dispatch.why : "moe union: dispatch is not prepared";
    if (src.fn == nullptr) return "moe union: no plane source";
    if (call.nranks == 0u || call.nranks > 3u) return "moe union: rank count must be 1..3";
    if (call.x == nullptr || call.route_w == nullptr || call.out == nullptr) return "moe union: null operand";

    const uint32_t M = dispatch.plan.M;
    const uint32_t d_model = dispatch.gu.cols;
    if (M == 0u || d_model == 0u || dispatch.gu.rows == 0u) return "moe union: empty geometry";
    // Under TP=3 each rank carries a different column shard, so the product width is the plane's own row count and
    // the buffers are sized for the widest shard.
    const uint32_t ff_max = kTp3TotalCols;

    // Activations are quantized once per token, exactly as the runtime quantizes them for the pass.
    const uint32_t x_groups = (d_model + 31u) / 32u;
    const uint32_t ff_groups = (ff_max + 31u) / 32u;
    std::vector<int8_t> xq(static_cast<size_t>(M) * x_groups * 32u, 0);
    std::vector<float> xd(static_cast<size_t>(M) * x_groups, 0.0f);
    for (uint32_t t = 0; t < M; ++t) {
        const size_t off = static_cast<size_t>(t) * x_groups * 32u;
        eq2_quantize_q8(call.x + static_cast<size_t>(t) * d_model, d_model,
                        Eq2Q8Row{xq.data() + off, xd.data() + static_cast<size_t>(t) * x_groups, x_groups});
    }

    std::vector<float> prod(ff_max, 0.0f);
    std::vector<int8_t> pq(static_cast<size_t>(ff_groups) * 32u, 0);
    std::vector<float> pd(ff_groups, 0.0f);
    std::vector<float> y(d_model, 0.0f);
    uint64_t dots = 0;

    // One pass per union expert: the expert's planes are visited once and applied to every slot that selected it.
    for (uint32_t e = 0; e < dispatch.plan.n_union; ++e) {
        const ExpertEntry& ex = dispatch.plan.experts[e];
        std::vector<Eq2PlaneView> gate(call.nranks), up(call.nranks), down(call.nranks);
        for (uint32_t r = 0; r < call.nranks; ++r) {
            if (!src.fn(src.user, r, Eq2Mat::Gate, ex.expert_id, &gate[r])) return "moe union: a gate plane is missing";
            if (!src.fn(src.user, r, Eq2Mat::Up, ex.expert_id, &up[r])) return "moe union: an up plane is missing";
            if (!src.fn(src.user, r, Eq2Mat::Down, ex.expert_id, &down[r])) return "moe union: a down plane is missing";
            if (!gate[r].ok() || !up[r].ok() || !down[r].ok()) return "moe union: a plane layout is not serviceable";
            if (gate[r].lay.rows != up[r].lay.rows || gate[r].lay.rows != down[r].lay.cols)
                return "moe union: a plane shape disagrees with the layer geometry";
        }
        for (uint32_t s = 0; s < ex.slot_count; ++s) {
            const SlotRef& slot = dispatch.plan.slots[ex.slot_begin + s];
            if (slot.token_idx >= M) return "moe union: a slot names a token outside the batch";
            if (slot.slot_idx >= dispatch.top_k) return "moe union: a slot names a routing weight outside top_k";
            const uint32_t t = slot.token_idx;
            const int8_t* act_q = xq.data() + static_cast<size_t>(t) * x_groups * 32u;
            const float* act_d = xd.data() + static_cast<size_t>(t) * x_groups;
            for (uint32_t i = 0; i < d_model; ++i) y[i] = 0.0f;
            for (uint32_t r = 0; r < call.nranks; ++r) {
                const uint32_t ff = gate[r].lay.rows;
                if (ff > ff_max) return "moe union: a plane is wider than the expert plane";
                for (uint32_t f = 0; f < ff; ++f) {
                    const float g = dot_plane(gate[r], f, act_q, act_d);
                    const float u = dot_plane(up[r], f, act_q, act_d);
                    prod[f] = silu(g) * u;
                    dots += 2u;
                }
                if (!all_finite(prod)) return "moe union: a gate/up intermediate is not finite";
                eq2_quantize_q8(prod.data(), ff, Eq2Q8Row{pq.data(), pd.data(), ff_groups});
                for (uint32_t i = 0; i < d_model; ++i) {
                    y[i] += dot_plane(down[r], i, pq.data(), pd.data());
                    ++dots;
                }
                if (!all_finite(y)) return "moe union: a down intermediate is not finite";
            }
            const float w = call.route_w[static_cast<size_t>(t) * dispatch.top_k + slot.slot_idx];
            if (!std::isfinite(w)) return "moe union: a routing weight is not finite";
            for (uint32_t i = 0; i < d_model; ++i)
                call.out[static_cast<size_t>(t) * d_model + i] += w * y[i];
        }
    }
    if (profile_dots != nullptr) *profile_dots = dots;
    return nullptr;
}

} // namespace vegajet::eq2
