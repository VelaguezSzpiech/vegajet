// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// DS41 batched-verify launch collapse (VJ_DS41_VERIFY_LAUNCH_COLLAPSE=1), M = 2..6.
//
// One v5 dense GEMV launch absorbs the adjacent same-card packets that only fed it or
// only consumed it:
//   head  [vj_woa_w4_verify_v3] -> [vj_verify_dense_v5_quant] -> dense   (wo_a -> quant -> wo_b)
//   head                           [vj_verify_dense_v5_quant] -> dense   (engram / raw FP32 inputs)
//   tail                           dense -> [vj_ds41_micro_rms]          (q_a/kv_a, CSA Q8 norms)
// Phases are separated by full in-dispatch barriers (vj_ds41_verify_phase.hpp), so the
// fused launch has exactly the dependency order of the barriered packet sequence it
// replaces. Each phase runs the unmodified body of the original kernel on virtual block
// coordinates; per-element arithmetic and reduction order are unchanged (bit-exact).
#include "vj_ds41_verify_sol_v2.hpp"
#include "vj_ds41_verify_gu_woa_v3.hpp"
#include "vj_ds41_verify_micro_batch.hpp"
#include "vj_ds41_verify_phase.hpp"

namespace vjfx {
inline constexpr const char* kObject = "vj_ds41_verify_dense_v5_fx.hsaco";
inline constexpr const char* dense[2][3] = {
    {"vj_verify_dense_v5_m4_w4a4_fx", "vj_verify_dense_v5_m4_q8_fx", "vj_verify_dense_v5_m4_w4a8_fx"},
    {"vj_verify_dense_v5_m6_w4a4_fx", "vj_verify_dense_v5_m6_q8_fx", "vj_verify_dense_v5_m6_w4a8_fx"}};
inline constexpr uint32_t kQuant = 1u, kWoA = 2u, kRms = 4u;
// 192-thread dense work-groups: six 32-lane quant blocks, three Wave64s.
inline constexpr uint32_t kQuantPerWg = vjsol::threads / vjsol::quant_threads;
inline constexpr uint32_t kWavesPerWg = vjsol::threads / 64u;
inline constexpr uint32_t kHalfWaves = vjsol::threads / 32u;
// The original WoA work-group is 256 threads = four independent Wave64 row owners.
inline constexpr uint32_t kWoAThreads = 256u, kWoAWaves = kWoAThreads / 64u;
static_assert(vjsol::threads % 64u == 0u && kQuantPerWg == 6u && kWavesPerWg == 3u && kHalfWaves == 6u);

struct Head {
    vjsol::Quant quant;            // the dense_v5_quant packet, verbatim
    vjverify::v3::WoAArgs woa;     // the vj_woa_w4_verify_v3 packet, verbatim (kWoA only)
    uint32_t woa_wgs, woa_groups;  // its grid: woa_wgs x woa_groups 256-thread work-groups
};
union Aux {
    Head head;            // kQuant [| kWoA]
    vjmicro::Args rms;    // kRms: the vj_ds41_micro_rms packet, verbatim (8 WGs per token)
};
struct alignas(16) Args {
    vjsol::DualArgs d;  // byte 0: same offsets as the plain dense packet (template patches)
    uint32_t flags, reserved;
    uint64_t sync;      // vjphase 16 B sync block (rank-local)
    uint64_t reserved2; // Aux is 16 B aligned (RmsQuantArgs)
    Aux aux;
};
static_assert(sizeof(vjsol::DualArgs) == 104 && offsetof(Args, d) == 0 && offsetof(Args, flags) == 104 &&
              offsetof(Args, sync) == 112 && offsetof(Args, aux) == 128 && sizeof(Head) == 104 &&
              sizeof(Aux) == 160 && sizeof(Args) == 288,
              "DS41 fused dense kernarg ABI (<= 288 B packet slot)");
inline constexpr uint32_t kKernargBytes = sizeof(Args);

#if defined(__HIPCC__)
#define VJFX_HD __host__ __device__ inline
#else
#define VJFX_HD inline
#endif
VJFX_HD uint32_t quant_blocks(const vjsol::Quant& q) { return q.cols / vjsol::quant_cols * q.M; }
VJFX_HD uint32_t quant_wgs(const vjsol::Quant& q) { return (quant_blocks(q) + kQuantPerWg - 1u) / kQuantPerWg; }
VJFX_HD uint32_t woa_waves(const Head& h) { return h.woa_wgs * h.woa_groups * kWoAWaves; }
VJFX_HD uint32_t woa_wgs(const Head& h) { return (woa_waves(h) + kWavesPerWg - 1u) / kWavesPerWg; }
VJFX_HD uint32_t rms_wgs(uint32_t M) { return vjmicro::kRmsWorkgroups * M; }

// Virtual block coordinates of each replayed phase (shared by the kernel and the CPU test).
// No runtime divide: the loops run at most woa_groups (3) / M (6) steps.
struct WoACoord { uint32_t bx, group, wave; };
VJFX_HD WoACoord woa_coord(const Head& h, uint32_t global_wave) {
    uint32_t vb = global_wave / kWoAWaves, group = 0u;
    while (vb >= h.woa_wgs) {
        vb -= h.woa_wgs;
        ++group;
    }
    return {vb, group, global_wave % kWoAWaves};
}
struct QuantCoord { uint32_t bx, token; };
VJFX_HD QuantCoord quant_coord(const vjsol::Quant& q, uint32_t block) {
    const uint32_t qgx = q.cols / vjsol::quant_cols;
    uint32_t token = 0u;
    while (block >= qgx) {
        block -= qgx;
        ++token;
    }
    return {block, token};
}
// The vj_ds41_micro_rms 8-WG-per-token map (gridDim.x == kRmsWorkgroups), block for block.
struct RmsCoord { uint32_t row, token, group, groups; };
VJFX_HD RmsCoord rms_coord(const vjmicro::Args& r, uint32_t wg) {
    const uint32_t token = wg / vjmicro::kRmsWorkgroups, bx = wg % vjmicro::kRmsWorkgroups;
    if (r.rows[1].base.cols != 0u) return {bx & 1u, token, bx >> 1, vjmicro::kRmsWorkgroups >> 1};
    return {0u, token, bx, vjmicro::kRmsWorkgroups};
}

// Work-groups per phase in execution order: [WoA | quant | dense | RMS]; 0 = phase absent.
struct Phases {
    uint32_t woa, quant, dense, rms;
    bool ok;
    VJFX_HD uint32_t total() const { return woa + quant + dense + rms; }
};
VJFX_HD Phases phases(const Args& f) {
    Phases p{0u, 0u, vjsol::grid(f.d), 0u, false};
    const uint32_t fl = f.flags;
    const bool q = (fl & kQuant) != 0u, w = (fl & kWoA) != 0u, r = (fl & kRms) != 0u;
    if (!fl || (fl & ~(kQuant | kWoA | kRms)) || !f.sync || (f.sync & 15u) || f.d.flags || !f.d.M || f.d.M > 6u ||
        (w && !q) || (r && (q || w)) || (r && f.d.format == vjdensev3::kW4A4))
        return p;
    if (q) {
        const auto& a = f.aux.head.quant;
        if (!a.cols || a.cols % vjsol::quant_cols || a.M != f.d.M || a.format != f.d.format) return p;
        p.quant = quant_wgs(a);
    }
    if (w) {
        const auto& h = f.aux.head;
        if (!h.woa_wgs || !h.woa_groups || h.woa.base.m != f.d.M) return p;
        p.woa = woa_wgs(h);
    }
    if (r) p.rms = rms_wgs(f.d.M);
    p.ok = p.dense != 0u && uint64_t(p.woa) + p.quant + p.dense + p.rms < (1ull << 24);
    return p;
}
#undef VJFX_HD
} // namespace vjfx
