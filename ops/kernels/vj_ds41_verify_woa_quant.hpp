// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ_DS41_VERIFY_MEGA_FUSE=1 (opt-in, default OFF): verify wo_a + wo_b activation quant in ONE dispatch.
//
// Replaces the adjacent barriered pair (M = 2..6)
//     vj_woa_w4_verify_v3       (256 thr, 8 rows / WG = 4 Wave64 x 2 rows, writes FP32 o_a [M][groups*rows])
//     vj_verify_dense_v5_quant  (32 thr, one Y WG per token, 8 x 32-column blocks per WG)
// by vj_woa_w4_verify_v3_q: 512 threads, 32 rows / WG (one whole 32-column quant block per token).
//
//   * WoA phase: each of the 8 Wave64s runs the standalone LDS-staged v3 body (compute_woa_lds, copied
//     expression for expression as vjmega::woa_lds_slot) on two virtual (bx, wave) slots; all 8 waves share
//     each 2-token x 64-block LDS tile. Every output row keeps the v3 lane->K mapping, fmaf order and
//     xor reduction and is stored to the same FP32 address (CPU replay vs the plain v3 row body: exact).
//   * Lane zero also stages each FP32 output in a separate 6 x 32 LDS tile before the WG barrier.
//   * Quant phase: Wave 0 reads the WG's own 32 FP32 columns x M tokens from LDS and runs the
//     dense_v5_quant per-block math expression for expression (max_abs4, swizzle-max 0x101F/0x081F/0x041F,
//     pack_codes, 0x041F nibble pairing, mx/7 or mx/127 scale), one 8-lane octet per (token, block).
//   No cross-WG dependency, no atomics, no spin: a quant block's 32 inputs are owned by exactly one WG.
//
// The live wo_a Q8 scratch and the standalone quant's output share ds41_verify_v3_scratch (barrier-ordered
// in the two-kernel sequence). In one dispatch a fast WG's quant stores would clobber a slow WG's wo_a
// input, so the host pass relocates q/scale past the wo_a region and re-points the consumer's x/xs.
#include "vj_ds41_verify_gu_woa_v3.hpp"
#include "vj_ds41_verify_sol_v2.hpp"
#include <cstddef>
#include <stdint.h>

namespace vjmega {
inline constexpr const char* kObject = "vj_ds41_verify_woa_quant.hsaco";
inline constexpr const char* kSymbol = "vj_woa_w4_verify_v3_q";
inline constexpr const char* kM1Object = "vj_ds41_verify_woa_quant_m1.hsaco";
inline constexpr const char* kM1Symbol = "vj_woa_w4_verify_v3_q_m1";
inline constexpr uint32_t kThreads = 512u, kWaves = kThreads / 64u, kRows = 32u;
// Each Wave64 runs kSlots v3 virtual (bx, wave) slots; one v3 slot = rows {vbx*8 + vw, vbx*8 + vw + 4}.
inline constexpr uint32_t kV3Rows = vjverify::v3::kWoARowsPerWG, kV3Waves = 4u;
inline constexpr uint32_t kV3PerWg = kRows / kV3Rows, kSlots = kV3PerWg * kV3Waves / kWaves;
static_assert(kRows == 32u && kV3PerWg == 4u && kSlots == 2u && kWaves == 8u);

struct Args {
    vjverify::v3::WoAArgs woa;  // the vj_woa_w4_verify_v3 packet, verbatim (56 B)
    vjsol::Quant q;             // the vj_verify_dense_v5_quant packet with relocated q / scale (40 B)
};
inline constexpr uint32_t kKernargBytes = 96;
static_assert(offsetof(Args, woa) == 0 && offsetof(Args, q) == 56 && sizeof(Args) == kKernargBytes &&
                  sizeof(Args) <= 288,
              "DS41 woa+quant kernarg ABI");

#if defined(__HIPCC__)
#define VJMEGA_HD __host__ __device__ inline
#else
#define VJMEGA_HD inline
#endif

struct Slot { uint32_t vbx, vwave; };
// Wave w of WG bx, slot j -> v3 virtual block / wave. The 16 (vbx, vwave) pairs of a WG are exactly
// v3 blocks bx*4 .. bx*4+3 x waves 0..3, i.e. rows bx*32 .. bx*32+31 (each once).
VJMEGA_HD Slot slot(uint32_t bx, uint32_t wave, uint32_t j) {
    return {bx * kV3PerWg + (wave >> 2u) + 2u * j, wave & 3u};
}
VJMEGA_HD bool four(const vjsol::Quant& q) { return q.format == 0u; /* vjdensev3::kW4A4 */ }
VJMEGA_HD uint64_t q_bytes(const vjsol::Quant& q) { return uint64_t(q.M) * (four(q) ? q.cols / 2u : q.cols); }
VJMEGA_HD uint64_t scale_bytes(const vjsol::Quant& q) { return uint64_t(q.M) * (q.cols / (four(q) ? 4u : 8u)); }
VJMEGA_HD uint64_t woa_x_bytes(const vjverify::v3::WoAArgs& a, uint32_t groups) {
    return uint64_t(groups) * a.base.m * (a.base.dg / 32u) * sizeof(vjverify::v3::Q8Block);
}

// Uniform (kernarg + grid) predicate shared by the host pass and the device entry. `groups` = gridDim.y.
VJMEGA_HD bool supported(const Args& a, uint32_t groups) {
    const auto& g = a.woa.base;
    const auto& q = a.q;
    return a.woa.scratch && g.o && g.weights && g.out && g.m >= 1u && g.m <= 6u && g.rows && !(g.rows % kRows) &&
           g.dg && !(g.dg & 31u) && (g.flags & 2u) && groups >= 1u && q.M == g.m && q.src == g.out &&
           q.stride == g.out_stride * 4u && q.cols == groups * g.rows && q.cols && !(q.cols % vjsol::quant_cols) &&
           q.format <= 2u && q.q && q.scale && !(q.q & 15u) && !(q.scale & 3u) &&
           uint64_t(groups) * g.rows <= g.out_stride;
}
VJMEGA_HD uint32_t grid_x(const Args& a) { return a.woa.base.rows / kRows; }
#undef VJMEGA_HD
} // namespace vjmega
