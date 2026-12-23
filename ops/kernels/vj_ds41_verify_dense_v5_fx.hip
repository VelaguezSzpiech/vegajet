// SPDX-License-Identifier: AGPL-3.0-only
// DS41 batched-verify launch collapse: v5 dense GEMV with an in-dispatch head
// ([WoA ->] quant) or tail (micro RMS) phase. ABI and phase geometry: vj_ds41_verify_dense_fx.hpp,
// phase protocol: vj_ds41_verify_phase.hpp. Every phase calls the unmodified body of the
// kernel it replaces, on virtual block coordinates:
//   WoA   vjverify::v3::compute_woa_at   (vj_woa_w4_verify_v3, one Wave64 per row pair)
//   quant vjsol::quant_block             (vj_verify_dense_v5_quant, one half-wave per block)
//   dense vjsol::run_at                  (vj_verify_dense_v5_m{4,6}_*)
//   RMS   vjrmsq::rms_quant_row<.., 6>   (vj_ds41_micro_rms, MICRO_ROWS_ONLY eight-load chain)
// The standalone objects are untouched; this object only adds the *_fx entry points.
#define VJ_VERIFY_HELPERS_ONLY
#define VJ_WOA_V3_BODY_ONLY
#include "vj_ds41_verify_woa_v3.hip"
#undef VJ_WOA_V3_BODY_ONLY
#define VJ_DENSE_V5_BODY_ONLY
#include "vj_ds41_verify_dense_v5.hip"
#undef VJ_DENSE_V5_BODY_ONLY
#define VJ_DS41_MICRO_ROWS_ONLY
#define VJ_DS41_RMS_QUANT_ROW_ONLY
#include "vj_ds41_rms_quant.hip"
#undef VJ_DS41_RMS_QUANT_ROW_ONLY
#undef VJ_DS41_MICRO_ROWS_ONLY
#include "vj_ds41_verify_dense_fx.hpp"

#if !VJ_TB_CPU
namespace vjfx {
// The role bodies re-read their arguments through an opaque kernarg pointer, so values
// loaded by the launch-shape check are not kept live (in SGPRs) across a phase body.
__device__ __forceinline__ const Args& role_args() {
    using CP = const Args __attribute__((address_space(4)))*;
    uint64_t v = (uint64_t)__builtin_amdgcn_kernarg_segment_ptr();
    asm volatile("" : "+s"(v));
    return *(const Args*)(CP)v;
}
template <unsigned M, unsigned F> __device__ __forceinline__ void run_fx(const Args& f) {
    // WoA (wo_a) only ever feeds the W4A4 wo_b GEMV; the RMS tail never follows W4A4.
    constexpr bool kWoAPhase = F == vjdensev3::kW4A4, kRmsPhase = F != vjdensev3::kW4A4;
    const Phases ph = phases(f);
    // Uniform launch-shape check before any counter is touched: a rejected launch is a no-op.
    if (!ph.ok || gridDim.x != ph.total() || gridDim.y != 1u || f.d.format != F || (!kWoAPhase && ph.woa) ||
        (!kRmsPhase && ph.rms))
        return;
    __shared__ uint32_t slot;
    const uint64_t sync = f.sync;
    const uint32_t total = ph.total(), tid = threadIdx.x;
    uint32_t t = vjphase::ticket(sync, &slot);
    // Boundary counters in execution order; `done` counts the boundaries already crossed.
    uint32_t done = 0u, prev = 0u;
    if (kWoAPhase && ph.woa) {
        if (t < ph.woa) {
            const auto& h = role_args().aux.head;
            const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6u);
            const uint32_t gw = t * kWavesPerWg + wave;
            if (gw < woa_waves(h)) {
                const WoACoord c = woa_coord(h, gw);
                vjverify::v3::compute_woa_at(h.woa, c.bx, c.group, h.woa_groups, c.wave);
            }
            vjphase::arrive(sync, vjphase::kArrive0);
            vjphase::leave(sync, total);
            return;
        }
        t -= ph.woa;
        prev = ph.woa;
        ++done;
    }
    if (ph.quant) {
        if (t < ph.quant) {
            if (done) vjphase::wait(sync, vjphase::kArrive0, prev);
            const auto& q = role_args().aux.head.quant;
            const uint32_t qb = t * kQuantPerWg + (tid >> 5u);
            if (qb < quant_blocks(q)) {
                const QuantCoord c = quant_coord(q, qb);
                if (q.format == vjdensev3::kW4A4)
                    vjsol::quant_block<true>(q, c.bx, c.token, tid & 31u);
                else
                    vjsol::quant_block<false>(q, c.bx, c.token, tid & 31u);
            }
            vjphase::arrive(sync, done ? vjphase::kArrive1 : vjphase::kArrive0);
            vjphase::leave(sync, total);
            return;
        }
        t -= ph.quant;
        prev = ph.quant;
        ++done;
    }
    if (t < ph.dense) {
        if (done) vjphase::wait(sync, done == 2u ? vjphase::kArrive1 : vjphase::kArrive0, prev);
        vjsol::run_at<M, F>(role_args().d, t, ph.dense);
        if (kRmsPhase && ph.rms) vjphase::arrive(sync, vjphase::kArrive0);
        vjphase::leave(sync, total);
        return;
    }
    if constexpr (!kRmsPhase) return;  // unreachable: t < total and no RMS phase
    t -= ph.dense;
    // RMS tail (ph.rms > 0 here): the vj_ds41_micro_rms 8-WG-per-token map, block-for-block.
    vjphase::wait(sync, vjphase::kArrive0, ph.dense);
    {
        const vjmicro::Args& r = role_args().aux.rms;
        const RmsCoord c = rms_coord(r, t);
        vjrmsq::rms_quant_row<false, kHalfWaves>(vjmicro::at(r.rows[c.row], c.token), c.group, c.groups);
    }
    vjphase::leave(sync, total);
}
} // namespace vjfx

#define FX_ENTRY(M, NAME, F)                                                                                           \
    extern "C" __global__ __launch_bounds__(vjsol::threads, 6)                                                         \
        __attribute__((amdgpu_num_vgpr(40))) void vj_verify_dense_v5_m##M##_##NAME##_fx(vjfx::Args f) {                \
        vjfx::run_fx<M, vjdensev3::F>(f);                                                                              \
        __builtin_amdgcn_s_waitcnt(0);                                                                                 \
    }
FX_ENTRY(4, w4a4, kW4A4)
FX_ENTRY(4, q8, kQ8)
FX_ENTRY(4, w4a8, kW4A8)
FX_ENTRY(6, w4a4, kW4A4)
FX_ENTRY(6, q8, kQ8)
FX_ENTRY(6, w4a8, kW4A8)
#undef FX_ENTRY
#endif
