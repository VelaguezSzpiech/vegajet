// SPDX-License-Identifier: AGPL-3.0-only
// Non-spinning dual GEMV -> independent last-arrival Q and KV RMS epilogues.
#define VJ_DS41_DUAL_QKV_RMS_ONLY
#define VJ_DS41_RMS_QUANT_ROW_ONLY
#include "vj_ds41_trunk_gemv_b.hip"
#include "vj_ds41_rms_quant.hip"
#ifdef VJ_DS41_DUAL_RMS_FAST
#define VJ_DS41_RMS_QUANT_FAST_ROW_ONLY
#include "vj_ds41_rms_quant_fast.hip"
#endif

namespace vjds41trunk_b {
VJ_TB_DEV vjds41spec::RmsQuantArgs dual_rms_row(const DualQkvRmsArgs& a, bool kv) {
    vjds41spec::RmsQuantArgs row{};
    row.x = kv ? a.gemv.y_b : a.gemv.y_a;
    row.w = kv ? a.kv_gamma : a.q_gamma;
    row.out = kv ? a.kvn : a.qn;
    row.q = kv ? 0u : a.qq;
    row.sc = kv ? 0u : a.qs;
    row.cols = kv ? a.gemv.rows_b : a.gemv.rows_a;
    row.mode = kv ? 2u : a.q_mode;
    row.eps = a.eps;
    return row;
}

#if !VJ_TB_CPU
template <uint32_t Threads>
VJ_TB_DEV void dual_qkv_rms(const DualQkvRmsArgs& a) {
    if (gridDim.x != a.gemv.grid_a + a.gemv.grid_b || !tb_dual<Threads>(a.gemv)) return;

    __shared__ uint32_t last;
    // Every writing wave must drain its own global stores, not just wave 0.
    __threadfence();
    __syncthreads();
    const bool kv = dual_rms_side(a.gemv, blockIdx.x) != 0u;
    using Counter = uint32_t __attribute__((address_space(1)))*;
    Counter counter = reinterpret_cast<Counter>(a.counters + kv * kDualRmsCounterStride);
    if (threadIdx.x == 0u) {
        // Device-scope atomic add with acquire+release, so the last leader
        // acquires the release sequence of *all* arrivals on this side.
        const uint32_t prev = __atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL);
        last = dual_rms_last(prev, kv ? a.gemv.grid_b : a.gemv.grid_a);
    }
    __syncthreads();
    if (!last) return;
    // Invalidate stale L1 lines on every receiving wave before loading qr/kv.
    __threadfence();
#ifdef VJ_DS41_DUAL_RMS_FAST
    vjrmqfast::rms_quant_row_fast<Threads>(dual_rms_row(a, kv));
#else
    vjrmsq::rms_quant_row<true>(dual_rms_row(a, kv));
#endif
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        atomicExch(counter, 0u);
        __threadfence();
    }
}
#ifdef VJ_DS41_DUAL_RMS_FAST
extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_dual_qkv_rms_v2(const DualQkvRmsArgs a) { dual_qkv_rms<128>(a); }
#else
extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_dual_qkv_rms(const DualQkvRmsArgs a) { dual_qkv_rms<kThreads>(a); }
#endif
#endif
}  // namespace vjds41trunk_b
