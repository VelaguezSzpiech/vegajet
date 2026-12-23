// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DENSE_V5_BODY_ONLY
#include "vj_ds41_verify_dense_v5.hip"
#define VJ_DS41_MICRO_ROWS_ONLY
#define VJ_DS41_RMS_QUANT_ROW_ONLY
#include "vj_ds41_rms_quant.hip"
#include "vj_ds41_verify_short.hpp"
#if !VJ_TB_CPU
namespace vjshort {
template<unsigned M> __device__ __forceinline__ void run(const Args& a) {
    constexpr unsigned F = vjdensev3::kW4A8;
    if (a.dense.M != M || gridDim.x != vjsol::grid_wgs<M,F>(a.dense)) return;
    vjsol::run<M,F>(a.dense);
    // Every wave releases its stores before the leader votes. No resident WG
    // waits for a queued WG. The last voter wraps the counter for the next
    // barriered packet and acquires the complete projection on all waves.
    __shared__ unsigned last;
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) {
        auto p = reinterpret_cast<unsigned __attribute__((address_space(1)))*>(a.counter);
        last = atomicInc(p, gridDim.x - 1) == gridDim.x - 1;
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    asm volatile("buffer_wbinvl1_vol" ::: "memory");
    #pragma nounroll
    for (unsigned i = 0; i < (a.rms.rows[1].base.cols ? 2u : 1u); ++i) {
        #pragma nounroll
        for (unsigned m = 0; m < M; ++m)
            vjrmsq::rms_quant_row<true,6>(vjmicro::at(a.rms.rows[i], m));
    }
}
#define SHORT_ENTRY(M) extern "C" __global__ __launch_bounds__(192, 6) __attribute__((amdgpu_num_vgpr(40))) \
void vj_verify_short_rms##M(Args a) { run<M>(a); __builtin_amdgcn_s_waitcnt(0); }
SHORT_ENTRY(1)
SHORT_ENTRY(2)
#undef SHORT_ENTRY
} // namespace vjshort
#endif
