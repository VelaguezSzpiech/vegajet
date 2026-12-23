// SPDX-License-Identifier: AGPL-3.0-only
// One 49-WG dispatch. 40 WGs each own a 128-row W4A4 projection and its
// wire tile. After the H release, 48 mix workers race independently with
// collapse WG 48. WGs 0..33 also process four router rows apiece.
#define VJ_RAW_MEGA
#define VJ_HC_BOUNDARY_MEGA
#define VJ_HC_BOUNDARY_V3
#include "vj_ds41_raw_wob.hiph"

namespace vjraw {
__device__ __forceinline__ void project_tile(const TrunkGemvBArgs& a, unsigned base, float* sm) {
    auto q = reinterpret_cast<uint4*>(sm);
    float* scale = sm + 1024;
    stage4(a.x, a.cols / 32, q, scale);
    const auto w = tb_make_srd(a.w), s = tb_make_srd(a.ws);
    const unsigned lane = threadIdx.x & 31;
    #pragma nounroll
    for (unsigned j = threadIdx.x >> 5; j < 128; j += 8) {
        const unsigned off = (base + j) * (a.cols >> 1);
        const float y = tb_half_sum(tb_row_lane<kW4A4>(w, s, q, nullptr, scale, nullptr,
                                                        off, off >> 3, lane, a.cols >> 5));
        if (!lane) sm[1280 + j] = y;
    }
    __syncthreads();
}
}
#include "vj_ds41_hc_boundary_fused.hip"
#include "vj_ds41_router_super.hip"

struct alignas(16) RawMegaArgs {
    vjds41spec::HcBoundaryArgs hc;
    uint64_t projections, reserved;
};
static_assert(sizeof(RawMegaArgs) == 272 && sizeof(vjds41trunk_b::TrunkGemvBArgs) == 64);

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(40))) void vj_ds41_raw_mega(RawMegaArgs args) {
    const DrainOnExit drain;
    const auto& a = args.hc;
    const unsigned wg = blockIdx.x, tid = threadIdx.x;
    const auto proj = *vjgc<vjds41trunk_b::TrunkGemvBArgs>(args.projections);
    raw_boundary(proj, a);
    if (wg != 48 && wg >= 34) return;
    // Word 48 is in the gap between the mix arrival (32) and dots (64).
    // The rank-local release is separate from the peer-visible wire epoch.
    auto ready = vjg<unsigned>(a.scratch) + 48;
    if (wg == 48) {
        vegajet::bar0::drain_own_stores();
        __syncthreads();
        if (!tid && !(vjf::ld_u32<true>(vjgc<unsigned>(a.status)) & 3u))
            __hip_atomic_store(ready, a.epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }
    __shared__ unsigned ok;
    if (!tid) {
        const auto start = vegajet::vmar::ar_clock();
        while (__hip_atomic_load(ready, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != a.epoch) {
            if (vegajet::vmar::ar_clock() - start >= vegajet::bar0::kTimeoutTicks ||
                (vjf::ld_u32<true>(vjgc<unsigned>(a.status)) & 3u)) {
                atomicOr(vjg<unsigned>(a.status), kStatusTimeout);
                break;
            }
            __builtin_amdgcn_s_sleep(1);
        }
        ok = !(vjf::ld_u32<true>(vjgc<unsigned>(a.status)) & 3u);
    }
    __syncthreads();
    if (ok) {
        const auto router = *vjgc<vjds41super::Args>(args.projections + 64);
        raw_route(router);
    }
}
