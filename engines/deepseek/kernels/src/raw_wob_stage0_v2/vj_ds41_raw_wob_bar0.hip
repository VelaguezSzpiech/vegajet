// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_ds41_raw_wob_pair.hiph"
#include "vj_ds41_raw_wob_ar_overlap.hpp"
#include "vj_bar0_direct_push.hiph"

namespace vjwob {
using namespace vegajet;
template<class T> using Global = T __attribute__((address_space(1)))*;
using Vec = uint32_t __attribute__((ext_vector_type(4)));

template<unsigned Threads>
__device__ __forceinline__ void project(const Push& a, unsigned epoch_value = 0) {
    using namespace vjraw;
    __shared__ uint4 q[128];
    __shared__ float scale[128];
    __shared__ __attribute__((aligned(16))) unsigned wire[rows / 2];
    const unsigned tid = threadIdx.x, tile = blockIdx.x;
    if (!a.status || tile >= tiles) return;
    const auto status = reinterpret_cast<Global<unsigned>>(a.status);
    __shared__ unsigned current;
    if (gridDim.x != grid + VJ_EXTRA_WG || blockDim.x != Threads || a.me >= 3 || a.cols < 2048 ||
        a.cols > 4096 || (a.cols & 31) || !a.x || !a.w || !a.ws || !a.rx[0] || !a.rx[1] || !a.rx[2] ||
        ((a.rx[0] | a.rx[1] | a.rx[2] | a.x) & 15) || !a.flag[0] || !a.flag[1] || !a.flag[2]) {
        if (!tid) atomicOr(status, 1u);
        return;
    }
    // One barrier for the status verdict and the quantized input; both x loads overlap it.
    const unsigned lane = tid & 31, nb = a.cols / 32;
    const auto w = tb_make_srd(a.w), s = tb_make_srd(a.ws), xs = tb_make_srd(a.x);
    static_assert(Threads == 512);
    const uint4 x0 = tb_ld128_cached(xs, tid * 16), x1 = tb_ld128_cached(xs, min(tid + 512, nb * 8 - 1) * 16);
    if (!tid) {
        current = epoch_value;
        if (!current) atomicOr(status, 1u);
        if (__builtin_nontemporal_load(status) & 3u) current = 0;
    }
    const auto stage = [&](unsigned j, uint4 raw) {
        const float4 v = __builtin_bit_cast(float4, raw);
        float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        m = fmaxf(m, tb_swz32<0x101F>(m));
        m = fmaxf(m, tb_swz32<0x081F>(m));
        m = fmaxf(m, tb_swz32<0x041F>(m));
        const float inv = m > 0.f ? 7.f / m : 0.f;
        if (j < nb * 8) {
            reinterpret_cast<uint16_t*>(q)[j] = pack4(v.x, v.y, v.z, v.w, inv);
            if (!(j & 7)) scale[j >> 3] = m * (1.f / 7.f);
        }
    };
    stage(tid, x0);
    stage(tid + 512, x1);
    __syncthreads();
    const unsigned epoch = current;
    if (!epoch) return;
    VJ_STAMP(1);
    #pragma nounroll
    for (unsigned pass = 0; pass < rows * 16 / Threads; ++pass) {
        const unsigned row = pair_row(tile, tid / 32, pass, Threads);
        float lo, hi;
        tile_lane_pair(w, s, row, lane, q, scale, nb, lo, hi);
        lo = tb_half_sum(lo);
        hi = tb_half_sum(hi);
        if (!lane) wire[(row % rows)/2] = unsigned(vmar::ar_f32_to_f16(lo)) |
                                         (unsigned(vmar::ar_f32_to_f16(hi)) << 16);
    }
    __syncthreads();
    VJ_STAMP(2);
    if (tid < rows / 8) {
        const Vec v = reinterpret_cast<const Vec*>(wire)[tid];
        const unsigned slot = vector_slot(epoch, a.me, tile, tid);
        #pragma unroll
        for (unsigned peer = 0; peer < 3; ++peer)
            __builtin_nontemporal_store(v, reinterpret_cast<Global<Vec>>(a.rx[peer]) + slot);
    }
    bar0::drain_own_stores();
    __syncthreads();
    if (!tid) {
        __shared__ vmar::ArTileDesc d;
        d.n = 3;
        d.me = a.me;
        d.epoch = epoch;
        #pragma unroll
        for (unsigned peer = 0; peer < 3; ++peer) d.peer_flag[peer] = a.flag[peer];
        bar0::leader_publish(d, tile);
    }
    VJ_STAMP(3);
}
} // namespace vjwob

#ifndef VJ_WOB_MEGA_FUSED
extern "C" __global__ __launch_bounds__(512, 6) void vj_ds41_raw_wob_bar0(vjwob::Push a) {
    vjwob::project<512>(a);
    vegajet::bar0::drain_own_stores();
}
// Loopback control only, never bound by the engine.
extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_raw_wob_bar0_w4(vjwob::Push a) {
    vjwob::project<256>(a);
    vegajet::bar0::drain_own_stores();
}
#endif
