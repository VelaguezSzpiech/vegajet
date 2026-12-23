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
    if (!a.status) return;
    const auto status = reinterpret_cast<Global<unsigned>>(a.status);
    __shared__ unsigned current;
    if (!tid) {
#ifdef VJ_WOB_MEGA_FUSED
        current = epoch_value;
#else
        current = a.epoch_va ? __builtin_nontemporal_load(reinterpret_cast<Global<const unsigned>>(a.epoch_va)) : 0;
#endif
        if (!current) atomicOr(status, 1u);
        if (__builtin_nontemporal_load(status) & 3u) current = 0;
    }
    __syncthreads();
    const unsigned epoch = current;
    if (!epoch) return;
    if (gridDim.x != tiles || blockDim.x != Threads || a.me >= 3 || a.cols < 2048 ||
        a.cols > 4096 || (a.cols & 31) || !a.x || !a.w || !a.ws || !a.rx[0] || !a.rx[1] || !a.rx[2] ||
        ((a.rx[0] | a.rx[1] | a.rx[2] | a.x) & 15) || !a.flag[0] || !a.flag[1] || !a.flag[2]) {
        if (!tid) atomicOr(status, 1u);
        return;
    }
    stage4<false, Threads>(a.x, a.cols / 32, q, scale);
    const auto w = tb_make_srd(a.w), s = tb_make_srd(a.ws);
    const unsigned lane = tid & 31, nb = a.cols / 32;
#if defined(VJ_WOB_T59)
    // Sixteen half-waves cover 88 individual rows in 5 or 6 passes.
    #pragma nounroll
    for (unsigned j = tid / 32; j < rows; j += Threads / 32) {
        const unsigned r = tile * rows + j;
        float y = 0.f;
        if (r < dim) y = tb_half_sum(tile_lane(w, s, r, lane, q, scale, nb));
        if (!lane) reinterpret_cast<uint16_t*>(wire)[j] = vmar::ar_f32_to_f16(y);
    }
#elif defined(VJ_WOB_T64)
    // 80 rows/tile = 40 row pairs over 16 warps (warps 0..7 own a third pair).
    #pragma nounroll
    for (unsigned pair = tid / 32; pair < rows / 2; pair += Threads / 32) {
        const unsigned row = tile * rows + pair * 2;
        // Keep only one row's scales live at a time. This is the same
        // sequence of 32-block stripes as wob_pair, including partial K.
        #pragma nounroll
        for (unsigned r = row; r < row + 2; ++r) {
            const float y = tb_half_sum(tile_lane(w, s, r, lane, q, scale, nb));
            if (!lane) reinterpret_cast<uint16_t*>(wire)[r % rows] = vmar::ar_f32_to_f16(y);
        }
    }
#else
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
#endif
    __syncthreads();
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
