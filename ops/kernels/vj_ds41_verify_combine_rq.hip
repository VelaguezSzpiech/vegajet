// SPDX-License-Identifier: AGPL-3.0-only
#include <hip/hip_runtime.h>
#include "vj_ds41_verify_combine_rq.hpp"
#define VJ_AR_V5_BODY_ONLY
#include "vj_ds41_verify_ar_post_v5.hip"
#define VJ_HC_SOL_BODY_ONLY
#define VJ_HC_PRE_STREAM
#include "vj_ds41_verify_hc_collapse_v2.hip"

namespace {
// No grid spin. Every writer releases its own stores, then the leader elects
// the last WG. All waves of the winner invalidate before reading peer data.
__device__ __forceinline__ bool elect(VJG<unsigned> counter, unsigned count) {
    __shared__ unsigned last;
    __threadfence();
    __syncthreads();
    if (!threadIdx.x) last = atomicInc(counter, count - 1) == count - 1;
    __syncthreads();
    const bool won = last;
    __syncthreads();
    if (won) __threadfence();
    return won;
}

__device__ __forceinline__ float tree(F4 a) {
    float x = (a[0] + a[1]) + (a[2] + a[3]);
    x += xor32<16>(x); x += xor32<8>(x); x += xor32<4>(x); x += xor32<2>(x); x += xor32<1>(x);
    return x;
}

__device__ __forceinline__ void tail(const sp::CombinedArgs& pre, unsigned stripe) {
    const auto& a = pre.hc;
    const unsigned tid = threadIdx.x;
    auto counters = vjg<unsigned>(pre.arrivals + vjrq::counter_offset);
    if (!elect(counters + stripe, vjrq::tiles_per)) return;
    auto tmp = vjg<sp::Scratch>(a.scratch);
    __shared__ float red[8], iv;
    // Each stripe contains precisely one half-wave of the original 256-lane
    // dot product. Reassign the eight half-waves to eight different rows.
    unsigned mask = 0;
    #pragma nounroll
    for (unsigned t = 0; t < a.M; ++t) {
        unsigned m = (t + stripe) % a.M;
        auto h = vjgc<float>(a.hc) + m * H;
        auto part = &tmp->raw[m][0];
        #pragma nounroll
        for (unsigned r = tid / 32; r < 24; r += 8) {
            F4 d{}, q{};
            #pragma nounroll
            for (unsigned i = stripe * 128 + (tid % 32) * 4; i < H; i += 1024) {
                F4 x = load4(h + i), w = load4(vjgc<float>(a.hc_fn) + r * H + i);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    d[j] = fmaf(x[j], w[j], d[j]);
                    q[j] = fmaf(x[j], x[j], q[j]);
                }
            }
            float dot = tree(d), x2 = tree(q);
            if (!(tid % 32)) part[8 * r + stripe] = dot;
            if (!tid && !r) part[8 * 24 + stripe] = x2;
        }
        if (elect(counters + 8 + m, 8)) mask |= 1u << m;
    }
    #pragma nounroll
    while (mask) {
        unsigned m = __builtin_ctz(mask);
        mask &= mask - 1;
        auto h = vjgc<float>(a.hc) + m * H;
        auto part = &tmp->raw[m][0];
        if (tid < 25) {
            auto p = part + 8 * tid;
            float v = mg::ordered8(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7]);
            if (tid == 24) tmp->row[m].x2 = v;
            else tmp->row[m].dot[tid] = v;
        }
        __threadfence();
        __syncthreads();
        if (tid < 32) sinkhorn(a, &tmp->row[m], m, tid);
        F4 p = load4(vjgc<float>(a.pre_in) + 4 * m), q{};
        auto raw = reinterpret_cast<VJG<F4>>(part);
        #pragma nounroll
        for (unsigned i = tid * 4; i < D; i += 1024) {
            F4 z = collapse4(p, h + i);
            raw[i / 4] = z;
            #pragma unroll
            for (int j = 0; j < 4; ++j) q[j] = fmaf(z[j], z[j], q[j]);
        }
        float square = reduce(q, red, tid);
        if (!tid) iv = 1.f / sqrtf(square / D + a.norm_eps);
        __syncthreads();
        auto out = a;
        out.y = out.ybf16 = out.yq1 = 0; // Q8-only attention pre
        #pragma nounroll
        for (unsigned i = tid * 4; i < D; i += 1024) emit4(out, m, i, raw[i / 4], iv);
    }
}
}
extern "C" __global__ __launch_bounds__(256, 6) __attribute__((amdgpu_num_vgpr(40)))
#ifdef VJ_VERIFY_SHORT_RQ
void vj_ds41_verify_short_rq(vjrq::Args args) {
    if (args.ar.write_out && args.ar.M >= 1 && args.ar.M <= 2 && gridDim.x == 40) {
#else
void vj_ds41_verify_combine_rq(vjrq::Args args) {
    if (args.ar.write_out && args.ar.M >= 2 && args.ar.M <= 6 && gridDim.x == 40) {
#endif
        ar_post_t<true, true, true>(args.ar);
        // Even a sticky abort must retire all counters. The failed batch is discarded.
        tail(args.pre, blockIdx.x % 8);
    }
    __builtin_amdgcn_s_waitcnt(0);
}
