// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_WAR6_BODY_ONLY
#include "vj_ds41_verify_wob_ar_v6.hip"
#include "vj_ds41_verify_wob_moe.hpp"
#define VJ_HC_HELPERS_ONLY
#define VJ_HC_COMBINED
#include "vj_ds41_verify_hc_split_m.hip"

#if defined(__HIP_DEVICE_COMPILE__)
namespace vjwmo {
namespace bar = vegajet::bar0;
namespace ar = vegajet::vmar;
using F4 = float __attribute__((ext_vector_type(4)));
constexpr unsigned D = vjds41batch::kDim;
#define WM_DEV __device__ __forceinline__
// One writer per slot. The 40 producer WGs fit one per CU on an unpartitioned
// MI50. Like BAR0 itself, fail sticky rather than assume scheduler progress.
WM_DEV void publish(const Args& a, unsigned slot, unsigned tid) {
    __threadfence();
    __syncthreads();
    if (!tid) bar::store_nt4(a.sync + 4 * slot, a.ar.epoch);
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
}
WM_DEV bool await(const Args& a, unsigned start, unsigned count, unsigned tid) {
    __shared__ unsigned pass;
    if (tid < 64) {
        const uint64_t t0 = ar::ar_clock();
        bool ok = false;
        for (unsigned spin = 0;; ++spin) {
            // Fixed, zero-initialized rank-local slots; no producer can lap a consumer.
            const unsigned v = tid < count ? bar::load_poll_word<true>(a.sync + 4 * (start + tid)) : 0;
            const bool missing = tid < count && (!v || !bar::epoch_reached(v, a.ar.epoch));
            if (!__ballot(missing)) { ok = true; break; }
            if ((spin & 63) == 63 && __ballot(ar::ar_clock() - t0 >= bar::kTimeoutTicks ||
                                              bar::load_poll_word<true>(a.ar.status))) break;
            ar::ar_pause();
        }
        if (!tid) {
            if (!ok) v5_abort(a.ar.status);
            pass = ok && !bar::load_poll_word<true>(a.ar.status);
        }
    }
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    __threadfence();
    return pass;
}
// Four independent reference 256-thread trees per WG, one per output row.
WM_DEV float tree(F4 v, float* red, unsigned t) {
    return reduce(v, red, t);
}
template<unsigned T> WM_DEV void project(const Args& a, unsigned tile, unsigned tid) {
    const unsigned g = tid / 256, t = tid % 256, r = (tile % 6) * 4 + g;
    const unsigned m = tile / 6 * T;
    const auto h = vjgc<float>(a.ar.hc) + m * H + t * 4;
    const auto w = vjgc<float>(a.fn) + r * H + t * 4;
    F4 dot[T]{}, sq[T]{};
#pragma nounroll
    for (unsigned i = 0; i < H; i += 1024) {
        F4 wt = load4(w + i);
#pragma unroll
        for (unsigned k = 0; k < T; ++k) {
            F4 x = load4(h + i + (m+k < a.ar.M ? k*H : 0));
#pragma unroll
            for (unsigned j = 0; j < 4; ++j) {
                dot[k][j] = fmaf(x[j], wt[j], dot[k][j]);
                sq[k][j] = fmaf(x[j], x[j], sq[k][j]);
            }
        }
    }
    __shared__ float red[4][T][2][8];
    auto rows = vjg<sp::RowScratch>(a.ar.scratch + offsetof(sp::Scratch, row));
#pragma unroll
    for (unsigned k = 0; k < T; ++k) {
        float d = tree(dot[k], red[g][k][0], t);
        float s = tree(sq[k], red[g][k][1], t);
        if (!t && m+k < a.ar.M) {
            rows[m+k].dot[r] = d;
            if (!r) rows[m+k].x2 = s;
        }
    }
}
WM_DEV void collapse(const Args& a, unsigned m0, unsigned tid) {
    const unsigned g = tid / 256, t = tid % 256, m = m0 + g;
    // Tail subgroups also enter every WG barrier, but never store a row.
    const unsigned src = m < a.ar.M ? m : m0;
    const auto h = vjgc<float>(a.ar.hc) + src*H + t*4;
    const F4 p = load4(vjgc<float>(a.pre_in) + src*4);
    F4 raw[5], q{};
#pragma unroll
    for (unsigned i = 0; i < 5; ++i) {
        raw[i] = collapse4(p, h + 1024*i);
#pragma unroll
        for (unsigned j = 0; j < 4; ++j) q[j] = fmaf(raw[i][j], raw[i][j], q[j]);
        __builtin_amdgcn_sched_barrier(0);
    }
    __shared__ float red[4][8], inv[4];
    float x2 = tree(q, red[g], t);
    if (!t) inv[g] = 1.f / sqrtf(x2 / D + a.norm_eps);
    __syncthreads();
    if (m >= a.ar.M) return;
#pragma unroll
    for (unsigned i = 0; i < 5; ++i) {
        const unsigned c = t*4 + i*1024;
        F4 z = raw[i] * inv[g];
        if (a.gamma) z *= load4(vjgc<float>(a.gamma) + c);
        *reinterpret_cast<VJG<F4>>(vjg<float>(a.y) + m*D + c) = z;
        __builtin_amdgcn_sched_barrier(0);
    }
}
template<unsigned MaxM> WM_DEV void run(const Args& a) {
    const bool raw = MaxM == 4 && a.flags == vjdensev3::kFuseQ;
    if (!vjwar6::supported(a.wob(), raw ? a.ar.M : MaxM, raw) || gridDim.x != 40 || blockDim.x != 1024) return;
    vjwar6::wob_ar_body<MaxM, MaxM == 4>(a.ar, a.wob().d);
    const unsigned tid = vjwar6::tid_of(__builtin_amdgcn_readfirstlane(threadIdx.x >> 6));
    const unsigned tile = blockIdx.x, M = a.ar.M;
    constexpr unsigned T = MaxM <= 6 ? 1 : 2;
    const unsigned dots = 6 * ((M + T-1)/T), norms = (M+3)/4;
    // [0,40) HC ready -> [40,76) projection ready -> [76,79) all readers done.
    // WG39 clears only after every live consumer has acquired its inputs.
    publish(a, tile, tid);
    if (tile == 39) {
        if (await(a, 76, norms, tid) && tid < 79) vjg<unsigned>(a.sync)[tid] = 0;
    } else if (tile < dots) {
        if (!await(a, 0, 40, tid)) return;
        project<T>(a, tile, tid);
        publish(a, 40+tile, tid);
    } else if (tile >= 36 && tile < 36+norms) {
        if (!await(a, 0, 40, tid)) return;
        const unsigned m0 = (tile-36)*4, off = 6*m0/T;
        collapse(a, m0, tid);
        const unsigned n = dots-off < 24/T ? dots-off : 24/T;
        if (!await(a, 40+off, n, tid)) return;
        const unsigned m = m0 + tid/64;
        if (tid < 256 && m < M && tid%64 < 32)
            sinkhorn(a.hc(), vjgc<sp::RowScratch>(a.ar.scratch + offsetof(sp::Scratch, row)) + m, m, tid%64);
        publish(a, 40+tile, tid);
    }
}
#undef WM_DEV
} // namespace vjwmo
#endif
#define WM_NAME_(M) vj_ds41_verify_wob_moe_m##M
#define WM_NAME(M) WM_NAME_(M)
extern "C" __global__ __launch_bounds__(1024,1) __attribute__((amdgpu_num_vgpr(48)))
void WM_NAME(VJ_WM_M)(const vjwmo::Args a) {
#if defined(__HIP_DEVICE_COMPILE__)
    vjwmo::run<VJ_WM_M>(a);
    __builtin_amdgcn_s_waitcnt(0);
#endif
}
