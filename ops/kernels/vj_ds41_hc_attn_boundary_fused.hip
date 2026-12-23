// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_hc_attn_boundary_fused -- the FFN->Attn mHC layer boundary in ONE launch (VJ_DS41_FUSE_ATTN_BOUNDARY=1).
//
// Replaces, for one backbone transition:
//     vj_ds41_k7_down(...)                    { routed + shared down, k7 combine, FP16-wire BAR0 AllReduce -> fo }
//   + FFN hc_post over the 4-stream residual H [4][dim] fp32
//   + vj_ds41_hc_pre_fused(next layer Attn)   { HcNorm + 24-mix GEMV + Sinkhorn-20 + hc_pre + RMSNorm + Q8 image }
// with one kernel that computes the k7 down tile, reduces the three rank partials in fixed card order 0,1,2,
// updates H in place while fo is in registers, then grid-barriers and immediately computes the next layer's Attn
// hc_pre outputs from the updated residual without re-launching or re-reading H through HBM.
//
// Grid: tiles = ceil(dim / tile_rows) workgroups of 1024 threads (59 tiles for dim 5120, tile_rows 88). Phase 1 is
// the canonical vj_ds41_k7_down body (shared with vj_ds41_k7_moe.hsaco via down_body_impl): every tile pushes its
// FP16-wire partial to the TP=3 BAR0 receive banks, drains its own stores, publishes its tile flag with the
// mandatory `s_waitcnt vmcnt(0); __threadfence_system()` (vegajet::bar0::publisher protocol), waits wrap-safely,
// reduces in fixed card order, writes fo and applies the FFN hc_post over H. Phase 2 reuses the workgroup LDS after
// a scratch grid barrier: WGs 0..23 own one hc_attn_fn row each (the canonical 256-thread two-deep b128 tree of
// vj_ds41_hc_pre_fused; the extra threads of the 1024-thread WG stay idle so the reduction order is unchanged), the
// last arriving row WG runs Sinkhorn-20, and WG 24 concurrently runs the collapse + fp32 RMSNorm (eps 1e-20) + Q8
// quantisation image for the next layer's attention.
//
// The 256 B by-value kernarg is K7AttnBoundaryArgs (vjds41_k7_moe.host/spec_abi twin); the six per-card BAR0 peer
// pointers live in a static 48 B peer table so the hot path keeps the full <= 40 VGPR / 6-wave budget.
#include <hip/hip_runtime.h>
#include <stdint.h>

#define VJ_DS41_K7_NO_ENTRIES 1
#include "ops/kernels/vj_ds41_k7_moe.hip"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"

#define VJ_ATTN_BOUNDARY_MAX_DIM 5120u

namespace {

enum : uint32_t { kStatusTimeout = 2u, kStatusBadArgs = 1u, kMixArrivalWord = 32u, kOutQ8 = 1u << 2 };

__device__ __forceinline__ float warp32_max(float x) {
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x401F)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x201F)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x101F)));
    x = fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x081F)));
    return fmaxf(x, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), 0x041F)));
}

__device__ __forceinline__ float warp32_sum(float x) {
    for (uint32_t s = 16u; s >= 1u; s >>= 1u) x += __shfl_xor(x, static_cast<int>(s), 32);
    return x;
}

template <bool kGlc>
__device__ __forceinline__ float4 ld_f4(VJGC<float> p) {
    using U4 = uint32_t __attribute__((ext_vector_type(4)));
    if (kGlc) {
        const U4 w = __builtin_nontemporal_load(reinterpret_cast<VJGC<U4>>(reinterpret_cast<uint64_t>(p)));
        return __builtin_bit_cast(float4, w);
    }
    const U4 w = *reinterpret_cast<VJGC<U4>>(p);
    return __builtin_bit_cast(float4, w);
}

__device__ __forceinline__ bool boundary_abort(uint64_t status) {
    if (!status) return false;
    return (vjf::ld_u32<true>(vjgc<uint32_t>(status)) & 2u) != 0u;
}

// One-slot grid barrier on the first 128 B of scratch (counter at +0, release sense at +64), epoch as sense.
__device__ __forceinline__ bool attn_boundary_grid_barrier(const vjds41spec::K7AttnBoundaryArgs& a, uint32_t nwg) {
    __shared__ uint32_t ok;
    vegajet::bar0::drain_own_stores();
    __syncthreads();
    if (threadIdx.x == 0u) {
        VJG<uint32_t> bar = vjg<uint32_t>(a.scratch);
        bool ready = true;
        const uint32_t arrived = __hip_atomic_fetch_add(bar, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (arrived == nwg) {
            __hip_atomic_store(bar, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(bar + 16u, a.epoch, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        } else {
            const uint64_t t0 = vegajet::vmar::ar_clock();
            #pragma nounroll
            for (uint32_t spin = 0u;; ++spin) {
                const uint32_t cur = __hip_atomic_load(bar + 16u, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
                if (cur == a.epoch) break;
                if ((vegajet::vmar::ar_clock() - t0) >= vegajet::bar0::kTimeoutTicks ||
                    ((spin & 63u) == 63u && boundary_abort(a.status))) {
                    atomicOr(vjg<uint32_t>(a.status), kStatusTimeout);
                    ready = false;
                    break;
                }
                if (spin >= 32u) __builtin_amdgcn_s_sleep(1);
            }
        }
        // Sample once per WG. Per-lane status checks can diverge around later barriers
        // when a peer tile publishes an error concurrently.
        ok = ready && (vjf::ld_u32<true>(vjgc<uint32_t>(a.status)) & 3u) == 0u;
    }
    vegajet::bar0::drain_own_stores();
    __syncthreads();
    return ok != 0u;
}

struct DrainOnExit {
    __device__ __forceinline__ ~DrainOnExit() { vegajet::bar0::drain_own_stores(); }
};

struct alignas(16) AttnPreSmem {
    float y[VJ_ATTN_BOUNDARY_MAX_DIM];
    float mix[vjf::kMix];
    float pre[vjf::kHc];
    float post[vjf::kHc];
    float comb[vjf::kHc * vjf::kHc];
    float red[8];
    float x2red[8];
    float inv[1];
    uint32_t won;
};

struct attn_smem {
    vegajet::vmar::ArTileDesc ar;
    union {
        vegajet::ds41k7::dev::K7DownSmem down;
        AttnPreSmem attn;
    };
};

}  // namespace

extern "C" __global__ __launch_bounds__(1024, 1) __attribute__((amdgpu_num_vgpr(40))) void vj_ds41_hc_attn_boundary_fused(
    const vjds41spec::K7AttnBoundaryArgs a) {
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint32_t wg = blockIdx.x, nwg = gridDim.x;
    const DrainOnExit drain_on_exit;
    const uint32_t dim = a.dim, tile_rows = a.tile_rows;
    const uint32_t tiles = tile_rows ? (dim + tile_rows - 1u) / tile_rows : 0u;
    bool bad = (dim == 0u || dim > VJ_ATTN_BOUNDARY_MAX_DIM || (dim & 31u) != 0u || tile_rows == 0u ||
                tile_rows > 88u || (tile_rows & 7u) != 0u || tiles < 25u || tiles > 64u ||
                nwg != tiles || a.nranks != 3u || a.me >= a.nranks || a.epoch == 0u || a.iters == 0u ||
                a.flags != kOutQ8 || a.inter == 0u || (a.inter & 31u) != 0u || a.experts == 0u ||
                a.scratch == 0u || a.status == 0u || a.down_img == 0u || a.sh_down_img == 0u || a.expert_stride == 0u ||
                a.eaq == 0u || a.eas == 0u || a.easum == 0u || a.idx == 0u || a.w == 0u || a.ar_out == 0u ||
                a.peer_tbl == 0u || a.hc == 0u || a.post == 0u || a.comb == 0u || a.hc_fn == 0u ||
                a.hc_scale == 0u || a.hc_base == 0u || a.pre_in == 0u || a.pre_out == 0u || a.post_out == 0u ||
                a.comb_out == 0u || a.yq8 == 0u || a.yq8s == 0u);
    if (bad) {
        if (tid == 0u && a.status) atomicOr(vjg<uint32_t>(a.status), kStatusBadArgs);
        return;
    }

    __shared__ __align__(16) attn_smem sm;
    // Keep uniform operands in kernarg/SGPRs instead of materializing a
    // divergent 256-byte down descriptor from LDS in every lane.
    if (tid == 0u) {
        const VJGC<uint64_t> pt = vjgc<uint64_t>(a.peer_tbl);
        uint64_t rx[3], fl[3];
        for (uint32_t c = 0u; c < 3u; ++c) { rx[c] = pt[c]; fl[c] = pt[3u + c]; }
        vegajet::vmar::ArTileDesc& ar = sm.ar;
        ar.partial = a.ar_out; ar.out = a.ar_out;
        for (uint32_t c = 0u; c < 4u; ++c) {
            ar.peer_rx[c] = rx[c < 3u ? c : 0u];
            ar.peer_flag[c] = fl[c < 3u ? c : 0u];
        }
        ar.rx = rx[a.me]; ar.flag = fl[a.me];
        ar.me = a.me; ar.n = a.nranks; ar.rows = dim; ar.tile_rows = tile_rows; ar.epoch = a.epoch;
        ar.reserved[0] = vegajet::vmar::kArFlagFp16Wire;
        ar.reserved[1] = dim;
        ar.reserved[2] = 0u;
        ar.reserved[3] = 0u;
    }
    __syncthreads();

    // ---- phase 1: k7_down + FFN hc_post (down_body_impl publishes with s_waitcnt + __threadfence_system) ----------
    if (!vegajet::ds41k7::dev::down_body_with_ar<false, false, false, false, true>(a, sm.down, sm.ar)) return;

    // ---- grid barrier: every tile has finished updating its slice of H ---------------------------------------------
    if (!attn_boundary_grid_barrier(a, nwg)) return;

    // ---- phase 2a: 24 Attn mix-row workgroups (canonical hc_pre_fused decode GEMV + HcNorm) ----------------------
    if (wg < vjf::kMix) {
        const uint32_t row = wg;
        const uint32_t hcdim = vjf::kHc * dim, nf4 = hcdim >> 2;
        if (tid < vjf::kThreads) {
            VJGC<float> xp = vjgc<float>(a.hc);
            VJGC<float> wp = vjgc<float>(a.hc_fn) + static_cast<size_t>(row) * hcdim;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
            uint32_t idx = tid;
            for (; idx + vjf::kThreads < nf4; idx += 2u * vjf::kThreads) {
                const size_t off0 = static_cast<size_t>(idx) * 4u;
                const size_t off1 = static_cast<size_t>(idx + vjf::kThreads) * 4u;
                const float4 xf0 = ld_f4<true>(xp + off0);
                const float4 wf0 = ld_f4<false>(wp + off0);
                const float4 xf1 = ld_f4<true>(xp + off1);
                const float4 wf1 = ld_f4<false>(wp + off1);
                a0 = fmaf(xf0.x, wf0.x, a0); a1 = fmaf(xf0.y, wf0.y, a1);
                a2 = fmaf(xf0.z, wf0.z, a2); a3 = fmaf(xf0.w, wf0.w, a3);
                q0 = fmaf(xf0.x, xf0.x, q0); q1 = fmaf(xf0.y, xf0.y, q1);
                q2 = fmaf(xf0.z, xf0.z, q2); q3 = fmaf(xf0.w, xf0.w, q3);
                a0 = fmaf(xf1.x, wf1.x, a0); a1 = fmaf(xf1.y, wf1.y, a1);
                a2 = fmaf(xf1.z, wf1.z, a2); a3 = fmaf(xf1.w, wf1.w, a3);
                q0 = fmaf(xf1.x, xf1.x, q0); q1 = fmaf(xf1.y, xf1.y, q1);
                q2 = fmaf(xf1.z, xf1.z, q2); q3 = fmaf(xf1.w, xf1.w, q3);
            }
            for (; idx < nf4; idx += vjf::kThreads) {
                const size_t off = static_cast<size_t>(idx) * 4u;
                const float4 xf = ld_f4<true>(xp + off);
                const float4 wf = ld_f4<false>(wp + off);
                a0 = fmaf(xf.x, wf.x, a0); a1 = fmaf(xf.y, wf.y, a1);
                a2 = fmaf(xf.z, wf.z, a2); a3 = fmaf(xf.w, wf.w, a3);
                q0 = fmaf(xf.x, xf.x, q0); q1 = fmaf(xf.y, xf.y, q1);
                q2 = fmaf(xf.z, xf.z, q2); q3 = fmaf(xf.w, xf.w, q3);
            }
            const float dot = warp32_sum((a0 + a1) + (a2 + a3));
            const float x2 = warp32_sum((q0 + q1) + (q2 + q3));
            if (lane == 0u) { sm.attn.red[wave] = dot; sm.attn.x2red[wave] = x2; }
        }
        __syncthreads();
        if (tid == 0u) {
            float dt = sm.attn.red[0] + sm.attn.red[1];
            dt += sm.attn.red[2]; dt += sm.attn.red[3]; dt += sm.attn.red[4];
            dt += sm.attn.red[5]; dt += sm.attn.red[6]; dt += sm.attn.red[7];
            float qt = sm.attn.x2red[0] + sm.attn.x2red[1];
            qt += sm.attn.x2red[2]; qt += sm.attn.x2red[3]; qt += sm.attn.x2red[4];
            qt += sm.attn.x2red[5]; qt += sm.attn.x2red[6]; qt += sm.attn.x2red[7];
            if (row < 4u) vjg<float>(a.pre_out)[row] = dt;
            else if (row < 8u) vjg<float>(a.post_out)[row - 4u] = dt;
            else vjg<float>(a.comb_out)[row - 8u] = dt;
            sm.attn.inv[0] = 1.0f / sqrtf(qt / static_cast<float>(hcdim) + a.norm_eps);
            vegajet::bar0::drain_own_stores();
            const uint32_t old = __hip_atomic_fetch_add(vjg<uint32_t>(a.scratch) + kMixArrivalWord, 1u,
                                                       __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            sm.attn.won = (old == vjf::kMix - 1u) ? 1u : 0u;
        }
        __syncthreads();
        if (!sm.attn.won) return;
        __threadfence();
        if (tid < vjf::kMix) {
            float raw;
            if (tid < 4u) raw = vjf::ld_f32<true>(vjgc<float>(a.pre_out) + tid);
            else if (tid < 8u) raw = vjf::ld_f32<true>(vjgc<float>(a.post_out) + (tid - 4u));
            else raw = vjf::ld_f32<true>(vjgc<float>(a.comb_out) + (tid - 8u));
            sm.attn.mix[tid] = raw * sm.attn.inv[0];
        }
        __syncthreads();
        if (wave == 0u) {
            const VJGC<float> scale = vjgc<float>(a.hc_scale);
            const VJGC<float> base = vjgc<float>(a.hc_base);
            const uint32_t idx16 = lane & 15u, r4 = idx16 >> 2, c4 = idx16 & 3u;
            if (lane < 8u) {
                if (lane < 4u) sm.attn.pre[lane] = vj_ds41::sigmoidf(sm.attn.mix[lane] * scale[0] + base[lane]) + a.hc_eps;
                else {
                    const uint32_t j = lane - 4u;
                    sm.attn.post[j] = 2.0f * vj_ds41::sigmoidf(sm.attn.mix[j + 4u] * scale[1] + base[j + 4u]);
                }
            }
            float c = sm.attn.mix[8u + idx16] * scale[2] + base[8u + idx16];
            float m = __shfl(c, static_cast<int>(r4 * 4u), 32);
            for (uint32_t k = 1u; k < 4u; ++k) {
                const float v = __shfl(c, static_cast<int>(r4 * 4u + k), 32);
                m = v > m ? v : m;
            }
            const float e = expf(c - m);
            float ssum = __shfl(e, static_cast<int>(r4 * 4u), 32);
            ssum += __shfl(e, static_cast<int>(r4 * 4u + 1u), 32);
            ssum += __shfl(e, static_cast<int>(r4 * 4u + 2u), 32);
            ssum += __shfl(e, static_cast<int>(r4 * 4u + 3u), 32);
            c = e / ssum + a.hc_eps;
            for (uint32_t it = 0u; it < a.iters; ++it) {
                if (it) {
                    float sr = __shfl(c, static_cast<int>(r4 * 4u), 32);
                    sr += __shfl(c, static_cast<int>(r4 * 4u + 1u), 32);
                    sr += __shfl(c, static_cast<int>(r4 * 4u + 2u), 32);
                    sr += __shfl(c, static_cast<int>(r4 * 4u + 3u), 32);
                    c = c / (sr + a.hc_eps);
                }
                float sc = __shfl(c, static_cast<int>(c4), 32);
                sc += __shfl(c, static_cast<int>(4u + c4), 32);
                sc += __shfl(c, static_cast<int>(8u + c4), 32);
                sc += __shfl(c, static_cast<int>(12u + c4), 32);
                c = c / (sc + a.hc_eps);
            }
            if (lane < 16u) sm.attn.comb[idx16] = c;
        }
        __syncthreads();
        if (tid < vjf::kHc) {
            vjg<float>(a.pre_out)[tid] = sm.attn.pre[tid];
            vjg<float>(a.post_out)[tid] = sm.attn.post[tid];
        }
        if (tid < 16u) vjg<float>(a.comb_out)[tid] = sm.attn.comb[tid];
        __syncthreads();
        if (tid == 0u) {
            __hip_atomic_store(vjg<uint32_t>(a.scratch) + kMixArrivalWord, 0u,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        return;
    }

    // ---- phase 2b: collapse lane (WG 24): Attn hc_pre + RMSNorm + Q8 activation image -----------------------------
    if (wg == vjf::kMix) {
        const uint32_t dim4 = dim >> 2;
        const uint32_t hcdim = vjf::kHc * dim;
        const bool has_gamma = (a.norm_w != 0ull);
        float4* sy4 = reinterpret_cast<float4*>(sm.attn.y);
        if (tid < vjf::kThreads) {
            VJGC<float> xp = vjgc<float>(a.hc);
            const float4 pin = ld_f4<true>(vjgc<float>(a.pre_in));
            float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
            for (uint32_t idx = tid; idx < dim4; idx += vjf::kThreads) {
                const size_t off = static_cast<size_t>(idx) * 4u;
                const float4 x0 = ld_f4<true>(xp + off);
                const float4 x1 = ld_f4<true>(xp + off + dim);
                const float4 x2 = ld_f4<true>(xp + off + 2u * dim);
                const float4 x3 = ld_f4<true>(xp + off + 3u * dim);
                float4 y;
                y.x = (pin.x * x0.x + pin.y * x1.x) + (pin.z * x2.x + pin.w * x3.x);
                y.y = (pin.x * x0.y + pin.y * x1.y) + (pin.z * x2.y + pin.w * x3.y);
                y.z = (pin.x * x0.z + pin.y * x1.z) + (pin.z * x2.z + pin.w * x3.z);
                y.w = (pin.x * x0.w + pin.y * x1.w) + (pin.z * x2.w + pin.w * x3.w);
                sy4[idx] = y;
                y0 = fmaf(y.x, y.x, y0); y1 = fmaf(y.y, y.y, y1);
                y2 = fmaf(y.z, y.z, y2); y3 = fmaf(y.w, y.w, y3);
            }
            const float ssy = warp32_sum((y0 + y1) + (y2 + y3));
            if (lane == 0u) sm.attn.red[wave] = ssy;
        }
        __syncthreads();
        if (tid == 0u) {
            float tot = sm.attn.red[0] + sm.attn.red[1];
            tot += sm.attn.red[2]; tot += sm.attn.red[3]; tot += sm.attn.red[4];
            tot += sm.attn.red[5]; tot += sm.attn.red[6]; tot += sm.attn.red[7];
            sm.attn.inv[0] = 1.0f / sqrtf(tot / static_cast<float>(dim) + a.norm_eps);
        }
        __syncthreads();
        const float rsqrt2 = sm.attn.inv[0];
        if (has_gamma) {
            if (tid < vjf::kThreads) {
                const VJGC<float> nw = vjgc<float>(a.norm_w);
                for (uint32_t idx = tid; idx < dim4; idx += vjf::kThreads) {
                    float4 yv = sy4[idx];
                    const float4 gv = ld_f4<false>(nw + static_cast<size_t>(idx) * 4u);
                    yv.x = (yv.x * rsqrt2) * gv.x;
                    yv.y = (yv.y * rsqrt2) * gv.y;
                    yv.z = (yv.z * rsqrt2) * gv.z;
                    yv.w = (yv.w * rsqrt2) * gv.w;
                    sy4[idx] = yv;
                }
            }
            __syncthreads();
        }
        const uint32_t nb = dim >> 5;
        if (tid < vjf::kThreads) {
            VJG<int8_t> yq = vjg<int8_t>(a.yq8);
            VJG<float> ys = vjg<float>(a.yq8s);
            for (uint32_t b = wave; b < nb; b += 8u) {
                const uint32_t c = b * 32u + lane;
                const float raw = sm.attn.y[c];
                if (a.yq8) {
                    const float amax = warp32_max(fabsf(raw));
                    const float d0 = vjf::q8_scale(amax);
                    const float d = has_gamma ? d0 : d0 * rsqrt2;
                    yq[c] = vjf::q8_code(raw, amax);
                    ys[b] = d;
                }
            }
        }
        (void)hcdim;
    }
}
