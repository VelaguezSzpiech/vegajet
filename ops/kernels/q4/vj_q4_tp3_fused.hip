// SPDX-License-Identifier: AGPL-3.0-only
// Resident 60-WG (60-CU) fused M=1 kernels for Qwen4-35B-A3B on AMD MI50 (gfx906):
//   1. vj_q4_out_[ar_]hc_down_m1_q8:
//        Fuses lin_out / full_o Q8 GEMV + direct BAR0 ar_cells<2> push/poll (when UseAR)
//        + HC combine + next-site grouped RMSNorm/Q8 + next-site hc_down_inject (260x8192 Q8)
//        into ONE launch! Eliminates 2 launches/site AND overlaps BAR0 transit with GEMV tail!
//   2. vj_q4_moe_dn_[ar_]hc_down_m1_{q5k_q8, q6k_q8}:
//        Fuses L2-hot f32->LDS Q8 MoE+Shared Down GEMV + direct BAR0 ar_cells<2> push/poll
//        + HC combine + next-site grouped RMSNorm/Q8 + next-site hc_down_inject
//        into ONE launch!
// Both finish with next-site Q8 hc_up_mix when a next site exists.
// Grid MUST be (60, 1, 1), block (256, 1, 1), no concurrent work.
#include "ops/kernels/q4/q4_dev.hiph"
#ifdef Q4_EMU
#include <sched.h>
#include <time.h>
#include "ops/kernels/m5n/vj_m5n_glue_abi.hpp"
// CPU time of the process, so that a paused or crowded machine cannot run into the limit: 50,000,000 ticks = 5 s.
static inline uint64_t __builtin_amdgcn_s_memrealtime() { timespec t; clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &t); return (uint64_t(t.tv_sec) * 1000000000ull + uint64_t(t.tv_nsec)) / 100ull; }
#define Q4_EMU_YIELD() sched_yield()
#else
#include "ops/kernels/m5n/vj_m5n_ar.hiph"
#endif

namespace vegajet::q4 {

namespace {

// All groups of the launch meet here. Each wave waits for its own stores before its group counts itself in, and drops its first-level
// cache afterwards, because lines it holds may have been completed by other compute units. On a timeout the whole group leaves.
__device__ __forceinline__ bool l2_grid_sync(uint32_t* bar, uint32_t target, uint32_t* status, uint32_t* s_ok) {
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0u) {
        uint32_t ok = 1u;
        __atomic_fetch_add(bar, 1u, __ATOMIC_RELEASE);
        const uint64_t start = __builtin_amdgcn_s_memrealtime();  // 25 MHz
        for (;;) {
            uint32_t seen;
#ifdef Q4_EMU
            seen = *bar;
            Q4_EMU_YIELD();
#else
            asm volatile("global_load_dword %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)" : "=&v"(seen) : "v"(bar) : "memory");
#endif
            if (int32_t(seen - target) >= 0) break;
            const uint64_t waited = __builtin_amdgcn_s_memrealtime() - start;
            if (waited > 50000000ull || (waited > 1250ull && __atomic_load_n(status, __ATOMIC_RELAXED))) {
                __atomic_store_n(status, 1u, __ATOMIC_RELAXED);
                ok = 0u;
                break;
            }
        }
        *s_ok = ok;
    }
    __syncthreads();
    __threadfence();
    return *s_ok != 0u;
}

__device__ __forceinline__ void bar0_push_pair(const vegajet::m5n::AllreduceKA& ar, uint32_t idx,
                                               float v0, float v1, float* blk_out) {
    const _Float16 h0 = static_cast<_Float16>(v0);
    const _Float16 h1 = static_cast<_Float16>(v1);
    uint16_t b0, b1;
    __builtin_memcpy(&b0, &h0, 2);
    __builtin_memcpy(&b1, &h1, 2);
    const uint32_t tag = ar.tag & 0xFFFFu;
    const uint32_t lo = uint32_t(b0) | (uint32_t(b1) << 16);
    const uint64_t cell = (uint64_t(tag << 16) << 32) | uint64_t(lo);
    const uint32_t p0 = ar.me == 0u ? 1u : 0u;
    const uint32_t p1 = ar.me == 2u ? 1u : 2u;
    __builtin_nontemporal_store(cell, ar.tx[p0] + idx);
    __builtin_nontemporal_store(cell, ar.tx[p1] + idx);
    blk_out[idx] = static_cast<float>(h0);
    blk_out[idx + 1024u] = static_cast<float>(h1);
}

__device__ __forceinline__ bool bar0_poll_pair(const vegajet::m5n::AllreduceKA& ar, uint32_t idx, float* blk_out) {
    const uint32_t tag = ar.tag & 0xFFFFu;
    const uint32_t p0 = ar.me == 0u ? 1u : 0u;
    const uint32_t p1 = ar.me == 2u ? 1u : 2u;
    const uint64_t* r0 = ar.rx[p0] + idx;
    const uint64_t* r1 = ar.rx[p1] + idx;
    uint2 c0, c1;
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
    for (;;) {
#ifdef Q4_EMU
        memcpy(&c0, r0, 8);
        memcpy(&c1, r1, 8);
        Q4_EMU_YIELD();
#else
        asm volatile("global_load_dwordx2 %0, %2, off glc slc\n\tglobal_load_dwordx2 %1, %3, off glc slc\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(c0), "=&v"(c1) : "v"(r0), "v"(r1) : "memory");
#endif
        if ((c0.y >> 16) == tag && (c1.y >> 16) == tag) break;
        const uint64_t waited = __builtin_amdgcn_s_memrealtime() - start;
        if (waited > 50000000ull || (waited > 1250ull && __atomic_load_n(ar.status, __ATOMIC_RELAXED))) {
            __atomic_store_n(ar.status, 1u, __ATOMIC_RELAXED);
            return false;
        }
    }
    auto u16_f = [](uint32_t w, uint32_t sh) {
        const uint16_t b = uint16_t((w >> sh) & 0xFFFFu);
        _Float16 h;
        __builtin_memcpy(&h, &b, 2);
        return static_cast<float>(h);
    };
    const float v0 = blk_out[idx];
    const float v1 = blk_out[idx + 1024u];
    const float a0 = u16_f(c0.x, 0u), b0 = u16_f(c1.x, 0u);
    const float a1 = u16_f(c0.x, 16u), b1 = u16_f(c1.x, 16u);
    blk_out[idx] = ar.me == 0u ? (0.0f + v0 + a0 + b0) : (ar.me == 1u ? (0.0f + a0 + v0 + b0) : (0.0f + a0 + b0 + v0));
    blk_out[idx + 1024u] = ar.me == 0u ? (0.0f + v1 + a1 + b1) : (ar.me == 1u ? (0.0f + a1 + v1 + b1) : (0.0f + a1 + b1 + v1));
    return true;
}

// Shared Stage 2 + Stage 3 epilogue for resident 60-WG kernels:
//   - Optional BAR0 poll (WGs 0..3) + 4-WG sync
//   - HC combine + next-site grouped RMSNorm/Q8 (WGs 0..3, 1 WG per HC stream!)
//   - 60-WG sync
//   - Optional next-site hc_down_inject [hc_down_rows, 8192] Q8 across all 60 WGs (4 waves/row)!
template <bool UseAR>
__device__ __forceinline__ void stage23_ar_hc_down(
    const vegajet::m5n::AllreduceKA& ar, const HcCombineKA& hc,
    uint64_t dn_wq, uint64_t dn_wd, uint64_t dn_y, uint32_t hc_down_rows,
    uint32_t* bar, uint32_t bar60_base, uint32_t bar4_base,
    float* s_w4, uint32_t* s_ok, const SiteUpKA& up) {
    const uint32_t wg = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    float* blk = VJ_GLOBAL_PTR(float, hc.block_out);

    // Barrier 1: all 60 WGs finished Stage 1 (blk_out visible in L2, all BAR0 cells pushed!)
    if (!l2_grid_sync(&bar[0], bar60_base + 60u, ar.status, s_ok)) return;

    if (wg < 4u) {
        if constexpr (UseAR) {
            __syncthreads();  // all waves have consumed the first grid result
            // Never strand the other lanes at a group barrier on a partial timeout.
            if (!bar0_poll_pair(ar, wg * 256u + tid, blk)) __atomic_store_n(s_ok, 0u, __ATOMIC_RELAXED);
            __syncthreads();
            if (!*s_ok) return;
            if (!l2_grid_sync(&bar[1], bar4_base + 4u, ar.status, s_ok)) return;
        }
        // WG s = 0..3 runs HC combine + next-site RMSNorm + Q8/xs on stream s!
        const uint32_t s = wg;
        float* res = VJ_GLOBAL_PTR(float, hc.res_hc) + s * kD;
        const float w_inj = VJ_GLOBAL_PTR(const float, hc.inject)[s];

        float ss = 0.0f;
        for (uint32_t i = tid; i < kD; i += 256u) {
            const float nv = fmaf(blk[i], w_inj, res[i]);
            res[i] = nv;
            if (hc.next_norm) ss = fmaf(nv, nv, ss);
        }
        if (hc.next_norm) {
            ss = vjred::sum64_dpp(ss);
            if (lane == 0u) s_w4[wave] = ss;
            __syncthreads();
            const float inv = rsqrtf((s_w4[0] + s_w4[1] + s_w4[2] + s_w4[3]) * (1.0f / static_cast<float>(kD)) + hc.eps);

            const float* nw = VJ_GLOBAL_PTR(const float, hc.next_norm) + s * kD;
            float* nxn = VJ_GLOBAL_PTR(float, hc.next_xn) + s * kD;
            int8_t* nxq = VJ_GLOBAL_PTR(int8_t, hc.next_xq) + s * kD;
            float* nxd = VJ_GLOBAL_PTR(float, hc.next_xd) + s * 64u;
            int32_t* nxs = VJ_GLOBAL_PTR(int32_t, hc.next_xs) + s * 64u;

            const uint32_t hwave = tid >> 5;
            const uint32_t hlane = tid & 31u;
            for (uint32_t base = 0u; base < kD; base += 256u) {
                const uint32_t idx = base + tid;
                const float nv = res[idx] * inv * nw[idx];
                nxn[idx] = nv;
                const uint32_t grp = (base >> 5) + hwave;
                quant32_halfwave(nv, &nxq[idx], hlane == 0u ? &nxd[grp] : nullptr, hlane == 0u ? &nxs[grp] : nullptr);
            }
        }
    }

    if (hc_down_rows == 0u) return;

    // Barrier 2: WGs 0..3 finished next_xq/next_xd -> all 60 WGs run hc_down_inject [hc_down_rows, 8192]!
    if (!l2_grid_sync(&bar[0], bar60_base + 120u, ar.status, s_ok)) return;

    const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, dn_wq), hc_down_rows * kHcDim);
    const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, dn_wd), hc_down_rows * 512u);
    const Srd sxq = make_srd(VJ_GLOBAL_PTR(const int8_t, hc.next_xq), kHcDim);
    const Srd sxd = make_srd(VJ_GLOBAL_PTR(const float, hc.next_xd), 1024u);
    float* y_dn = VJ_GLOBAL_PTR(float, dn_y);

    const uint32_t c0 = (wave << 11) + (lane << 4);
    const uint32_t c1 = c0 + 1024u;
    // Load L2-hot xq/xd ONCE into registers (reused across all 4..5 output rows this WG handles!)
    const uint4 x0 = buf_ld<uint4>(sxq, c0, 0u);
    const float xd0 = buf_ld<float>(sxd, (c0 >> 5) << 2, 0u);
    const uint4 x1 = buf_ld<uint4>(sxq, c1, 0u);
    const float xd1 = buf_ld<float>(sxd, (c1 >> 5) << 2, 0u);

#pragma unroll 1
    for (uint32_t r = wg; r < hc_down_rows; r += 60u) {
        const uint32_t ro = r * kHcDim;
        const uint32_t dro = r * 512u;
        const uint4 w0 = buf_ld<uint4, 3>(swq, c0, ro);
        const uint16_t d0 = buf_ld<uint16_t, 3>(swd, (c0 >> 5) << 1, dro);
        const uint4 w1 = buf_ld<uint4, 3>(swq, c1, ro);
        const uint16_t d1 = buf_ld<uint16_t, 3>(swd, (c1 >> 5) << 1, dro);
        Q4_SCHED_BARRIER();
        float acc = fmaf(f16_bits_to_f32(d0) * xd0, static_cast<float>(dot16_q8_i32(w0, x0)), 0.0f);
        acc = fmaf(f16_bits_to_f32(d1) * xd1, static_cast<float>(dot16_q8_i32(w1, x1)), acc);
        acc = vjred::sum64_dpp(acc);
        if (lane == 0u) s_w4[wave] = acc;
        __syncthreads();
        if (tid == 0u) y_dn[r] = s_w4[0] + s_w4[1] + s_w4[2] + s_w4[3];
        __syncthreads();
    }

    if (!l2_grid_sync(&bar[0], bar60_base + 180u, ar.status, s_ok)) return;
    // Reuse the old injection buffer only after every residual reader is done.
    __shared__ uint4 lo[16];
    __shared__ float scales[8], mix[32];
    const float v = silu_dev(y_dn[tid] * 0.25f);
    quant32_halfwave(v, reinterpret_cast<int8_t*>(lo) + tid,
                     (tid & 31u) == 0u ? scales + (tid >> 5) : nullptr, nullptr);
    if (wg == 0u && tid < kHc && hc_down_rows == 260u)
        VJ_GLOBAL_PTR(float, hc.inject)[tid] = 2.0f * sigmoid_dev(y_dn[kHcLr + tid] * 0.25f);
    __syncthreads();

    const Srd uq = make_srd(VJ_GLOBAL_PTR(const void, up.wq), kHcDim * 256u);
    const Srd ud = make_srd(VJ_GLOBAL_PTR(const void, up.wd), kHcDim * 16u);
    const uint32_t g = tid & 7u;
    const uint4 a = lo[g * 2u], b = lo[g * 2u + 1u];
    const float scale = scales[g];
    // 64 quantization tiles on 60 groups. Only groups 0..3 need a second tile.
#pragma unroll 1
    for (uint32_t tile = wg; tile < 64u; tile += 60u) {
        float sum = 0.0f;
#pragma unroll 1
        for (uint32_t s = 0; s < kHc; ++s) {
            const uint32_t r = s * kD + tile * 32u + (tid >> 3);
            const uint4 wa = buf_ld<uint4, 3>(uq, g << 5, r << 8);
            const uint4 wb = buf_ld<uint4, 3>(uq, (g << 5) + 16u, r << 8);
            const uint16_t d = buf_ld<uint16_t, 3>(ud, g << 1, r << 4);
            const float x = VJ_GLOBAL_PTR(const float, hc.next_xn)[r];
            Q4_SCHED_BARRIER();
            const float gate = vjred::sum8_dpp((f16_bits_to_f32(d) * scale) * static_cast<float>(dot16_q8_i32(wa, a) + dot16_q8_i32(wb, b)));
            if (!g) sum = fmaf(x, sigmoid_dev(gate), sum);
        }
        if (!g) mix[tid >> 3] = sum * 0.25f;
        __syncthreads();
        if (tid < 64u) {
            const uint32_t j = tile * 32u + tid;
            const float y = tid < 32u ? mix[tid] : 0.0f;
            if (tid < 32u) VJ_GLOBAL_PTR(float, up.mixed)[j] = y;
            quant32_halfwave(y, tid < 32u ? VJ_GLOBAL_PTR(int8_t, up.xq) + j : nullptr,
                             tid == 0u ? VJ_GLOBAL_PTR(float, up.xd) + tile : nullptr,
                             tid == 0u ? VJ_GLOBAL_PTR(int32_t, up.xs) + tile : nullptr);
        }
        __syncthreads();
    }
}

template <bool UseAR, class KA>
__device__ __forceinline__ void out_ar_hc_down_impl(const KA* a) {
    __shared__ uint4 s_xq[256]; // up to 4096 int8 (4 KB LDS -> covers both TP=3 1536 and 1-card 4096!)
    __shared__ float s_xd[128]; // up to 128 groups (512 B LDS)
    __shared__ float s_w4[4];
    __shared__ uint32_t s_ok;

    const uint32_t wg = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t K = a->K_in;
    const uint32_t nb = K >> 5;
    const uint32_t n16 = K >> 4;

    const Srd sxq = make_srd(VJ_GLOBAL_PTR(const int8_t, a->in_xq), K);
    const Srd sxd = make_srd(VJ_GLOBAL_PTR(const float, a->in_xd), nb << 2);
    if (tid < n16) s_xq[tid] = buf_ld<uint4>(sxq, tid << 4, 0u);
    if (tid < nb) s_xd[tid] = buf_ld<float>(sxd, tid << 2, 0u);
    __syncthreads();

    const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a->out_wq), kD * K);
    const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a->out_wd), kD * (nb << 1));
    float* blk_out = VJ_GLOBAL_PTR(float, a->hc.block_out);

    auto dot_row = [&](uint32_t r) -> float {
        float acc = 0.0f;
        const uint32_t ro = r * K;
        const uint32_t dro = r * (nb << 1);
#pragma unroll 1
        for (uint32_t k0 = 0u; k0 < K; k0 += 2048u) {
            const uint32_t len = (K - k0) < 2048u ? (K - k0) : 2048u;
            const uint32_t l16 = len >> 4;
            const uint32_t g0 = k0 >> 4;
            const bool h0 = lane < l16;
            const bool h1 = (lane + 64u) < l16;
            const uint4 w0 = h0 ? buf_ld<uint4, 3>(swq, lane << 4, ro + k0) : uint4{0u, 0u, 0u, 0u};
            const uint16_t d0 = h0 ? buf_ld<uint16_t, 3>(swd, lane & ~1u, dro + ((k0 >> 5) << 1)) : 0u;
            const uint4 w1 = h1 ? buf_ld<uint4, 3>(swq, (lane + 64u) << 4, ro + k0) : uint4{0u, 0u, 0u, 0u};
            const uint16_t d1 = h1 ? buf_ld<uint16_t, 3>(swd, (lane + 64u) & ~1u, dro + ((k0 >> 5) << 1)) : 0u;
            Q4_SCHED_BARRIER();
            if (h0) acc = fmaf(f16_bits_to_f32(d0) * s_xd[(g0 + lane) >> 1], static_cast<float>(dot16_q8_i32(w0, s_xq[g0 + lane])), acc);
            if (h1) acc = fmaf(f16_bits_to_f32(d1) * s_xd[(g0 + lane + 64u) >> 1], static_cast<float>(dot16_q8_i32(w1, s_xq[g0 + lane + 64u])), acc);
        }
        return vjred::sum64_dpp(acc);
    };

#pragma unroll 1
    for (uint32_t r = wg * 4u + wave; r < 1024u; r += 240u) {
        const float v0 = dot_row(r);
        const float v1 = dot_row(r + 1024u);
        if (lane == 0u) {
            if constexpr (UseAR) {
                bar0_push_pair(a->ar, r, v0, v1, blk_out);
            } else {
                blk_out[r] = v0;
                blk_out[r + 1024u] = v1;
            }
        }
    }

    const vegajet::m5n::AllreduceKA ar_c = a->ar;
    const HcCombineKA hc_c = a->hc;
    const uint64_t dn_wq = a->dn_wq, dn_wd = a->dn_wd, dn_y = a->dn_y, bar_p = a->bar_ptr;
    const uint32_t dn_rows = a->hc_down_rows, b60 = a->bar60_base, b4 = a->bar4_base;
    stage23_ar_hc_down<UseAR>(ar_c, hc_c, dn_wq, dn_wd, dn_y, dn_rows,
                              VJ_GLOBAL_PTR(uint32_t, bar_p), b60, b4, s_w4, &s_ok, SiteUpKA(a->up));
}

// K-quant dot helper for Stage 1 MoE Down
__device__ __forceinline__ float lo16_f(uint32_t dm) { return f16_bits_to_f32(uint16_t(dm & 0xFFFFu)); }
__device__ __forceinline__ float hi16_f(uint32_t dm) { return f16_bits_to_f32(uint16_t(dm >> 16)); }

template <uint32_t ExpFmt, bool UseAR, class KA>
__device__ __forceinline__ void moe_dn_ar_hc_down_impl(const KA* a) {
    __shared__ uint4 s_hq[9u * 32u];
    __shared__ float s_hd[9u * 16u];
    __shared__ int32_t s_hs[9u * 16u];
    __shared__ uint32_t s_idx[8];
    __shared__ float s_w[9];
    __shared__ float s_w4[4];
    __shared__ uint32_t s_ok;

    const uint32_t wg = blockIdx.x;
    const uint32_t tid = threadIdx.x;
    const uint32_t ff = a->moe.ff;
    const uint32_t nb = ff >> 5;

    // Quantize L2-hot h_f32[9, ff] into LDS Q8/xs
    {
        const float* hf = VJ_GLOBAL_PTR(const float, a->moe.h_xq);
        int8_t* sq8 = reinterpret_cast<int8_t*>(s_hq);
        const uint32_t hwave = tid >> 5;
        const uint32_t hlane = tid & 31u;
        const uint32_t total_grps = 9u * nb;
#pragma unroll 1
        for (uint32_t g0 = 0u; g0 < total_grps; g0 += 8u) {
            const uint32_t gi = g0 + hwave;
            const bool act = gi < total_grps;
            const uint32_t sl = act ? (gi / nb) : 0u;
            const uint32_t gb = act ? (gi - sl * nb) : 0u;
            const float v = act ? hf[sl * ff + gb * 32u + hlane] : 0.0f;
            quant32_halfwave(v, act ? &sq8[sl * 512u + gb * 32u + hlane] : nullptr,
                             (act && hlane == 0u) ? &s_hd[sl * 16u + gb] : nullptr,
                             (act && hlane == 0u) ? &s_hs[sl * 16u + gb] : nullptr);
        }
    }
    if (tid < 8u) {
        s_idx[tid] = VJ_GLOBAL_PTR(const uint32_t, a->moe.top_idx)[tid];
        s_w[tid] = VJ_GLOBAL_PTR(const float, a->moe.top_w)[tid];
    }
    if (tid == 8u) s_w[8] = VJ_GLOBAL_PTR(const float, a->moe.sh_gate)[0];
    __syncthreads();

    // 16 rows per 256-thread WG iteration (16 lanes/row along ff/32 <= 16!)
    const uint32_t lr = tid >> 4;
    const uint32_t g = tid & 15u;
    const uint32_t q_rb = ff >> 1;
    const uint32_t h_rb = (ExpFmt == kWFmtQ6K) ? (ff >> 2) : (ff >> 3);
    const uint32_t d_rb = nb << 2;
    const uint64_t eq_b = uint64_t(kD) * q_rb;
    const uint64_t eh_b = uint64_t(kD) * h_rb;
    const uint64_t ed_b = uint64_t(kD) * d_rb;
    const Srd sh_wq = make_srd(VJ_GLOBAL_PTR(const void, a->moe.sh_wq), kD * ff);
    const Srd sh_wd = make_srd(VJ_GLOBAL_PTR(const void, a->moe.sh_wd), kD * (nb << 1));
    float* blk_out = VJ_GLOBAL_PTR(float, a->hc.block_out);

    // A wave covers four consecutive rows. Fold the row within the wave into
    // the group offset so the three row bases live in scalar registers.
    const uint32_t col = (lr & 3u) * nb + g;
    auto eval_row = [&](uint32_t r) -> float {
        const uint32_t row = Q4_UNIFORM(r & ~3u);
        float tot = 0.0f;
#pragma unroll 1
        for (uint32_t sl = 0u; sl < 8u; ++sl) {
            const uint32_t e = Q4_UNIFORM(s_idx[sl]);
            float part = 0.0f;
            if (g < nb) {
                const Srd swq = make_srd(VJ_GLOBAL_PTR(const uint8_t, a->moe.exp_wq) + uint64_t(e) * eq_b, uint32_t(eq_b));
                const Srd swh = make_srd(VJ_GLOBAL_PTR(const uint8_t, a->moe.exp_wh) + uint64_t(e) * eh_b, uint32_t(eh_b));
                const Srd swd = make_srd(VJ_GLOBAL_PTR(const uint8_t, a->moe.exp_wd) + uint64_t(e) * ed_b, uint32_t(ed_b));
                const uint4 wp = buf_ld<uint4, 3>(swq, col << 4, row * q_rb);
                const uint32_t dm = buf_ld<uint32_t, 3>(swd, col << 2, row * d_rb);
                const uint4 x0 = s_hq[sl * 32u + (g << 1)];
                const uint4 x1 = s_hq[sl * 32u + ((g << 1) | 1u)];
                const float xd = s_hd[sl * 16u + g];
                const int32_t xs = s_hs[sl * 16u + g];
                if constexpr (ExpFmt == kWFmtQ6K) {
                    const uint2 wh = buf_ld<uint2, 3>(swh, col << 3, row * h_rb);
                    Q4_SCHED_BARRIER();
                    const int32_t d_lo = dot16_q6_i32(wp.x, wp.y, wh.x, x0, xs_lo16(xs));
                    const int32_t d_hi = dot16_q6_i32(wp.z, wp.w, wh.y, x1, xs_hi16(xs));
                    part = fmaf(lo16_f(dm) * xd, static_cast<float>(d_lo), (hi16_f(dm) * xd) * static_cast<float>(d_hi));
                } else {
                    const uint32_t wh = buf_ld<uint32_t, 3>(swh, col << 2, row * h_rb);
                    Q4_SCHED_BARRIER();
                    const int32_t dot = dot32_u5_i32(wp, wh, x0, x1);
                    part = fmaf(lo16_f(dm) * xd, static_cast<float>(dot), (hi16_f(dm) * xd) * static_cast<float>(xs_sum32(xs)));
                }
            }
            tot = fmaf(s_w[sl], sum16_dpp(part), tot);
        }
        // Shared expert (Q8_0 on trunk)
        float sh_part = 0.0f;
        if (g < nb) {
            const uint4 w0 = buf_ld<uint4, 3>(sh_wq, col << 5, row * ff);
            const uint4 w1 = buf_ld<uint4, 3>(sh_wq, (col << 5) + 16u, row * ff);
            const uint16_t d = buf_ld<uint16_t, 3>(sh_wd, col << 1, row * (nb << 1));
            const uint4 x0 = s_hq[8u * 32u + (g << 1)];
            const uint4 x1 = s_hq[8u * 32u + ((g << 1) | 1u)];
            Q4_SCHED_BARRIER();
            sh_part = (f16_bits_to_f32(d) * s_hd[8u * 16u + g]) * static_cast<float>(dot16_q8_i32(w0, x0) + dot16_q8_i32(w1, x1));
        }
        return fmaf(s_w[8], sum16_dpp(sh_part), tot);
    };

    // Only the exchange needs a pair live at once.
#pragma unroll 1
    for (uint32_t r = wg * 16u + lr; r < (UseAR ? 1024u : kD); r += 960u) {
        const float v0 = eval_row(r);
        if constexpr (UseAR) {
            const float v1 = eval_row(r + 1024u);
            if (g == 0u) bar0_push_pair(a->ar, r, v0, v1, blk_out);
        } else if (g == 0u) {
            blk_out[r] = v0;
        }
    }

    const vegajet::m5n::AllreduceKA ar_c = a->ar;
    const HcCombineKA hc_c = a->hc;
    const uint64_t dn_wq = a->dn_wq, dn_wd = a->dn_wd, dn_y = a->dn_y, bar_p = a->bar_ptr;
    const uint32_t dn_rows = a->hc_down_rows, b60 = a->bar60_base, b4 = a->bar4_base;
    stage23_ar_hc_down<UseAR>(ar_c, hc_c, dn_wq, dn_wd, dn_y, dn_rows,
                              VJ_GLOBAL_PTR(uint32_t, bar_p), b60, b4, s_w4, &s_ok, SiteUpKA(a->up));
}

}  // namespace

#ifndef Q4_EMU
#define Q4_KA(T) (const __attribute__((address_space(4))) T*)__builtin_amdgcn_kernarg_segment_ptr()

extern "C" __global__ __launch_bounds__(256) void vj_q4_out_hc_down_m1_q8(const OutArHcDownKA) {
    out_ar_hc_down_impl<false>(Q4_KA(OutArHcDownKA));
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_out_ar_hc_down_m1_q8(const OutArHcDownKA) {
    out_ar_hc_down_impl<true>(Q4_KA(OutArHcDownKA));
}
extern "C" __global__ __launch_bounds__(256, 6) void vj_q4_moe_dn_hc_down_m1_q5k_q8(const MoeDnArHcDownKA) {
    moe_dn_ar_hc_down_impl<kWFmtQ5K, false>(Q4_KA(MoeDnArHcDownKA));
}
extern "C" __global__ __launch_bounds__(256, 6) void vj_q4_moe_dn_ar_hc_down_m1_q5k_q8(const MoeDnArHcDownKA) {
    moe_dn_ar_hc_down_impl<kWFmtQ5K, true>(Q4_KA(MoeDnArHcDownKA));
}
extern "C" __global__ __launch_bounds__(256, 6) void vj_q4_moe_dn_hc_down_m1_q6k_q8(const MoeDnArHcDownKA) {
    moe_dn_ar_hc_down_impl<kWFmtQ6K, false>(Q4_KA(MoeDnArHcDownKA));
}
extern "C" __global__ __launch_bounds__(256, 6) void vj_q4_moe_dn_ar_hc_down_m1_q6k_q8(const MoeDnArHcDownKA) {
    moe_dn_ar_hc_down_impl<kWFmtQ6K, true>(Q4_KA(MoeDnArHcDownKA));
}
#endif

}  // namespace vegajet::q4
