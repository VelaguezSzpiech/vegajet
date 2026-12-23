// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_head_rescore -- Stage 2 of the two-stage lossless 2-bit screening LM head
// (VJ_DS41_HEAD_Q2_SCREEN=1, opt-in default OFF).
//
// Re-scores ONLY the top-256 candidate rows emitted per position by
// ops/kernels/vj_ds41_head_q2.hip::vj_ds41_head_q2_screen (~0.2% of the 129,280 vocab), using the
// exact full-precision VJ_Q4_DOT8 / FP16 output.weight head math (RmsF32 -> canonical Q8_1 in LDS ->
// XOR-8 v_dot4 nibble dot -> fmaf FP16 scale), then runs the 8-byte BAR0 tropical argmax
// (s_waitcnt vmcnt(0); __threadfence_system(); before the UC flag publish). M = 1..6 positions are
// processed sequentially in one launch; the grid is 32 work-groups of 256 threads (one half-wave per
// candidate row, 8 half-waves/group), <= 40 VGPR / 6-wave, 0 spills, < 24,576 B .text, lds_dword = 0.
#pragma once

#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>

#if !defined(__HIP__) && !defined(__HIPCC__)
#ifndef VJ_DS41_HEAD_CPU_EMU
#define VJ_DS41_HEAD_CPU_EMU 1
#endif
#endif
#define VJ_DS41_HEAD_NO_KERNEL 1
#include "ops/kernels/vj_ds41_head.hip"
#include "ops/kernels/vj_ds41_spec_abi.hpp"

#if defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "ops/kernels/vj_vm_ar.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#define VJ_HR_CPU 0
#else
#define VJ_HR_CPU 1
#endif

namespace vjds41headrescore {

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kGridWgs = 32u;      // 32 WGs x 8 half-waves = 256 candidate rows
constexpr uint32_t kCand = 256u;
constexpr uint32_t kMaxM = 6u;
constexpr uint32_t kMaxBlocks = 160u;   // dim <= 5120
constexpr uint64_t kTimeoutTicks = 200000000ull;

#if VJ_HR_CPU
// Offline CPU replay of the exact VJ_Q4_DOT8 / FP16 head row (shared with test_ds41_head_q2_screen_cpu).
inline void head_rescore_cpu_activation(const vjds41spec::HeadArgs& a, int8_t* q, float* xd) {
    vjds41head::head_cpu_activation(a, q, xd);
}
inline float head_rescore_cpu_row(const vjds41spec::HeadArgs& a, const int8_t* q, const float* xd, uint32_t row) {
    return vjds41head::head_cpu_row(a, q, xd, row);
}
#else
using SRD = __amdgpu_buffer_rsrc_t;
using GPF = float __attribute__((address_space(1)))*;
using GPU = uint32_t __attribute__((address_space(1)))*;
using GPCU = const uint32_t __attribute__((address_space(1)))*;
using GPCF = const float __attribute__((address_space(1)))*;

VJ_HEAD_DEV uint32_t umul24s(uint32_t a, uint32_t b) { return __umul24(a, b); }

// Inlined one-slot glc grid barrier (same protocol as vj_ds41_head's head_grid_barrier, kept inline so
// the per-position candidate BAR0 publish/wait does not force scalar-arg spills around a call).
VJ_HEAD_DEV void rescore_grid_barrier(uint64_t bar_va, uint32_t nwg, uint32_t sense, uint64_t status_va) {
    GPU bar = reinterpret_cast<GPU>(bar_va);
    vegajet::bar0::drain_own_stores();
    __syncthreads();
    if (threadIdx.x == 0u) {
        __threadfence();
        const uint32_t arrived = atomicAdd(bar, 1u) + 1u;
        if (arrived == nwg) {
            atomicExch(bar, 0u);
            __threadfence();
            atomicExch(bar + 16u, sense);
        } else {
            const uint64_t t0 = vegajet::vmar::ar_clock();
            #pragma nounroll
            for (uint32_t spin = 0u;; ++spin) {
                const uint32_t cur = __builtin_nontemporal_load(bar + 16u);
                if (cur == sense) break;
                if ((vegajet::vmar::ar_clock() - t0) >= kTimeoutTicks ||
                    ((spin & 63u) == 63u && vjds41head::abort_requested(status_va))) {
                    vjds41head::note_timeout(status_va, vegajet::vmar::kSiteGridBarrier, 0u, sense, cur);
                    break;
                }
                __builtin_amdgcn_s_sleep(1);
            }
        }
    }
    __syncthreads();
}

VJ_HEAD_DEV void publish_pair_ep(const vjds41spec::HeadRescoreArgs& a, uint32_t ep, uint32_t m, float gv,
                                 uint32_t gi) {
    const uint32_t tp_n = a.tp_n, me = a.me;
    const uint64_t off = (static_cast<uint64_t>(me) * kMaxM + m) * 8ull;
    for (uint32_t c = 0u; c < tp_n; ++c) {
        const uint64_t dst = a.peer_pair[c] + off;
        vegajet::bar0::store_nt4(dst, vjds41head::as_u32(gv));
        vegajet::bar0::store_nt4(dst + 4ull, gi);
    }
#if defined(__HIP_DEVICE_COMPILE__)
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
#endif
    __threadfence_system();
    const uint64_t foff = (static_cast<uint64_t>(me) * kMaxM + m) * 4ull;
    for (uint32_t c = 0u; c < tp_n; ++c)
        vegajet::bar0::store_nt4(a.peer_flag[c] + foff, ep);
    vegajet::bar0::drain_own_stores();
}

VJ_HEAD_DEV void rescore_seed(float& v, uint32_t& i) {
    v = vjds41head::as_f32(0x7fc00000u);  // quiet NaN loses to every real logit and every real id < 0xffffffffu
    i = 0xffffffffu;
}

VJ_HEAD_DEV bool wait_and_fold_ep(const vjds41spec::HeadRescoreArgs& a, uint32_t ep, uint32_t m,
                                  float& gv, uint32_t& gi) {
    const uint32_t tp_n = a.tp_n, me = a.me;
    const uint64_t t0 = vegajet::vmar::ar_clock();
    const uint64_t foff = static_cast<uint64_t>(m) * 4ull;
    for (uint32_t c = 0u; c < tp_n; ++c) {
        const uint64_t fva = a.peer_flag[me] + (static_cast<uint64_t>(c) * kMaxM) * 4ull + foff;
        #pragma nounroll
        for (uint32_t spin = 0u;; ++spin) {
            const uint32_t fv = vegajet::bar0::load_nt4(fva);
            if (static_cast<int32_t>(fv - ep) >= 0) break;
            if ((vegajet::vmar::ar_clock() - t0) >= kTimeoutTicks ||
                ((spin & 63u) == 63u && vjds41head::abort_requested(a.status))) {
                vjds41head::note_timeout(a.status, vegajet::vmar::kSiteHeadPeer, c, ep, fv);
                return false;
            }
            __builtin_amdgcn_s_sleep(1);
        }
    }
    __threadfence_system();
    float bv;
    uint32_t bi;
    rescore_seed(bv, bi);
    for (uint32_t c = 0u; c < tp_n; ++c) {
        const uint64_t slot = a.peer_pair[me] + (static_cast<uint64_t>(c) * kMaxM + m) * 8ull;
        const uint32_t vb = vegajet::bar0::load_nt4(slot);
        const uint32_t ib = vegajet::bar0::load_nt4(slot + 4ull);
        vjds41head::head_merge(bv, bi, vjds41head::as_f32(vb), ib);
    }
    gv = bv;
    gi = bi;
    return true;
}

VJ_HEAD_DEV float rescore_row(SRD sw, SRD ssc, uint32_t wrow, uint32_t srow, uint32_t nb, uint32_t sub,
                              const uint4* xlo, const uint4* xhi, const float* xd, const int32_t* xsum8,
                              uint32_t local_row) {
    const uint32_t roff = umul24s(local_row, wrow);
    const uint32_t soff = umul24s(local_row, srow);
    float acc = 0.0f;
    #pragma unroll 1
    for (uint32_t b = sub; b < nb; b += 32u) {
        const uint4 w0 = vjds41head::ld128_stream(sw, roff + (b << 4));
        const uint32_t q0 = vjds41head::ld16_stream(ssc, soff + (b << 1));
        const int32_t d0 = vjds41head::w4_xor_dot_corr(w0, xlo[b], xhi[b], xsum8[b]);
        acc = fmaf(static_cast<float>(d0), vjds41head::h2f(q0) * xd[b], acc);
    }
    return vjds41head::warp32_sum(acc);
}

extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_head_rescore(const vjds41spec::HeadRescoreArgs a) {
    __shared__ uint4 s_xlo[kMaxBlocks];
    __shared__ uint4 s_xhi[kMaxBlocks];
    __shared__ float s_xd[kMaxBlocks];
    __shared__ int32_t s_xsum8[kMaxBlocks];
    __shared__ float s_bv[8];
    __shared__ uint32_t s_bi[8];

    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t m = blockIdx.y;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t dim = a.dim, nb = dim >> 5, rows = a.rows, row0 = a.row0, M = a.M;

    if (dim == 0u || (dim & 63u) != 0u || dim > 5120u || nb > kMaxBlocks || nwg == 0u || nwg > kGridWgs ||
        rows == 0u || M == 0u || M > kMaxM || m >= M || a.x == 0ull || a.w == 0ull || a.ws == 0ull ||
        a.cand == 0ull || a.bar == 0ull || a.part == 0ull || a.status == 0ull || a.tp_n == 0u || a.tp_n > 4u ||
        a.me >= a.tp_n) {
        if (tid == 0u && a.status) atomicOr(reinterpret_cast<GPU>(a.status), 1u);
        return;
    }
    if (a.tp_n > 1u) {
        for (uint32_t c = 0u; c < a.tp_n; ++c)
            if (a.peer_pair[c] == 0ull || a.peer_flag[c] == 0ull) {
                if (tid == 0u && a.status) atomicOr(reinterpret_cast<GPU>(a.status), 1u);
                return;
            }
    }

    const SRD sw = vjds41head::make_srd(a.w);
    const SRD ssc = vjds41head::make_srd(a.ws);
    const uint32_t wrow = dim >> 1, srow = nb << 1;
    const GPCF gp = a.gamma ? reinterpret_cast<GPCF>(a.gamma) : nullptr;
    const uint32_t lane64 = tid & 63u;

    // ---- activation: VM RmsF32(hidden[m], gamma) -> canonical Q8_1 staged in LDS ----
    const GPCF xp = reinterpret_cast<GPCF>(a.x + static_cast<uint64_t>(m) * static_cast<uint64_t>(dim) * 4ull);
    float ss = 0.0f;
    for (uint32_t c = lane64; c < dim; c += 64u) {
        const float xv = __builtin_nontemporal_load(xp + c);
        ss = fmaf(xv, xv, ss);
    }
    const float inv = rsqrtf(vjds41head::wave_sum64(ss) / static_cast<float>(dim) + a.eps);
    for (uint32_t b = hw; b < nb; b += 8u) {
        const uint32_t c = (b << 5) + sub;
        float v = 0.0f;
        if (c < dim) {
            const float xv = __builtin_nontemporal_load(xp + c);
            v = xv * inv;
            if (gp) v = v * gp[c];
        }
        const float mx = vjds41head::warp32_max(fabsf(v));
        const float d = mx * (1.0f / 127.0f);
        const float id = mx > 0.0f ? (127.0f / mx) : 0.0f;
        int32_t code = 0;
        if (c < dim) {
            code = __float2int_rn(v * id);
            code = code > 127 ? 127 : (code < -127 ? -127 : code);
        }
        const uint32_t b0 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(code)));
        const uint32_t b1 = __shfl_down(b0, 1, 32), b2 = __shfl_down(b0, 2, 32), b3 = __shfl_down(b0, 3, 32);
        if ((sub & 3u) == 0u) {
            const uint32_t packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
            uint32_t* base = reinterpret_cast<uint32_t*>(sub < 16u ? &s_xlo[b] : &s_xhi[b]);
            base[(sub & 15u) >> 2] = packed;
        }
        if (sub == 0u) s_xd[b] = d;
        int32_t sm = code;
        sm += __shfl_xor(sm, 16, 32); sm += __shfl_xor(sm, 8, 32);
        sm += __shfl_xor(sm, 4, 32);  sm += __shfl_xor(sm, 2, 32);
        sm += __shfl_xor(sm, 1, 32);
        if (sub == 0u) s_xsum8[b] = sm << 3;
    }
    __syncthreads();
    for (uint32_t b = tid; b < nb; b += kThreads) {
        s_xlo[b] = vjds41head::perm_x16_for_w4(s_xlo[b]);
        s_xhi[b] = vjds41head::perm_x16_for_w4(s_xhi[b]);
    }
    __syncthreads();

    // ---- re-score only this rank's owned candidates among the 256 global candidates ----
    float hv;
    uint32_t hi;
    rescore_seed(hv, hi);
    const uint32_t jstep = nwg << 3;
    #pragma unroll 1
    for (uint32_t j = (wg << 3) + hw; j < kCand; j += jstep) {
        const uint64_t cva = a.cand + (static_cast<uint64_t>(m) * kCand + j) * 8ull;
        const uint32_t id = __builtin_nontemporal_load(reinterpret_cast<GPCU>(cva + 4ull));
        const uint32_t local_row = id - row0;
        if (id >= row0 && local_row < rows) {
            const float score = rescore_row(sw, ssc, wrow, srow, nb, sub, s_xlo, s_xhi, s_xd, s_xsum8, local_row);
            vjds41head::head_merge(hv, hi, score, id);
        }
    }
    if (sub == 0u) { s_bv[hw] = hv; s_bi[hw] = hi; }
    __syncthreads();
    const uint64_t part_m = a.part + static_cast<uint64_t>(m) * static_cast<uint64_t>(nwg) * 8ull;
    if (tid == 0u) {
        float wv;
        uint32_t wi;
        rescore_seed(wv, wi);
        for (uint32_t k = 0u; k < 8u; ++k) vjds41head::head_merge(wv, wi, s_bv[k], s_bi[k]);
        GPF pv = reinterpret_cast<GPF>(part_m);
        GPU pi = reinterpret_cast<GPU>(part_m + static_cast<uint64_t>(nwg) * 4ull);
        pv[wg] = wv;
        pi[wg] = wi;
    }

    const uint64_t bar_m = a.bar + static_cast<uint64_t>(m) * 128ull;
    rescore_grid_barrier(bar_m, nwg, a.epoch, a.status);

    if (wg == 0u && tid == 0u) {
        const GPCF pv = reinterpret_cast<const GPCF>(part_m);
        const GPCU pi = reinterpret_cast<const GPCU>(part_m + static_cast<uint64_t>(nwg) * 4ull);
        float gv;
        uint32_t gi;
        rescore_seed(gv, gi);
        for (uint32_t i = 0u; i < nwg; ++i) {
            const float cv = __builtin_nontemporal_load(pv + i);
            const uint32_t ci = __builtin_nontemporal_load(pi + i);
            vjds41head::head_merge(gv, gi, cv, ci);
        }
        if (a.tp_n > 1u) {
            const float lv = gv;
            const uint32_t li = gi;
            publish_pair_ep(a, a.epoch, m, lv, li);
            if (!wait_and_fold_ep(a, a.epoch, m, gv, gi)) {
                if (a.status) atomicOr(reinterpret_cast<GPU>(a.status), 2u);
                return;
            }
        }
        if (a.out_pairs) {
            GPU op = reinterpret_cast<GPU>(a.out_pairs + static_cast<uint64_t>(m) * 8ull);
            op[0] = gi;
            op[1] = vjds41head::as_u32(gv);
        }
        if (m == 0u && a.out_next) {
            vegajet::bar0::store_nt4(a.out_next, gi);
            vegajet::bar0::store_nt4(a.out_next + 52ull, vjds41head::as_u32(gv));
            vegajet::bar0::drain_own_stores();
        }
    }
}
#endif  // !VJ_HR_CPU

}  // namespace vjds41headrescore
