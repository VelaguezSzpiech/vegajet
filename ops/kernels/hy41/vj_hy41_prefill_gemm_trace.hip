// SPDX-License-Identifier: AGPL-3.0-only
// Wave-level diagnostic trace for the base Q8 dense product kernels (vj_hy41_pre_gemm_q8 & vj_hy41_pre_gemm_q8_multi).
// Keeps the exact base inner Q8 MAC loop and join unchanged; lane 0 records 64 bytes per wave:
//   t0_rt (start), t1_rt (end of MAC loop), t2_rt (end of partial-sum store, vmcnt(0)),
//   t3_rt (start of join, 0 if non-joining), t4_rt (end of join + y store, 0 if non-joining),
//   t0_clk / t_end_clk (s_memtime shader clock), hw_id (HW_REG_HW_ID: SE/SH/CU/SIMD/wave), meta (joined|grp|bx|part).
#include "vj_hy41_prefill_gemm.hip"

struct VjHy41WaveTraceRec {
    uint64_t t0_rt;
    uint64_t t1_rt;
    uint64_t t2_rt;
    uint64_t t3_rt;
    uint64_t t4_rt;
    uint64_t t0_clk;
    uint64_t t_end_clk;
    uint32_t hw_id;
    uint32_t meta;
};
static_assert(sizeof(VjHy41WaveTraceRec) == 64u, "64B cache-line wave trace record");

struct VjHy41GemmTraceArgs {
    VjHy41GemmArgs g;
    uint64_t trace;
    uint32_t grid_x;
    uint32_t read_hwid;
};

struct VjHy41GemmMultiTraceArgs {
    VjHy41GemmMultiArgs m;
    uint64_t trace;
    uint32_t grid_x;
    uint32_t read_hwid;
};

#ifndef VJ_EMU
VJ_FI uint64_t vj_trace_rt() {
    uint64_t t;
    __asm__ volatile("s_memrealtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(t) :: "memory");
    return t;
}
VJ_FI uint64_t vj_trace_clk() {
    uint64_t t;
    __asm__ volatile("s_memtime %0\n\ts_waitcnt lgkmcnt(0)" : "=s"(t) :: "memory");
    return t;
}
VJ_FI uint32_t vj_trace_hwid() {
    uint32_t id;
    __asm__ volatile("s_getreg_b32 %0, hwreg(HW_REG_HW_ID)" : "=s"(id));
    return id;
}

VJ_FI void vj_gemm_q8_trace_body(const VjHy41GemmArgs& a, uint32_t bx_local, uint32_t bx_global, uint64_t trace_base, uint32_t grid_x, uint32_t read_hwid) {
    const uint32_t wave_idx = blockIdx.y * grid_x + bx_global;
    const uint64_t rec = trace_base + (uint64_t)wave_idx * 64ull;
    const uint32_t grp = blockIdx.y / a.chunks;
    const uint32_t part = blockIdx.y % a.chunks;
    const uint32_t meta_base = ((grp & 0x7ffu) << 20) | ((bx_global & 0x3ffu) << 10) | (part & 0x3ffu);
    if (threadIdx.x == 0u) {
        const uint64_t t0_rt = vj_trace_rt();
        const uint64_t t0_clk = vj_trace_clk();
        const uint32_t hwid = read_hwid ? vj_trace_hwid() : 0u;
        vj_st<uint64_t>(rec + 0ull, t0_rt);
        vj_st<uint64_t>(rec + 40ull, t0_clk);
        vj_st<uint32_t>(rec + 56ull, hwid);
        vj_st<uint32_t>(rec + 60ull, meta_base);
    }

    // Exact base Q8 MAC loop (separated from scratch store so we can stamp t1_rt right between them)
    const uint32_t row = bx_local * 64u + threadIdx.x;
    const uint32_t c0 = part * a.chunk;
    const uint32_t c1 = c0 + a.chunk < a.cols ? c0 + a.chunk : a.cols;
    const uint64_t w = a.w + (uint64_t)(grp % a.mats * a.rows + row) * a.stride;
    uint64_t x = a.x + ((uint64_t)grp * a.x_cols + c0) * 128ull;
    float acc[32];
#pragma unroll
    for (int t = 0; t < 32; ++t) acc[t] = 0.f;
#pragma nounroll
    for (uint32_t c = c0; c < c1; c += 64u, x += 64u * 128ull) {
        const VjScalarPtr xp = (VjScalarPtr)x;
        VjU4 q[4];
        const uint32_t sc = vj_ld<uint32_t>(w + a.cols + c / 16u);
#pragma unroll
        for (int i = 0; i < 4; ++i) q[i] = vj_ld<VjU4>(w + c + 16u * i);
#pragma unroll
        for (int k = 0; k < 64; k += 4) {
            const float s = vj_h2f(sc >> (k < 32 ? 0 : 16));
            const uint32_t v = q[k >> 4][(k >> 2) & 3];
            vj_mac32(acc, vj_i8<0>(v) * s, xp + 2 * k);
            vj_mac32(acc, vj_i8<1>(v) * s, xp + 2 * k + 2);
            vj_mac32(acc, vj_i8<2>(v) * s, xp + 2 * k + 4);
            vj_mac32(acc, vj_i8<3>(v) * s, xp + 2 * k + 6);
        }
    }
    __builtin_amdgcn_sched_barrier(0);
    if (threadIdx.x == 0u) vj_st<uint64_t>(rec + 8ull, vj_trace_rt());

    // Exact base partial-sum store to scratch
    const uint64_t o = vj_part(a, row, grp, part);
#pragma unroll
    for (int t = 0; t < 32; t += 4) vj_st<VjF4>(o + 4 * t, VjF4{acc[t], acc[t + 1], acc[t + 2], acc[t + 3]});
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();
    if (threadIdx.x == 0u) vj_st<uint64_t>(rec + 16ull, vj_trace_rt());

    // Exact base atomic counter + last-to-arrive join
    uint32_t n = 0;
    auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + (grp * (a.rows >> 6) + bx_local);
    if (threadIdx.x == 0u) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n);
    if (n != a.chunks) {
        if (threadIdx.x == 0u) {
            vj_st<uint64_t>(rec + 24ull, 0ull);
            vj_st<uint64_t>(rec + 32ull, 0ull);
            vj_st<uint64_t>(rec + 48ull, vj_trace_clk());
        }
        return;
    }
    if (threadIdx.x == 0u) {
        vj_st<uint64_t>(rec + 24ull, vj_trace_rt());
        vj_st<uint32_t>(rec + 60ull, meta_base | 0x80000000u);
    }
    vj_gemm_join_bx(a, bx_local);
    if (threadIdx.x == 0u) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    __asm__ volatile("s_waitcnt vmcnt(0)" ::: "memory");
    if (threadIdx.x == 0u) {
        vj_st<uint64_t>(rec + 32ull, vj_trace_rt());
        vj_st<uint64_t>(rec + 48ull, vj_trace_clk());
    }
}

extern "C" __global__ VJ_WAVE void vj_hy41_pre_gemm_q8_trace(VjHy41GemmTraceArgs a) {
    vj_gemm_q8_trace_body(a.g, blockIdx.x, blockIdx.x, a.trace, a.grid_x, a.read_hwid);
}

extern "C" __global__ VJ_WAVE void vj_hy41_pre_gemm_q8_multi_trace(VjHy41GemmMultiTraceArgs a) {
    uint32_t bx_local = 0;
    const VjHy41GemmArgs g = vj_gemm_multi_sub(a.m, bx_local);
    vj_gemm_q8_trace_body(g, bx_local, blockIdx.x, a.trace, a.grid_x, a.read_hwid);
}
#endif
