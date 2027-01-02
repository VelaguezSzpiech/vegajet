// SPDX-License-Identifier: AGPL-3.0-only
// q8s sub-tile Stage A kernel: same records, activation, per-row arithmetic and reduction order
// as vj_hy41_q8s_in8 (8 record parts of 6 records), but a workgroup owns a 32-row half of the
// 64-row tile. Small q_a+kv_a(+index_k) shapes thus get twice the workgroups (window 25 -> 50,
// sparse 27 -> 54) across the 60 CUs. Weights stay in the unchanged q8s layout; lanes 0..31 of
// each 64-lane wave compute, lanes 32..63 only take the barrier. Compile with -ffp-contract=off.
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "ops/kernels/hy41/vj_hy41_q8s_attn_abi.hpp"

namespace {
using namespace vegajet::hy41;

__device__ __forceinline__ uint4 load_q_row(uint64_t w, uint32_t p, uint32_t row) {
    uint4 v;
    __builtin_memcpy(&v, simd::gp<const uint8_t>(w) + (row << 4) + (256u + p * 1024u), 16);
    return v;
}
__device__ __forceinline__ uint32_t load_s_row(uint64_t w, uint32_t row) {
    uint32_t v;
    __builtin_memcpy(&v, simd::gp<const uint8_t>(w) + (row << 2), 4);
    return v;
}
__device__ __forceinline__ q8s::Rec load_rec_row(uint64_t w, uint32_t row) {
    q8s::Rec r;
    r.s = load_s_row(w, row);
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) r.q[p] = load_q_row(w, p, row);
    return r;
}
__device__ __forceinline__ void refill_row(q8s::Rec& r, uint64_t w, uint32_t p, uint32_t row) {
    if (p < 4u) r.q[p] = load_q_row(w, p, row);
    else r.s = load_s_row(w, row);
}
// Same body and sum order as q8s::rows64, row = (half*32 + lane) inside the 64-row tile.
__device__ __forceinline__ float rows64_sub(uint64_t w, uint64_t x, uint32_t n, uint32_t row) {
    if (n == 0u) return 0.f;
    q8s::C<float> xp = q8s::cp(x);
    q8s::X32 xs = q8s::load_x32(xp);
    __builtin_amdgcn_sched_barrier(0);
    q8s::Rec a = load_rec_row(w, row), b = load_rec_row(w + kQ8sRec, row);
    __builtin_amdgcn_sched_barrier(0);
    float v = 0.f;
#pragma nounroll
    for (; n >= 4u; n -= 2u) {
        v = q8s::record(a, xs, xp, true, v, [&](uint32_t p) { refill_row(a, w + 2u * kQ8sRec, p, row); });
        v = q8s::record(b, xs, xp + 64, true, v, [&](uint32_t p) { refill_row(b, w + 3u * kQ8sRec, p, row); });
        w += 2u * kQ8sRec;
        xp += 128;
    }
    if (n == 3u) {
        v = q8s::record(a, xs, xp, true, v, [&](uint32_t p) { refill_row(a, w + 2u * kQ8sRec, p, row); });
        v = q8s::record(b, xs, xp + 64, true, v, [](uint32_t) {});
        return q8s::record(a, xs, xp + 128, false, v, [](uint32_t) {});
    }
    v = q8s::record(a, xs, xp, true, v, [](uint32_t) {});
    return q8s::record(b, xs, xp + 64, false, v, [](uint32_t) {});
}

// grid = 2 * sum(wg_end); block = 512 (8 waves). Q8sInKA wg_end[] stay in 64-row tile units.
__device__ __forceinline__ void q8s_in_sub8_impl(const Q8sInKA& a) {
    const uint32_t g = q8s::uniform(blockIdx.x);
    const uint32_t T = g >> 1, half = g & 1u;
    const uint32_t seg = (T >= a.wg_end[0] ? 1u : 0u) + (T >= a.wg_end[1] ? 1u : 0u) + (T >= a.wg_end[2] ? 1u : 0u);
    if (seg >= a.nseg || T >= a.wg_end[seg]) return;
    const uint32_t t = T - (seg == 0u ? 0u : a.wg_end[seg - 1u]);
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t wave = q8s::uniform(threadIdx.x >> 6);
    constexpr uint32_t WAVES = 8u, NREC = 6u;                 // 48 records / 8 = 6
    const uint32_t first = wave * NREC;
    const uint64_t w = a.w[seg] + (uint64_t(t) * 48u + first) * kQ8sRec;
    const uint64_t x = a.x + uint64_t(first * 64u) * 4u;
    __shared__ float part[WAVES * 32u];
    if (lane < 32u) part[wave * 32u + lane] = rows64_sub(w, x, NREC, half * 32u + lane);
    __syncthreads();
    if (wave != 0u || lane >= 32u) return;
    float s = part[lane];
#pragma unroll
    for (uint32_t j = 1u; j < WAVES; ++j) s += part[j * 32u + lane];
    simd::gp<float>(a.y[seg])[t * 64u + half * 32u + lane] = s;
}
}  // namespace

extern "C" __global__ __launch_bounds__(512, 1) __attribute__((amdgpu_num_vgpr(48)))
void vj_hy41_q8s_in_sub8(Q8sInKA a) { q8s_in_sub8_impl(a); }
