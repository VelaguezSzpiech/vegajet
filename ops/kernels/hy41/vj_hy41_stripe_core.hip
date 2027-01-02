// SPDX-License-Identifier: AGPL-3.0-only
// This card's part of a striped sparse attention (core/hy41_stripe_core.hpp). Compile with -ffp-contract=off.
#include "ops/kernels/hy41/vj_hy41_core_tile.hiph"
#include "core/hy41_stripe_core.hpp"
namespace {
__device__ __forceinline__ void post4(uint64_t dst, uint32_t x, uint32_t y, uint32_t z, uint32_t c) {
#ifdef HY41_EMU
    uint32_t* p = reinterpret_cast<uint32_t*>(dst); p[0] = x; p[1] = y; p[2] = z; p[3] = c;
#else
    typedef uint32_t U4 __attribute__((ext_vector_type(4)));
    const U4 v = {x, y, z, c};
    asm volatile("global_store_dwordx4 %0, %1, off glc slc" : : "v"(dst), "v"(v) : "memory");
#endif
}
}  // namespace
extern "C" __global__ __launch_bounds__(256, 1) __attribute__((amdgpu_num_vgpr(48))) void vj_hy41_stripe_core(StripeCoreKA a) {
    __shared__ Four four[4 * kKvRow];
    const uint32_t g = blockIdx.x, c = g % kStripeChunks, row = g / kStripeChunks;
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), h = c * kBesideHeads + wave;
    const auto sel = gp<const uint32_t>(a.s.sel);
    const uint32_t pools = q8s::uniform(sel[kTopPools]), tail = q8s::uniform(sel[kTopPools + 1u]);
    const bool bad = pools > kTopPools || tail > 1u || tail > pools || (a.s.scan_status && q8s::uniform(*gp<const uint32_t>(a.s.scan_status)));
    if (bad && threadIdx.x == 0u) __atomic_store_n(gp<uint32_t>(a.s.status), 111u, __ATOMIC_RELAXED);
    // Even a failed part is sent: the peers wait for its cells.
    const uint32_t n = bad ? 0u : 4u * pools - tail * (3u - a.s.pos % 4u), blocks = (n + 15u) / 16u;
    const uint32_t sub = blocks > kStripeRows ? (blocks + kStripeRows - 1u) / kStripeRows : 1u, rows = blocks ? (blocks + sub - 1u) / sub : 1u;
    if (row >= rows) return;
    const uint32_t from = row * sub, to = from + sub < blocks ? from + sub : blocks;
    const auto qh = gp<const float>(a.s.qh) + uint64_t(h) * kKvRow + lane;
    float s[8], m = -__builtin_inff(), z = 0.f;
    UN for (uint32_t d = 0; d < 8u; ++d) s[d] = 0.f;
#pragma nounroll
    for (uint32_t k = from; k < to; ++k) {
        const uint32_t start = k * 16u + wave * 4u;
        if (k != from) __syncthreads();
        uint32_t p = q8s::uniform(sel[start < n ? start / 4u : 0u]);
        if (p >= a.s.tiles || attn::pool_at(p, a.s.card) > a.s.pos / kPool) {      // never follow it; the step ends on the status
            if (lane == 0u) __atomic_store_n(gp<uint32_t>(a.s.status), 111u, __ATOMIC_RELAXED);
            p = 0u;
        }
        const uint64_t base = a.s.cache + uint64_t(p) * (kKvRow * kPool * 2u);
        UN for (uint32_t e = 0; e < 9u; e += 3u) {                  // three lines at a time keeps the kernel within 48 registers
            UN for (uint32_t d = e; d < e + 3u; ++d) four[wave * kKvRow + d * 64u + lane] = gp<const Four>(base)[d * 64u + lane];
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
        core_tile(four, qh, lane, k * 16u + (lane & 15u) < n, s, m, z);
    }
    float* const buf = reinterpret_cast<float*>(four) + wave * kBesideStride;
    if (rows > 1u) {
        const auto part = gp<float>(a.tmp) + uint64_t(h * kStripeRows) * kBesideStride, o = part + row * kBesideStride;
        UN for (uint32_t d = 0; d < 8u; ++d) o[d * 64u + lane] = s[d];
        if (lane < 2u) o[512u + lane] = lane ? z : m;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __syncthreads();
        uint32_t* word = reinterpret_cast<uint32_t*>(four);
        const auto done = gp<uint32_t>(a.done) + c;
        if (threadIdx.x == 0u) word[0] = __atomic_fetch_add(done, 1u, __ATOMIC_RELAXED);
        __syncthreads();
        if (q8s::first_lane(word[0]) != rows - 1u) return;     // the same word for every wave: all leave or all stay
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (threadIdx.x == 0u) *done = 0u;
        float mt = -__builtin_inff(), zt = 0.f;
        if (lane < rows) { mt = part[lane * kBesideStride + 512u]; zt = part[lane * kBesideStride + 513u]; }
        m = wmax(mt);
        const float f = simd::expf1(mt - m);
        z = wsum(zt * f);
        UN for (uint32_t d = 0; d < 8u; ++d) s[d] = 0.f;
#pragma nounroll
        for (uint32_t r = 0; r < rows; ++r) {
            const float w = lane_of(f, r);
            const auto q = part + r * kBesideStride + lane;
            UN for (uint32_t d = 0; d < 8u; ++d) s[d] = fmaf(w, q[d * 64u], s[d]);
        }
    }
    __syncthreads();                                              // word and four are free from here on
    UN for (uint32_t d = 0; d < 8u; ++d) buf[2u + d * 64u + lane] = s[d];
    if (lane == 0u) { buf[0] = m; buf[1] = z; buf[514] = buf[515] = 0.f; }
    __syncthreads();
    const uint64_t dst = a.s.dst[h / stripe::kHeads] + 16ull * ((h % stripe::kHeads) * stripe::kPerHead + lane);
#pragma nounroll
    for (uint32_t i = 0; i < 3u; ++i) if (i * 64u + lane < stripe::kPerHead) {
        const uint32_t t = i * 64u + lane, x = __builtin_bit_cast(uint32_t, buf[3u * t]), y = __builtin_bit_cast(uint32_t, buf[3u * t + 1u]), w = __builtin_bit_cast(uint32_t, buf[3u * t + 2u]);
        post4(dst + i * 1024ull, x, y, w, cell_check(x, y, w, a.s.tag));
    }
}
