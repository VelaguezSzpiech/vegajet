// SPDX-License-Identifier: AGPL-3.0-only
// Gather of the balanced split (core/hy41_layout.hpp, GatherKA): every card has computed some rows of a vector, all cards get all of them.
// Plain reference; fused kernels push from the producer (sent = 1) and take the cells in the consumer.
#ifdef HY41_EMU
#include "tests/hy41_emu.hpp"
#define GP(T, v) reinterpret_cast<T*>(v)
using U4 = uint4;

#else
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_global_ptr.hiph"
#define GP(T, v) VJ_GLOBAL_PTR(T, v)
typedef uint32_t U4 __attribute__((ext_vector_type(4)));
#endif
#include "core/hy41_layout.hpp"

using namespace vegajet::hy41;
// One group of 1024 per token row (grid 1 x M): pushes the own share, takes the shares of the others, writes the full vectors.
extern "C" __global__ __launch_bounds__(1024) void vj_hy41_gather(const GatherKA a) {
    __shared__ uint32_t failed;
    const uint32_t t = threadIdx.x, m = blockIdx.y, me = a.ex.card, tag = a.ex.tag;
    if (t == 0u) failed = a.ex.status ? *GP(volatile uint32_t, a.ex.status) : 0u;
    __syncthreads();
    if (failed) return;
    uint32_t n[kCards];
#pragma unroll
    for (uint32_t p = 0; p < kCards; ++p) { n[p] = 0u; for (uint32_t s = 0; s < a.n_segs; ++s) n[p] += a.seg[s].count[p]; }
    const float* mine = GP(const float, a.mine) + uint64_t(m) * a.mine_stride;
    const auto put = [&](uint32_t p, uint32_t i, float v) {      // value i of the message of card p
        for (uint32_t s = 0; s < a.n_segs; ++s) {
            const GatherSeg& g = a.seg[s];
            if (i < g.count[p]) { GP(float, g.y)[uint64_t(m) * g.stride + g.begin[p] + i] = v; return; }
            i -= g.count[p];
        }
    };
    for (uint32_t c = t; c * 3u < n[me]; c += 1024u) {
        float v[3];
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) { v[i] = c * 3u + i < n[me] ? mine[c * 3u + i] : 0.0f; put(me, c * 3u + i, v[i]); }
        U4 cell; cell.x = __builtin_bit_cast(uint32_t, v[0]); cell.y = __builtin_bit_cast(uint32_t, v[1]); cell.z = __builtin_bit_cast(uint32_t, v[2]); cell.w = cell_check(cell.x, cell.y, cell.z, tag);
        for (uint32_t p = 0; p < kCards; ++p) if (a.ex.tx[p] && !a.sent) {
            const uint64_t to = a.ex.tx[p] + (uint64_t(m) * a.cells + c) * 16ull;
#ifdef HY41_EMU
            *GP(U4, to) = cell;
#else
            asm volatile("global_store_dwordx4 %0, %1, off glc slc" : : "v"(to), "v"(cell) : "memory");
#endif
        }
    }
    uint32_t bad = 0u;
#ifndef HY41_EMU
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
#endif
    for (uint32_t p = 0; p < kCards; ++p) if (a.ex.rx[p]) for (uint32_t c = t; c * 3u < n[p] && !bad; c += 1024u) {
        const uint64_t from = a.ex.rx[p] + (uint64_t(m) * a.cells + c) * 16ull;
        U4 u;
        for (;;) {
#ifdef HY41_EMU
            u = *GP(U4, from);
            if (u.w != cell_check(u.x, u.y, u.z, tag)) bad = 1u;
            break;
#else
            asm volatile("global_load_dwordx4 %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)" : "=&v"(u) : "v"(from) : "memory");
            if (u.w == cell_check(u.x, u.y, u.z, tag)) break;
            if (__builtin_amdgcn_s_memrealtime() - start > 5000000ull) { bad = 1u; break; }   // 0.2 s at 25 MHz
#endif
        }
        if (bad) break;
        const uint32_t b[3] = {u.x, u.y, u.z};
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) if (c * 3u + i < n[p]) put(p, c * 3u + i, __builtin_bit_cast(float, b[i]));
    }
    if (bad) *GP(uint32_t, a.ex.status) = 1u;
}
