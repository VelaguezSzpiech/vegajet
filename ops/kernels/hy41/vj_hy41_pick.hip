// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, balanced split: gather of [router logits | u] over the three cards and the choice of the 16 experts in one group of 256.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#ifdef HY41_EMU
#include "tests/hy41_emu_amd.hpp"
#endif
#include "core/hy41_ffn_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
#include "ops/kernels/hy41/vj_hy41_choice.hiph"
using namespace vegajet::hy41;

extern "C" __global__ __launch_bounds__(kPickThreads) void vj_hy41_pick(const PickKA a) {
    __shared__ float lds[1104];
    __shared__ uint32_t failed;
    const uint32_t t = threadIdx.x, me = a.card;
    const bool peers = a.tx[0] != 0u;
    // A failed step still runs to its end, and the expert launches behind this one follow the slots: leave experts 0..15 of THIS layer with weight 0,
    // never the zeros of a fresh buffer or the addresses of a layer with another stride.
    const auto leave = [&] {
        if (t >= kTopK) return;
        tp<uint32_t>(a.ids)[t] = t;
        tp<float>(a.w)[t] = 0.0f;
        if (!a.slots) return;
        auto* o = tp<ExpertSlot>(a.slots) + t;
        o->gate = a.gate + uint64_t(t) * a.gate_stride;
        o->up = a.up + uint64_t(t) * a.up_stride;
        o->down = a.down + uint64_t(t) * a.down_stride;
        o->inter = kInterShare;
        o->weight = 0.0f;
    };
    const auto values = [&](uint32_t p) { return uint32_t(a.router_count[p]) + a.u_count[p]; };
    const auto take_value = [&](uint32_t p, uint32_t i, float v) {      // value i of the message of card p
        const uint32_t n = a.router_count[p];
        if (i < n) lds[512u + a.router_begin[p] + i] = v;
        else if (i < values(p)) tp<float>(a.u)[a.u_begin[p] + i - n] = v;
    };
    if (!peers) {                                // everything is here
        const auto* m = tp<const float>(a.mine);
        for (uint32_t i = t; i < values(me); i += kPickThreads) take_value(me, i, m[i]);
        if (t == 0u) failed = 0u;
    } else {
        float v[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) if (t * 3u + i < values(me)) v[i] = tp<const float>(a.mine)[t * 3u + i];
        if (t * 3u < values(me)) {
            const U4 c = make_cell(v[0], v[1], v[2], a.tag);
            put_cell(a.tx[0] + t * 16ull, c), put_cell(a.tx[1] + t * 16ull, c);
        }
        if (t == 0u) failed = a.status ? *tp<const volatile uint32_t>(a.status) : 0u;
        __syncthreads();
        if (failed) { leave(); return; }
        __syncthreads();
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) take_value(me, t * 3u + i, v[i]);
        const uint32_t p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
        const bool h0 = t * 3u < values(p0), h1 = t * 3u < values(p1);
        if (h0 || h1) {                          // the shares differ by a few rows: a lane without a cell of one peer reads the other's twice
            const uint64_t r0 = (h0 ? a.rx[0] : a.rx[1]) + t * 16ull, r1 = (h1 ? a.rx[1] : a.rx[0]) + t * 16ull;
            U4 c0, c1;
            if (!take_cells(r0, r1, a.tag, c0, c1)) failed = 1u;
            const uint32_t b0[3] = {c0.x, c0.y, c0.z}, b1[3] = {c1.x, c1.y, c1.z};
#pragma unroll
            for (uint32_t i = 0; i < 3u; ++i) {
                if (h0) take_value(p0, t * 3u + i, cell_float(b0[i]));
                if (h1) take_value(p1, t * 3u + i, cell_float(b1[i]));
            }
        }
    }
    __syncthreads();
    if (failed) { leave(); if (t == 0u && a.status) *tp<uint32_t>(a.status) = 1u; return; }
    if (t >= 64u) return;
    choose16(t, lds, [&](uint32_t e) { return lds[512u + e]; }, a);
}
