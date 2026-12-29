// SPDX-License-Identifier: AGPL-3.0-only
// Interleave M tiles within each block of eight outputs to keep Q8 weights in L2.
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
#include "ops/kernels/vj_m5n_gdp_stage.hiph"
using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;
extern "C" __global__ __launch_bounds__(256, 4)
    __attribute__((amdgpu_num_vgpr(48))) void vj_m5n_grid(const GemvSetFastKA) {
    constexpr unsigned WIDTH = M5N_GRID_M, RB = 8;
    static_assert(WIDTH == 8 || WIDTH == 6);
#ifdef M5N_GRID_FIXED
    constexpr bool fixed = true;
#else
    constexpr bool fixed = false;
#endif
    const auto* a = (const __attribute__((address_space(4))) GemvSetFastKA*)__builtin_amdgcn_kernarg_segment_ptr();
    __shared__ union {
        SetLds<WIDTH> act;
        float4 router[8 * 64];
        struct {
            float ab[4], gs[16];
        } gate;
    } L;
    unsigned b = blockIdx.x;

    if (b < a->gate_wgs) {
        GdpKA gate = *(const GdpKA*)&a->gdp;
        unsigned h = b % gate.nh, first = b / gate.nh * 4u;
        if (first >= a->m) return;
        gate.m = min(4u, a->m - first);
        gate.x += uint64_t(first) * gate.x_stride * 4;
        gate.rec += uint64_t(first) * gate.nh * 16;
        return vjm5ngdp::gate_rows_wg(gate, h, L.gate.ab, L.gate.gs);
    }
    b -= a->gate_wgs;
    if (b < a->router_wgs) {
        FmvKA router = *(const FmvKA*)&a->router;
        unsigned first = (b / 128) * RB;
        router.x += first * 3072;
        router.y += first * 512;
        return router_wide_wg<RB>(router, b % 128, min(unsigned(RB), a->m - first), L.router);
    }
    unsigned i = 0, base = a->gate_wgs + a->router_wgs;
    while (i + 1 < a->nseg && blockIdx.x >= a->seg[i].wg_end)
        base = a->seg[i++].wg_end;
    FastSeg g = *(const FastSeg*)&a->seg[i];
    unsigned groups = (a->m + WIDTH - 1) / WIDTH;
    unsigned order = blockIdx.x - base;

    unsigned n = order / groups, first = order % groups * WIDTH;
    unsigned m = min(a->m - first, unsigned(WIDTH));
    g.xq += first * (g.xd ? g.cols : g.cols + g.cols / 8);
    if (g.xd) g.xd += first * (g.cols / 32);
    g.y += first * g.y_stride;
    g.flags = 0;
    seg_wg<WIDTH, 4, true, fixed>(g, n, 2, m, L.act);
}
