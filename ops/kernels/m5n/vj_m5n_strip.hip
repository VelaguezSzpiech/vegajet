// SPDX-License-Identifier: AGPL-3.0-only
// Each lane owns ROWS by one outputs. The two Q8 planes are packed in K-major order.
// SPLIT_K partial rows, complete block ownership. Each scaled dot is a complete 32-element Q8 block.
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
#include "ops/kernels/vj_m5n_gdp_stage.hiph"
using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;
extern "C" __global__ __launch_bounds__(256, 5) __attribute__((amdgpu_num_vgpr(48))) void tile2d(const GemvSetFastKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetFastKA*)__builtin_amdgcn_kernarg_segment_ptr();
    __shared__ union {
        float4 router[8 * 64];
        struct {
            float ab[4], gs[16];
        } gate;
    } L;
    constexpr unsigned RB = 8;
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
    const auto& g = *(const FastSeg*)&a->seg[i];
    constexpr unsigned R = ROWS;
    const unsigned K = GENERIC ? g.cols : 3072u, nb = K / 32;
    const unsigned tid = threadIdx.x, l = tid & 63u, w = VJ_UNIFORM(tid >> 6);
    constexpr unsigned COLS = 1;
    const unsigned m = a->m;
    unsigned order = blockIdx.x - base;
    unsigned wave = order * 4 + w;
    unsigned groups = (m + R - 1) / R;
    unsigned nr = wave / groups, m0 = (wave % groups) * R;
    unsigned split = nr % SPLIT_K;
    nr /= SPLIT_K;
    const unsigned chunks = (nb + SPLIT_K - 1) / SPLIT_K;
    const unsigned start = split * chunks;

#ifdef M5N_INLINE_SCALES
    // Fixed activation stride lets all lanes issue uniform scalar reads.
    const unsigned n0 = nr * (64 * COLS);
    if (n0 >= g.rows) return;
    const unsigned from = min(m0, m - R);
    const unsigned qs = K + K / 8;
    auto wq = make_srd(g.wq, g.rows * K), wd = make_srd(g.wd, g.rows * K / 16);
    const auto* xq = g.xq + from * qs;
    float acc[COLS][R] = {};
    const unsigned low = (l & 31) * 16 + ((l & 32) * K);
    const unsigned ds_off = (l & 31) * 2 + ((l & 32) * K / 16);
    struct W {
        uint4 lo, hi;
        uint16_t d;
    };
    auto load = [&](unsigned u, unsigned j) {
        W b;
        const unsigned n = n0 + j * 64;
        b.lo = buf<uint4, 0>(wq, low, n * K + u * 1024);
        b.hi = buf<uint4, 0>(wq, low, n * K + u * 1024 + 512);
        b.d = buf<uint16_t, 0>(wd, ds_off, n * (K >> 4) + u * 64);
        return b;
    };
    auto dot = [&](W b, unsigned u, unsigned j) {
        uint4 xa[R], xb[R];
        float xs[R];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            const auto* x = (const uint4*)(xq + r * qs + u * 32);
            xa[r] = x[0];
            xb[r] = x[1];
            xs[r] = *(const float*)(xq + K + r * qs + u * 4);
        }
#if LOCK == 1
        VJ_SCHED_BARRIER();
#endif
        float dw = vegajet::m5n::fastm::half(b.d);
        int p[R];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            uint4 x = xa[r], l = b.lo;
            p[r] = dot4(l.w, x.w, dot4(l.z, x.z, dot4(l.y, x.y, dot4(l.x, x.x, 0))));
        }
#if LOCK == 2
        VJ_SCHED_BARRIER();
#endif
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            uint4 y = xb[r], h = b.hi;
            int v = dot4(h.w, y.w, dot4(h.z, y.z, dot4(h.y, y.y, dot4(h.x, y.x, p[r]))));
            acc[j][r] = fmaf(float(v), dw * xs[r], acc[j][r]);
        }
    };
#pragma unroll 1
    for (unsigned u = start; u < start + chunks; u++) {
#pragma unroll
        for (unsigned j = 0; j < COLS; j++)
            dot(load(u, j), u, j);
        VJ_SCHED_BARRIER();
    }
#pragma unroll
    for (unsigned r = 0; r < R; r++)
        if (from + r >= m0) {
#pragma unroll
            for (unsigned j = 0; j < COLS; j++)
                if (n0 + l + j * 64 < g.rows) {
                    if constexpr (SPLIT_K == 1)
                        g.y[(from + r) * g.y_stride + n0 + l + j * 64] = acc[j][r];
                    else
                        g.y_xd[(split * m + from + r) * g.rows + n0 + l + j * 64] = acc[j][r];
                }
        }
#else
    const unsigned n0 = nr * 64;
    if (n0 >= g.rows) return;
    const unsigned from = m >= R ? min(m0, m - R) : 0;
    const unsigned qs = g.xd ? K : K + K / 8;
    auto wq = make_srd(g.wq, g.rows * K), wd = make_srd(g.wd, g.rows * K / 16);
    const auto* xq = g.xq + from * qs;
    const auto* xd = g.xd ? g.xd + from * nb : (const float*)(xq + K);
    const unsigned ds = g.xd ? nb : qs / 4;

    float acc[COLS][R] = {};
    const bool hi32 = (l >= 32 && n0 + 32 < g.rows);
    const unsigned low = (l & 31) * 16 + (hi32 ? K * 32 : 0);
    const unsigned ds_off = (l & 31) * 2 + (hi32 ? K * 2 : 0);
    struct Weights {
        uint4 lo[1], hi[1];
        uint16_t d[1];
    };
    auto load = [&](unsigned u) {
        Weights b;
        b.lo[0] = buf<uint4, 0>(wq, low, n0 * K + u * 1024);
        b.hi[0] = buf<uint4, 0>(wq, low, n0 * K + u * 1024 + 512);
        b.d[0] = buf<uint16_t, 0>(wd, ds_off, n0 * (K >> 4) + u * 64);
        return b;
    };
    auto dot = [&](const Weights& b, unsigned u) {
        uint4 xa[R], xb[R];
        float xs[R];
#pragma unroll
        for (unsigned r = 0; r < R; r++) {
            const auto* x = (const uint4*)(xq + ((from + r < m) ? r : 0) * qs + u * 32);
            xa[r] = x[0];
            xb[r] = x[1];
            xs[r] = *(xd + ((from + r < m) ? r : 0) * ds + u);
        }
#pragma unroll
        for (unsigned j = 0; j < COLS; j++) {
            uint4 lo = b.lo[j], hi = b.hi[j];
            float dw = vegajet::m5n::fastm::half(b.d[j]);
#pragma unroll
            for (unsigned r = 0; r < R; r++) {
                uint4 a0 = xa[r], a1 = xb[r];
                float dx = xs[r];
                int p = dot4(lo.w, a0.w, dot4(lo.z, a0.z, dot4(lo.y, a0.y, dot4(lo.x, a0.x, 0))));
                int q = dot4(hi.w, a1.w, dot4(hi.z, a1.z, dot4(hi.y, a1.y, dot4(hi.x, a1.x, p))));
                float v = dw * dx;
                acc[j][r] = fmaf(float(q), v, acc[j][r]);
                if (r == 2) VJ_SCHED_BARRIER();
            }
        }
        VJ_SCHED_BARRIER();
    };
#pragma unroll 1
    for (unsigned u = start; u < min(start + chunks, nb); u++) {
        auto b0 = load(u);
        dot(b0, u);
    }
#pragma unroll
    for (unsigned r = 0; r < R; r++)
        if (from + r >= m0 && from + r < m && n0 + l < g.rows) {
#pragma unroll
            for (unsigned j = 0; j < COLS; j++)
                if constexpr (SPLIT_K == 1)
                    g.y[(from + r) * g.y_stride + n0 + l + j * 64] = acc[j][r];
                else
                    g.y_xd[(split * m + from + r) * g.rows + n0 + l + j * 64] = acc[j][r];
        }
#endif
}
extern "C" __global__ __launch_bounds__(256, 5)
    __attribute__((amdgpu_num_vgpr(48))) void collapse(const GemvSetFastKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetFastKA*)__builtin_amdgcn_kernarg_segment_ptr();
    constexpr unsigned RB = 8;
    unsigned b = blockIdx.x;
    unsigned i = 0, base = 0;
    while (i + 1 < a->nseg && b >= a->seg[i].y_q_cols)
        base = a->seg[i++].y_q_cols;
    const auto& g = *(const FastSeg*)&a->seg[i];
    unsigned idx = (b - base) * 256 + threadIdx.x;
    unsigned stride = g.rows * a->m;
    if (idx >= g.rows) return;
    unsigned y = blockIdx.y;
    unsigned col = y * g.rows;
    const auto src = make_srd(g.y_xd, SPLIT_K * stride * 4);
    float v[SPLIT_K];
#pragma unroll
    for (unsigned j = 0; j < SPLIT_K; ++j)
        v[j] = buf<float>(src, idx * 4, (col + j * stride) * 4);
#pragma unroll
    for (unsigned r = SPLIT_K / 2; r; r >>= 1) {
#pragma unroll
        for (unsigned j = 0; j < r; ++j)
            v[j] += v[j + r];
    }
    g.y[y * g.y_stride + idx] = v[0];
}
