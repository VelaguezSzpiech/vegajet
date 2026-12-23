// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_HC_HELPERS_ONLY
#define VJ_HC_COMBINED
#include "vj_ds41_verify_hc_split_m.hip"

namespace {
// Four consecutive columns per lane. An octet now owns an entire Q8 block;
// keep the exact scalar max, code rounding, and integer Q8_1 sum.
__device__ __forceinline__ void emit4(const sp::HcArgs& a, unsigned m, unsigned c, F4 raw, float iv) {
    unsigned offset = m * D + c;
    F4 y = raw * iv;
    if (a.norm_w) raw = y = y * load4(vjgc<float>(a.norm_w) + c);
    if (a.y) *reinterpret_cast<VJG<F4>>(vjg<float>(a.y) + offset) = y;
    if (a.ybf16) {
#pragma unroll
        for (int j = 0; j < 4; ++j)
            vjg<uint16_t>(a.ybf16)[offset + j] = vjf::f2bf(y[j]);
    }
    if (!a.yq8 && !a.yq1) return;
    float mx = fmaxf(fmaxf(fabsf(raw[0]), fabsf(raw[1])), fmaxf(fabsf(raw[2]), fabsf(raw[3])));
    mx = fmaxf(mx, xor32<4>(mx));
    mx = fmaxf(mx, xor32<2>(mx));
    mx = fmaxf(mx, xor32<1>(mx));
    unsigned q = 0;
    int sum = 0;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int code = vjf::q8_code(raw[j], mx);
        sum += code;
        q |= (unsigned(code) & 255) << (8 * j);
    }
    if (a.yq8) vjg<unsigned>(a.yq8)[offset / 4] = q;
    if (a.yq1) {
        vjg<unsigned>(a.yq1)[offset / 32 * 9 + (c % 32) / 4] = q;
        sum += xor32<4>(sum);
        sum += xor32<2>(sum);
        sum += xor32<1>(sum);
    }
    if (!(c % 32)) {
        const float d0 = vjf::q8_scale(mx), d = a.norm_w ? d0 : d0 * iv;
        if (a.yq8s) vjg<float>(a.yq8s)[offset / 32] = d;
        if (a.yq1) {
            auto b = vjg<Q8_1>(a.yq1) + offset / 32;
            b->d = vjf::f2h(d);
            b->s = vjf::f2h(d * float(sum));
        }
    }
}

#ifdef VJ_VERIFY_PMC
// Publish all half-wave trees before the single WG rendezvous. No change
// to the original pairwise fold or to the ordered eight partials.
__device__ __forceinline__ void partial(F4 a, float* red, unsigned tid) {
    float x = (a[0] + a[1]) + (a[2] + a[3]);
    x += xor32<16>(x); x += xor32<8>(x); x += xor32<4>(x); x += xor32<2>(x); x += xor32<1>(x);
    if (!(tid & 31)) red[tid / 32] = x;
}
__device__ __forceinline__ float finish(const float* r) {
    return mg::ordered8(r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7]);
}
// Machine-scheduler barrier between the batch loads and their FMAs: keeps the
// whole batch in flight together (one memory round trip per batch) instead of
// the scheduler interleaving a wait behind each load.
__device__ __forceinline__ void batch_barrier() { __builtin_amdgcn_sched_barrier(0); }
#endif

template <bool Pre> __device__ __forceinline__ void run(sp::HcArgs a, uint64_t arrivals) {
#if defined(VJ_VERIFY_PMC) && !defined(VJ_VERIFY_M12)
    // PMC M<=6: [ceil(24/R) row-group dot blocks | 1 x2 block | T collapse
    // blocks] per token group, so every launched WG is active (no idle block).
    // A dot block computes R rows x T tokens with one 256-thread reduction per
    // (row, token); the reference per-thread FMA chain (j=0..3, off ascending
    // by 1024) and the half-wave xor tree + ordered eight partials are kept.
    const unsigned tid = threadIdx.x, bx = blockIdx.x, tgi = blockIdx.y;
    if (gridDim.x != sp::kPmcBlocks || gridDim.y != sp::pmc_grid_y(a.M) || !a.M) return;
    const auto tmp = vjg<sp::Scratch>(a.scratch);
    if constexpr (!Pre) {
        const unsigned tiles = (a.flags & sp::kMixArV4) ? sp::kArV4Tiles :
                               (a.flags & sp::kMixArV2) ? sp::kArV2Tiles : vjds41batch::kTiles;
        const unsigned lane = tid % 64u;
        if (__ballot(lane < tiles && tmp->failed[lane])) {
            if (!tid && !bx && !tgi) *vjg<unsigned>(a.status) |= 2u;
            return;
        }
        if (*vjgc<unsigned>(a.status)) return;
    }
    constexpr unsigned R = sp::kPmcRows, T = sp::kPmcToks;
    const unsigned m0 = tgi * T;
    __shared__ float red[R * T][8];
    __shared__ float inv;
    __shared__ unsigned won;
    if (bx < sp::kPmcRowGroups) {
        const unsigned r0 = bx * R;
        const auto he = vjgc<float>(a.hc) + tid * 4;
        const auto we = vjgc<float>(a.hc_fn) + r0 * H + tid * 4;
        F4 d[R][T];
#pragma unroll
        for (unsigned r = 0; r < R; ++r)
#pragma unroll
            for (unsigned t = 0; t < T; ++t) d[r][t] = F4{};
        // B iterations of loads are issued together (machine-scheduler barrier
        // keeps the batch in flight) so one memory round trip feeds 4*R*T*B
        // ordered FMAs; per-accumulator order stays off ascending by 1024.
        constexpr unsigned B = sp::kPmcBatch;
#pragma unroll 1
        for (unsigned off = 0; off < H; off += 1024u * B) {
            F4 xv[T][B], wv[R][B];
#pragma unroll
            for (unsigned t = 0; t < T; ++t) {
                const unsigned mt = (m0 + t < a.M) ? (m0 + t) : (a.M - 1u);
#pragma unroll
                for (unsigned b = 0; b < B; ++b) xv[t][b] = load4(he + mt * H + off + b * 1024u);
            }
#pragma unroll
            for (unsigned r = 0; r < R; ++r)
#pragma unroll
                for (unsigned b = 0; b < B; ++b) wv[r][b] = load4(we + r * H + off + b * 1024u);
            batch_barrier();
#pragma unroll
            for (unsigned b = 0; b < B; ++b)
#pragma unroll
                for (unsigned r = 0; r < R; ++r)
#pragma unroll
                    for (unsigned t = 0; t < T; ++t)
#pragma unroll
                        for (int j = 0; j < 4; ++j)
                            d[r][t][j] = fmaf(xv[t][b][j], wv[r][b][j], d[r][t][j]);
        }
#pragma unroll
        for (unsigned r = 0; r < R; ++r)
#pragma unroll
            for (unsigned t = 0; t < T; ++t) partial(d[r][t], &red[r * T + t][0], tid);
        __syncthreads();
        if (!tid) {
#pragma unroll
            for (unsigned r = 0; r < R; ++r)
#pragma unroll
                for (unsigned t = 0; t < T; ++t)
                    if (m0 + t < a.M) tmp->row[m0 + t].dot[r0 + r] = finish(red[r * T + t]);
            __threadfence();
            unsigned wm = 0;
#pragma unroll
            for (unsigned t = 0; t < T; ++t)
                if (m0 + t < a.M &&
                    atomicInc(vjg<unsigned>(arrivals) + m0 + t, sp::kPmcArrivals - 1u) == sp::kPmcArrivals - 1u)
                    wm |= 1u << t;
            won = wm;
        }
    } else if (bx == sp::kPmcRowGroups) {
        const auto he = vjgc<float>(a.hc) + tid * 4;
        F4 q[T];
#pragma unroll
        for (unsigned t = 0; t < T; ++t) q[t] = F4{};
        constexpr unsigned B = sp::kPmcX2Batch;
#pragma unroll 1
        for (unsigned off = 0; off < H; off += 1024u * B) {
            F4 xv[T][B];
#pragma unroll
            for (unsigned t = 0; t < T; ++t) {
                const unsigned mt = (m0 + t < a.M) ? (m0 + t) : (a.M - 1u);
#pragma unroll
                for (unsigned b = 0; b < B; ++b) xv[t][b] = load4(he + mt * H + off + b * 1024u);
            }
            batch_barrier();
#pragma unroll
            for (unsigned b = 0; b < B; ++b)
#pragma unroll
                for (unsigned t = 0; t < T; ++t)
#pragma unroll
                    for (int j = 0; j < 4; ++j) q[t][j] = fmaf(xv[t][b][j], xv[t][b][j], q[t][j]);
        }
#pragma unroll
        for (unsigned t = 0; t < T; ++t) partial(q[t], &red[t][0], tid);
        __syncthreads();
        if (!tid) {
#pragma unroll
            for (unsigned t = 0; t < T; ++t)
                if (m0 + t < a.M) tmp->row[m0 + t].x2 = finish(red[t]);
            __threadfence();
            unsigned wm = 0;
#pragma unroll
            for (unsigned t = 0; t < T; ++t)
                if (m0 + t < a.M &&
                    atomicInc(vjg<unsigned>(arrivals) + m0 + t, sp::kPmcArrivals - 1u) == sp::kPmcArrivals - 1u)
                    wm |= 1u << t;
            won = wm;
        }
    } else {
        const unsigned m = m0 + (bx - sp::kPmcRowGroups - 1u);
        if (m >= a.M) return;
        if (!(a.flags & ~(sp::kMixArV2 | sp::kMixArV4))) return;
        auto h = vjgc<float>(a.hc) + m * H;
        const F4 p = load4(vjgc<float>(a.pre_in) + m * 4);
        auto raw = reinterpret_cast<VJG<F4>>(&tmp->raw[m][0]) + tid;
        F4 q{};
#pragma nounroll
        for (unsigned k = 0; k < 5; ++k) {
            const unsigned i = tid * 4u + k * 1024u;
            F4 x = load4(h + i), y = load4(h + i + D), u = load4(h + i + 2u * D), v = load4(h + i + 3u * D);
            batch_barrier();
            F4 z;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                if constexpr (Pre)
                    z[j] = vjf::hc_verify_collapse(p[0], p[1], p[2], p[3], x[j], y[j], u[j], v[j]);
                else
                    z[j] = sp::collapse(p[0], p[1], p[2], p[3], x[j], y[j], u[j], v[j]);
            }
            raw[k * 256u] = z;
#pragma unroll
            for (int j = 0; j < 4; ++j) q[j] = fmaf(z[j], z[j], q[j]);
        }
        const float x2 = reduce(q, red[0], tid);
        if (!tid) inv = 1.f / sqrtf(x2 / D + a.norm_eps);
        __syncthreads();
        // All five collapsed quads are fetched in one batch so the emit loop
        // costs a single L2 round trip after the RMS barrier.
        F4 zs[5];
#pragma unroll
        for (unsigned k = 0; k < 5; ++k) zs[k] = raw[k * 256u];
        batch_barrier();
#pragma unroll
        for (unsigned k = 0; k < 5; ++k)
            emit4(a, m, tid * 4u + k * 1024u, zs[k], inv);
        return;
    }
    __syncthreads();
    if (won && tid < 32u) {
        __threadfence();
#pragma unroll
        for (unsigned t = 0; t < T; ++t)
            if ((won >> t) & 1u) sinkhorn(a, &tmp->row[m0 + t], m0 + t, tid);
    }
#elif defined(VJ_VERIFY_PMC)
    // 12 row-pair dot WGs + 1 x2 WG per token pair, plus one collapse WG per
    // token.  Blocks are selected by linear index so every active WG lands on
    // a distinct CU for M<=6 (<=45 active WGs), avoiding the 78-WG double load.
    // A dot WG covers two rows x two tokens (R=2,T=2): each thread loads x for
    // both tokens once and reuses each HC vector across both rows, cutting L2
    // traffic from 17.7 MB to 11.5 MB while preserving every per-row FMA chain.
    constexpr unsigned groups = sp::kSuperMixGroups + 1u;  // dots + x2 WG
    const unsigned tid = threadIdx.x;
    if (gridDim.x != sp::kSuperBlocks || gridDim.y != a.M || !a.M) return;
#ifdef VJ_VERIFY_M12
    if (a.M > 12u) return;
    const auto tmp = vjg<sp::ScratchRows<12>>(a.scratch);
#else
    const auto tmp = vjg<sp::Scratch>(a.scratch);
#endif
    const unsigned linear = blockIdx.y * gridDim.x + blockIdx.x;
    const unsigned tp_count = (a.M + 1u) >> 1;
    const unsigned dot_n = sp::kSuperMixGroups * tp_count;
    const unsigned x2_n = tp_count;
    if (linear >= dot_n + x2_n + a.M) return;
    if constexpr (!Pre) {
        const unsigned tiles = (a.flags & sp::kMixArV2) ? sp::kArV2Tiles : vjds41batch::kTiles;
        const unsigned lane = tid % 64u;
        if (__ballot(lane < tiles && tmp->failed[lane])) {
            if (!tid && !linear) *vjg<unsigned>(a.status) |= 2u;
            return;
        }
        if (*vjgc<unsigned>(a.status)) return;
    }
    __shared__ float red[4][8];
    __shared__ float inv;
    __shared__ unsigned won;
    if (linear < dot_n) {
        const unsigned tp = linear / sp::kSuperMixGroups;
        const unsigned rp = linear - tp * sp::kSuperMixGroups;
        const unsigned r = 2u * rp;
        const unsigned m0 = 2u * tp;
        const bool two = m0 + 1u < a.M;
        const unsigned m1 = two ? m0 + 1u : m0;
        const auto h0 = vjgc<float>(a.hc) + m0 * H + tid * 4;
        const auto h1 = vjgc<float>(a.hc) + m1 * H + tid * 4;
        const auto wp0 = vjgc<float>(a.hc_fn) + r * H + tid * 4;
        const auto wp1 = vjgc<float>(a.hc_fn) + (r + 1u) * H + tid * 4;
        F4 d00{}, d01{}, d10{}, d11{};
#pragma nounroll
        for (unsigned off = 0; off < H; off += 1024u) {
            const F4 x0 = load4(h0 + off), x1 = load4(h1 + off);
            const F4 wa = load4(wp0 + off), wb = load4(wp1 + off);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                d00[j] = fmaf(x0[j], wa[j], d00[j]);
                d01[j] = fmaf(x0[j], wb[j], d01[j]);
                d10[j] = fmaf(x1[j], wa[j], d10[j]);
                d11[j] = fmaf(x1[j], wb[j], d11[j]);
            }
        }
        partial(d00, &red[0][0], tid);
        partial(d01, &red[1][0], tid);
        partial(d10, &red[2][0], tid);
        partial(d11, &red[3][0], tid);
        __syncthreads();
        if (!tid) {
            auto& row0 = tmp->row[m0];
            row0.dot[r] = finish(red[0]);
            row0.dot[r + 1] = finish(red[1]);
            if (two) {
                auto& row1 = tmp->row[m1];
                row1.dot[r] = finish(red[2]);
                row1.dot[r + 1] = finish(red[3]);
            }
            __threadfence();
            const uint32_t old0 = atomicInc(vjg<unsigned>(arrivals) + m0, groups - 1u);
            const uint32_t old1 = two ? atomicInc(vjg<unsigned>(arrivals) + m1, groups - 1u) : ~0u;
            won = (old0 == groups - 1u ? 1u : 0u) | (two && old1 == groups - 1u ? 2u : 0u);
        }
    } else if (linear < dot_n + x2_n) {
        const unsigned tp = linear - dot_n;
        const unsigned m0 = 2u * tp;
        const bool two = m0 + 1u < a.M;
        const unsigned m1 = two ? m0 + 1u : m0;
        const auto h0 = vjgc<float>(a.hc) + m0 * H + tid * 4;
        const auto h1 = vjgc<float>(a.hc) + m1 * H + tid * 4;
        F4 q0{}, q1{};
#pragma nounroll
        for (unsigned off = 0; off < H; off += 1024u) {
            const F4 x0 = load4(h0 + off), x1 = load4(h1 + off);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                q0[j] = fmaf(x0[j], x0[j], q0[j]);
                q1[j] = fmaf(x1[j], x1[j], q1[j]);
            }
        }
        partial(q0, &red[0][0], tid);
        partial(q1, &red[1][0], tid);
        __syncthreads();
        if (!tid) {
            tmp->row[m0].x2 = finish(red[0]);
            if (two) tmp->row[m1].x2 = finish(red[1]);
            __threadfence();
            const uint32_t old0 = atomicInc(vjg<unsigned>(arrivals) + m0, groups - 1u);
            const uint32_t old1 = two ? atomicInc(vjg<unsigned>(arrivals) + m1, groups - 1u) : ~0u;
            won = (old0 == groups - 1u ? 1u : 0u) | (two && old1 == groups - 1u ? 2u : 0u);
        }
    } else {
    const unsigned m = linear - dot_n - x2_n;
    if (!(a.flags & ~sp::kMixArV2)) return;
    // Collapse WG: recompute the collapsed row after the RMS reduction instead
    // of staging a 20 KiB LDS image.  Static LDS is only the 128 B reduction
    // scratch, so occupancy is no longer capped below 4 WGs/CU.
    auto h = vjgc<float>(a.hc) + m * H;
    auto p = load4(vjgc<float>(a.pre_in) + m * 4);
    F4 q{};
#pragma nounroll
    for (unsigned k = 0; k < 5; ++k) {
        const unsigned i = tid * 4u + k * 1024u;
        F4 z;
        if constexpr (Pre) {
            auto x = load4(h + i), y = load4(h + i + D), u = load4(h + i + 2 * D), v = load4(h + i + 3 * D);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                z[j] = vjf::hc_verify_collapse(p[0], p[1], p[2], p[3], x[j], y[j], u[j], v[j]);
        } else
            z = collapse4(p, h + i);
#pragma unroll
        for (int j = 0; j < 4; ++j)
            q[j] = fmaf(z[j], z[j], q[j]);
    }
    const float x2 = reduce(q, red[0], tid);
    if (!tid) inv = 1.f / sqrtf(x2 / D + a.norm_eps);
    __syncthreads();
#pragma nounroll
    for (unsigned k = 0; k < 5; ++k) {
        const unsigned i = tid * 4u + k * 1024u;
        F4 z;
        if constexpr (Pre) {
            auto x = load4(h + i), y = load4(h + i + D), u = load4(h + i + 2 * D), v = load4(h + i + 3 * D);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                z[j] = vjf::hc_verify_collapse(p[0], p[1], p[2], p[3], x[j], y[j], u[j], v[j]);
        } else
            z = collapse4(p, h + i);
        emit4(a, m, i, z, inv);
    }
    return;
    }
    __syncthreads();
    if (won && tid < 32u) {
        const unsigned tp = (linear < dot_n) ? linear / sp::kSuperMixGroups : linear - dot_n;
        const unsigned m0 = 2u * tp;
        const bool two = m0 + 1u < a.M;
        const unsigned m1 = two ? m0 + 1u : m0;
        __threadfence();
#pragma nounroll
        for (unsigned k = 0; k < 2u; ++k) {
            if ((won >> k) & 1u) {
                const unsigned mk = k ? m1 : m0;
                sinkhorn(a, &tmp->row[mk], mk, tid);
            }
        }
    }
#else
    constexpr unsigned groups = sp::kMixRows;
    const unsigned tid = threadIdx.x, r = blockIdx.x, m = blockIdx.y;
    if (gridDim.x != groups + 1 || m >= a.M) return;
#ifdef VJ_VERIFY_M12
    if (a.M > 12) return;
    const auto tmp = vjg<sp::ScratchRows<12>>(a.scratch);
#else
    const auto tmp = vjg<sp::Scratch>(a.scratch);
#endif
    if constexpr (!Pre) {
        const unsigned tiles = (a.flags & sp::kMixArV2) ? sp::kArV2Tiles : vjds41batch::kTiles;
        unsigned lane = tid % 64;
        if (__ballot(lane < tiles && tmp->failed[lane])) {
            if (!tid && !m && !r) *vjg<unsigned>(a.status) |= 2u;
            return;
        }
        if (*vjgc<unsigned>(a.status)) return;
    }
    auto h = vjgc<float>(a.hc) + m * H;
    __shared__ float red[8], red2[8], inv;
    __shared__ unsigned last;
    if (r < sp::kMixRows) {
        auto row = &tmp->row[m];
        auto w = vjgc<float>(a.hc_fn) + r * H;
        F4 d{}, q{};
#pragma nounroll
        for (unsigned i = tid * 4; i < H; i += 1024) {
            auto x = load4(h + i), wt = load4(w + i);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                d[j] = fmaf(x[j], wt[j], d[j]);
                if (!r) q[j] = fmaf(x[j], x[j], q[j]);
            }
        }
        float dot = reduce(d, red, tid);
        if (!r) {
            float square = reduce(q, red2, tid);
            if (!tid) row->x2 = square;
        }
        if (!tid) {
            row->dot[r] = dot;
            __threadfence();
            last = atomicInc(vjg<unsigned>(arrivals) + m, groups - 1) == groups - 1;
        }
        __syncthreads();
        if (last && tid < 32) {
            __threadfence();
            sinkhorn(a, row, m, tid);
        }
        return;
    }
    if (!(a.flags & ~sp::kMixArV2)) return;
    // pre_in belongs to the previous site. No inter-WG wait. Each lane
    // rereads only its own raw vectors, never the four HC planes twice.
    auto p = load4(vjgc<float>(a.pre_in) + m * 4);
    F4 q{};
    auto raw = reinterpret_cast<VJG<F4>>(&tmp->raw[m][0]);
#pragma nounroll
    for (unsigned i = tid * 4; i < D; i += 1024) {
        F4 z;
        if constexpr (Pre) {
            auto x = load4(h + i), y = load4(h + i + D), u = load4(h + i + 2 * D), v = load4(h + i + 3 * D);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                z[j] = vjf::hc_verify_collapse(p[0], p[1], p[2], p[3], x[j], y[j], u[j], v[j]);
        } else
            z = collapse4(p, h + i);
        raw[i / 4] = z;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            q[j] = fmaf(z[j], z[j], q[j]);
    }
    float x2 = reduce(q, red, tid);
    if (!tid) inv = 1.f / sqrtf(x2 / D + a.norm_eps);
    __syncthreads();
#pragma nounroll
    for (unsigned i = tid * 4; i < D; i += 1024)
        emit4(a, m, i, raw[i / 4], inv);
#endif
}

#if defined(VJ_VERIFY_PMC) && !defined(VJ_VERIFY_M12)
// VJ_DS41_VERIFY_MACRO_FUSED=1: T=3 tokens per dot/x2 workgroup, R=1 row per WG.
// Geometry: 24*ceil(M/3) dot blocks + ceil(M/3) x2 blocks + M collapse blocks.
// Per-token arrival count is 24 row blocks + 1 x2 block = 25 (atomicInc max 24).
template <bool Pre> __device__ __forceinline__ void run_v2(sp::HcArgs a, uint64_t arrivals) {
    const unsigned tid = threadIdx.x;
    if (!a.M) return;
    const unsigned tgc = (a.M + 2u) / 3u;
    const unsigned dots = 24u * tgc, x2s = tgc, total = dots + x2s + a.M;
    if (gridDim.x != total) return;
    const auto tmp = vjg<sp::Scratch>(a.scratch);
    const unsigned bx = blockIdx.x;
    if constexpr (!Pre) {
        const unsigned tiles = (a.flags & sp::kMixArV4) ? sp::kArV4Tiles :
                               (a.flags & sp::kMixArV2) ? sp::kArV2Tiles : vjds41batch::kTiles;
        const unsigned lane = tid % 64u;
        if (__ballot(lane < tiles && tmp->failed[lane])) {
            if (!tid && !bx) *vjg<unsigned>(a.status) |= 2u;
            return;
        }
        if (*vjgc<unsigned>(a.status)) return;
    }
    __shared__ float red[24];
    __shared__ float inv;
    __shared__ unsigned won;
    if (bx < dots + x2s) {
        const bool x2blk = bx >= dots;
        const unsigned tg = x2blk ? (bx - dots) : (bx / 24u);
        const unsigned row = x2blk ? 0u : (bx - tg * 24u);
        const unsigned m0 = tg * 3u;
        const unsigned m1 = m0 + 1u < a.M ? m0 + 1u : m0;
        const unsigned m2 = m0 + 2u < a.M ? m0 + 2u : m0;
        const auto he = vjgc<float>(a.hc) + tid * 4u;
        F4 a0{}, a1{}, a2{};
        if (!x2blk) {
            const auto we = vjgc<float>(a.hc_fn) + row * H + tid * 4u;
#pragma unroll 1
            for (unsigned off = 0; off < H; off += 1024u) {
                const F4 w = load4(we + off);
                const F4 x0 = load4(he + m0 * H + off), x1 = load4(he + m1 * H + off), x2 = load4(he + m2 * H + off);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    a0[j] = fmaf(x0[j], w[j], a0[j]);
                    a1[j] = fmaf(x1[j], w[j], a1[j]);
                    a2[j] = fmaf(x2[j], w[j], a2[j]);
                }
            }
        } else {
#pragma unroll 1
            for (unsigned off = 0; off < H; off += 1024u) {
                const F4 x0 = load4(he + m0 * H + off), x1 = load4(he + m1 * H + off), x2 = load4(he + m2 * H + off);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    a0[j] = fmaf(x0[j], x0[j], a0[j]);
                    a1[j] = fmaf(x1[j], x1[j], a1[j]);
                    a2[j] = fmaf(x2[j], x2[j], a2[j]);
                }
            }
        }
        partial(a0, &red[0], tid); partial(a1, &red[8], tid); partial(a2, &red[16], tid);
        __syncthreads();
        if (!tid) {
            if (m0 < a.M) { if (x2blk) tmp->row[m0].x2 = finish(&red[0]); else tmp->row[m0].dot[row] = finish(&red[0]); }
            if (m0 + 1u < a.M) { if (x2blk) tmp->row[m0 + 1u].x2 = finish(&red[8]); else tmp->row[m0 + 1u].dot[row] = finish(&red[8]); }
            if (m0 + 2u < a.M) { if (x2blk) tmp->row[m0 + 2u].x2 = finish(&red[16]); else tmp->row[m0 + 2u].dot[row] = finish(&red[16]); }
            __threadfence();
            unsigned wm = 0;
            for (unsigned t = 0; t < 3u; ++t)
                if (m0 + t < a.M && atomicInc(vjg<unsigned>(arrivals) + m0 + t, 24u) == 24u) wm |= 1u << t;
            won = wm;
        }
        __syncthreads();
        const unsigned wm = won;
        if (wm && tid < 32u) {
            __threadfence();
            for (unsigned t = 0; t < 3u; ++t)
                if ((wm >> t) & 1u) sinkhorn(a, &tmp->row[m0 + t], m0 + t, tid);
        }
        return;
    }
    const unsigned m = bx - dots - x2s;
    if (m >= a.M) return;
    if (!(a.flags & ~(sp::kMixArV2 | sp::kMixArV4))) return;
    auto h = vjgc<float>(a.hc) + m * H;
    const F4 p = load4(vjgc<float>(a.pre_in) + m * 4u);
    auto raw = reinterpret_cast<VJG<F4>>(&tmp->raw[m][0]) + tid;
    F4 q{};
#pragma nounroll
    for (unsigned k = 0; k < 5u; ++k) {
        const unsigned i = tid * 4u + k * 1024u;
        const F4 x = load4(h + i), y = load4(h + i + D), u = load4(h + i + 2u * D), v = load4(h + i + 3u * D);
        F4 z;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (Pre)
                z[j] = vjf::hc_verify_collapse(p[0], p[1], p[2], p[3], x[j], y[j], u[j], v[j]);
            else
                z[j] = sp::collapse(p[0], p[1], p[2], p[3], x[j], y[j], u[j], v[j]);
        }
        raw[k * 256u] = z;
#pragma unroll
        for (int j = 0; j < 4; ++j) q[j] = fmaf(z[j], z[j], q[j]);
    }
    const float x2 = reduce(q, red, tid);
    if (!tid) inv = 1.f / sqrtf(x2 / D + a.norm_eps);
    __syncthreads();
    F4 zs[5];
#pragma unroll
    for (unsigned k = 0; k < 5u; ++k) zs[k] = raw[k * 256u];
#pragma unroll
    for (unsigned k = 0; k < 5u; ++k) emit4(a, m, tid * 4u + k * 1024u, zs[k], inv);
}
#endif
} // namespace
#ifndef VJ_HC_SOL_BODY_ONLY
#ifdef VJ_VERIFY_PMC
#define HC_SOL(NAME, PRE) \
    extern "C" __global__ __launch_bounds__(256, 3) __attribute__((amdgpu_num_vgpr(40))) \
    void NAME(sp::CombinedArgs args) { run<PRE>(args.hc, args.arrivals); __builtin_amdgcn_s_waitcnt(0); }
#ifdef VJ_VERIFY_M12
HC_SOL(vj_verify_pmc_hc12, false)
HC_SOL(vj_verify_pmc_pre12, true)
#else
HC_SOL(vj_verify_pmc_hc6, false)
HC_SOL(vj_verify_pmc_pre6, true)
extern "C" __global__ __launch_bounds__(256, 5) __attribute__((amdgpu_num_vgpr(40)))
void vj_verify_pmc_hc6_v2(sp::CombinedArgs args) { run_v2<false>(args.hc, args.arrivals); __builtin_amdgcn_s_waitcnt(0); }
extern "C" __global__ __launch_bounds__(256, 5) __attribute__((amdgpu_num_vgpr(40)))
void vj_verify_pmc_pre6_v2(sp::CombinedArgs args) { run_v2<true>(args.hc, args.arrivals); __builtin_amdgcn_s_waitcnt(0); }
#endif
#else
#define HC_SOL(NAME, PRE)                                                                                              \
    extern "C" __global__ __launch_bounds__(256, 8)                                                                    \
        __attribute__((amdgpu_num_vgpr(32))) void NAME(sp::CombinedArgs args) {                                        \
        run<PRE>(args.hc, args.arrivals);                                                                              \
        __builtin_amdgcn_s_waitcnt(0);                                                                                 \
    }
#ifdef VJ_VERIFY_M12
HC_SOL(vj_verify_hc_collapse_v2_m12, false)
HC_SOL(vj_verify_hc_pre_v2_m12, true)
#else
HC_SOL(vj_verify_hc_collapse_v2, false)
HC_SOL(vj_verify_hc_pre_v2, true)
#endif
#endif
#undef HC_SOL
#endif
