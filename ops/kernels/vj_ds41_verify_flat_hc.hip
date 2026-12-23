// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_FLAT_FUSE=1: high-occupancy PMC HC boundary (pre6/hc6).
//
// Baseline run<Pre> in vj_ds41_verify_hc_collapse_v2.hip uses R=3 rows per dot WG and
// T=1 token per WG: kPmcBlocks = 8 row-groups + 1 x2 + 1 collapse = 10 WGs per token
// (40 WGs at M=4, 160 waves < 240, less than one WG/CU on a 60-CU MI50). Each dot WG
// serializes 20 dependent off=1024 memory rounds in a single unroll-1 loop.
//
// Flat geometry: one WG per (row, token). gridDim = (26, M):
//   24 row-dot WGs + 1 x2 WG + 1 collapse WG per token -> 104 WGs (416 waves) at M=4,
//   156 WGs (624 waves) at M=6. Each row-dot WG batches B=2 consecutive off slices so two
//   16-byte loads per array are issued together (10 memory rounds instead of 20).
//
// Bit-exactness: per-thread FMA chains still visit off = 0,1024,...,H-1024 in ascending
// order (the batch only groups loads; FMAs run b=0 then b=1). The half-wave xor tree plus
// ordered8 partials, sinkhorn, collapse, RMS reduction and emit4 are copied verbatim.
#define VJ_HC_HELPERS_ONLY
#define VJ_HC_COMBINED
#include "vj_ds41_verify_hc_split_m.hip"

namespace {
// Four consecutive columns per lane. An octet now owns an entire Q8 block;
// keep the exact scalar max, code rounding, and integer Q8_1 sum.
__device__ __forceinline__ void emit4_flat(const sp::HcArgs& a, unsigned m, unsigned c, F4 raw, float iv) {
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

__device__ __forceinline__ void partial_flat(F4 a, float* red, unsigned tid) {
    float x = (a[0] + a[1]) + (a[2] + a[3]);
    x += xor32<16>(x); x += xor32<8>(x); x += xor32<4>(x); x += xor32<2>(x); x += xor32<1>(x);
    if (!(tid & 31)) red[tid / 32] = x;
}
__device__ __forceinline__ float finish_flat(const float* r) {
    return mg::ordered8(r[0],r[1],r[2],r[3],r[4],r[5],r[6],r[7]);
}
__device__ __forceinline__ void batch_barrier() { __builtin_amdgcn_sched_barrier(0); }

#if defined(VJ_MOE_PREP_PRE_ONLY) || defined(VJ_MOE_PREP_WIDE)
// Specialize outside the K loop: no per-FMA select between dot and
// square operands. Batch two slices without changing each FMA chain.
template<bool Square, bool Pair>
__device__ __forceinline__ void project(VJGC<float> h, VJGC<float> w, F4& d0, F4& d1) {
    constexpr unsigned B = 2;
#pragma nounroll
    for (unsigned off = 0; off < H; off += B * 1024) {
        F4 x[B], y[B], weight[B];
#pragma unroll
        for (unsigned b = 0; b < B; ++b) {
            x[b] = load4(h + off + b * 1024);
            if constexpr (Pair) y[b] = load4(h + H + off + b * 1024);
            if constexpr (!Square) weight[b] = load4(w + off + b * 1024);
        }
        batch_barrier();
#pragma unroll
        for (unsigned b = 0; b < B; ++b)
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                d0[j] = fmaf(x[b][j], Square ? x[b][j] : weight[b][j], d0[j]);
                if constexpr (Pair) d1[j] = fmaf(y[b][j], Square ? y[b][j] : weight[b][j], d1[j]);
            }
    }
}

// Attention pre precedes QKV; there are no expert IDs here. Keep the 26 x M
// packet ABI, but share every projection weight across two consecutive tokens.
// One arrival per pair per row; the winning WG runs two independent Sinkhorn
// waves, not two sequential calls. Odd tails never read the missing row.
__device__ __forceinline__ void run_pre(sp::HcArgs a, uint64_t arrivals) {
    const unsigned tid = threadIdx.x, bx = blockIdx.x, m = blockIdx.y;
    if (gridDim.x != 26 || m >= a.M) return;
#ifdef VJ_MOE_PREP_WIDE
    if (a.M != 12) return;
    const auto tmp = vjg<sp::ScratchRows<12>>(a.scratch);
#else
    if (a.M > 6) return;
    const auto tmp = vjg<sp::Scratch>(a.scratch);
#endif
    __shared__ float red[16], inv;
    __shared__ unsigned won;
    const auto h = vjgc<float>(a.hc) + m * H + tid * 4;
    if (bx == 25) {
        if (!(a.flags & ~(sp::kMixArV2 | sp::kMixArV4))) return;
        // Cache two stripes in LDS. Recompute the remaining stripes from
        // immutable HC input after the RMS join, without spilling to scratch.
        __shared__ F4 raw[2][256];
        const F4 p = load4(vjgc<float>(a.pre_in) + m * 4);
        F4 q{};
#pragma nounroll
        for (unsigned k = 0; k < 5; ++k) {
            const auto v = h + k * 1024;
            const F4 x = load4(v), y = load4(v+D), u = load4(v+2*D), w = load4(v+3*D);
            batch_barrier();
            F4 z;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                z[j] = vjf::hc_verify_collapse(p[0],p[1],p[2],p[3],x[j],y[j],u[j],w[j]);
                q[j] = fmaf(z[j], z[j], q[j]);
            }
            if (k < 2) raw[k][tid] = z;
        }
        const float x2 = reduce(q, red, tid);
        if (!tid) inv = 1.f / sqrtf(x2 / D + a.norm_eps);
        __syncthreads();
#pragma nounroll
        for (unsigned k = 0; k < 5; ++k) {
            F4 z;
            if (k < 2) z = raw[k][tid];
            else {
                const auto v = h + k * 1024;
                const F4 x = load4(v), y = load4(v+D), u = load4(v+2*D), w = load4(v+3*D);
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    z[j] = vjf::hc_verify_collapse(p[0],p[1],p[2],p[3],x[j],y[j],u[j],w[j]);
            }
            emit4_flat(a, m, tid * 4 + k * 1024, z, inv);
        }
        return;
    }
    if (m & 1) return;
    const bool paired = m + 1 < a.M;
    const auto w = vjgc<float>(a.hc_fn) + (bx < 24 ? bx : 0) * H + tid * 4;
    F4 d0{}, d1{};
    if (paired) {
        if (bx < 24) project<false, true>(h, w, d0, d1);
        else project<true, true>(h, w, d0, d1);
    } else {
        if (bx < 24) project<false, false>(h, w, d0, d1);
        else project<true, false>(h, w, d0, d1);
    }
    partial_flat(d0, red, tid);
    partial_flat(d1, red + 8, tid);
    __syncthreads();
    if (!tid) {
        const float v0 = finish_flat(red), v1 = finish_flat(red + 8);
        if (bx < 24) {
            tmp->row[m].dot[bx] = v0;
            if (paired) tmp->row[m+1].dot[bx] = v1;
        } else {
            tmp->row[m].x2 = v0;
            if (paired) tmp->row[m+1].x2 = v1;
        }
        __threadfence();
        won = atomicInc(vjg<unsigned>(arrivals) + m, 24u) == 24u;
    }
    __syncthreads();
    const unsigned t = tid / 64;
    if (won && t <= unsigned(paired) && tid % 64 < 32) {
        __threadfence();
        sinkhorn(a, &tmp->row[m+t], m+t, tid % 64);
    }
}
#else
// Flat PMC M<=6 geometry: gridDim = (26, M). blockIdx.x < 24 is one HC row dot for
// token blockIdx.y; 24 is that token's x2 sum-of-squares; 25 is its collapse/RMS/emit.
template <bool Pre> __device__ __forceinline__ void run_flat(sp::HcArgs a, uint64_t arrivals) {
    const unsigned tid = threadIdx.x, bx = blockIdx.x, m = blockIdx.y;
    if (gridDim.x != 26u || !a.M || m >= a.M) return;
    const auto tmp = vjg<sp::Scratch>(a.scratch);
    if constexpr (!Pre) {
        const unsigned tiles = (a.flags & sp::kMixArV4) ? sp::kArV4Tiles :
                               (a.flags & sp::kMixArV2) ? sp::kArV2Tiles : vjds41batch::kTiles;
        const unsigned lane = tid % 64u;
        if (__ballot(lane < tiles && tmp->failed[lane])) {
            if (!tid && !bx && !m) *vjg<unsigned>(a.status) |= 2u;
            return;
        }
        if (*vjgc<unsigned>(a.status)) return;
    }
    __shared__ float red[8];
    __shared__ float inv;
    __shared__ unsigned won;
    if (bx < 24u) {
        const auto he = vjgc<float>(a.hc) + m * H + tid * 4u;
        const auto we = vjgc<float>(a.hc_fn) + bx * H + tid * 4u;
        F4 d{};
        // B=2 groups two independent off slices per loop iteration; the FMA order stays
        // off ascending (b=0 then b=1), only the loads are issued together.
        constexpr unsigned B = 2;
#pragma unroll 1
        for (unsigned off = 0; off < H; off += 1024u * B) {
            F4 xv[B], wv[B];
#pragma unroll
            for (unsigned b = 0; b < B; ++b) xv[b] = load4(he + off + b * 1024u);
#pragma unroll
            for (unsigned b = 0; b < B; ++b) wv[b] = load4(we + off + b * 1024u);
            batch_barrier();
#pragma unroll
            for (unsigned b = 0; b < B; ++b)
#pragma unroll
                for (int j = 0; j < 4; ++j) d[j] = fmaf(xv[b][j], wv[b][j], d[j]);
        }
        partial_flat(d, red, tid);
        __syncthreads();
        if (!tid) {
            tmp->row[m].dot[bx] = finish_flat(red);
            __threadfence();
            won = atomicInc(vjg<unsigned>(arrivals) + m, 24u) == 24u ? 1u : 0u;
        }
    } else if (bx == 24u) {
        const auto he = vjgc<float>(a.hc) + m * H + tid * 4u;
        F4 q{};
        constexpr unsigned B = 5;
#pragma unroll 1
        for (unsigned off = 0; off < H; off += 1024u * B) {
            F4 xv[B];
#pragma unroll
            for (unsigned b = 0; b < B; ++b) xv[b] = load4(he + off + b * 1024u);
            batch_barrier();
#pragma unroll
            for (unsigned b = 0; b < B; ++b)
#pragma unroll
                for (int j = 0; j < 4; ++j) q[j] = fmaf(xv[b][j], xv[b][j], q[j]);
        }
        partial_flat(q, red, tid);
        __syncthreads();
        if (!tid) {
            tmp->row[m].x2 = finish_flat(red);
            __threadfence();
            won = atomicInc(vjg<unsigned>(arrivals) + m, 24u) == 24u ? 1u : 0u;
        }
    } else {
        if (!(a.flags & ~(sp::kMixArV2 | sp::kMixArV4))) return;
        auto h = vjgc<float>(a.hc) + m * H;
        const F4 p = load4(vjgc<float>(a.pre_in) + m * 4u);
        auto raw = reinterpret_cast<VJG<F4>>(&tmp->raw[m][0]) + tid;
        F4 q{};
#pragma nounroll
        for (unsigned k = 0; k < 5u; ++k) {
            const unsigned i = tid * 4u + k * 1024u;
            const F4 x = load4(h + i), y = load4(h + i + D), u = load4(h + i + 2u * D), v = load4(h + i + 3u * D);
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
        const float x2 = reduce(q, red, tid);
        if (!tid) inv = 1.f / sqrtf(x2 / D + a.norm_eps);
        __syncthreads();
        F4 zs[5];
#pragma unroll
        for (unsigned k = 0; k < 5u; ++k) zs[k] = raw[k * 256u];
        batch_barrier();
#pragma unroll
        for (unsigned k = 0; k < 5u; ++k)
            emit4_flat(a, m, tid * 4u + k * 1024u, zs[k], inv);
        return;
    }
    __syncthreads();
    if (won && tid < 32u) {
        __threadfence();
        sinkhorn(a, &tmp->row[m], m, tid);
    }
}
#endif
} // namespace

#define HC_FLAT(NAME, RUN)                                                                                             \
    extern "C" __global__ __launch_bounds__(256, 5) __attribute__((amdgpu_num_vgpr(40))) void NAME(                    \
        sp::CombinedArgs args) {                                                                                       \
        RUN(args.hc, args.arrivals);                                                                                   \
        __builtin_amdgcn_s_waitcnt(0);                                                                                 \
    }
#ifdef VJ_MOE_PREP_WIDE
HC_FLAT(vj_ds41_verify_moe_prep_pre12, run_pre)
#elif defined(VJ_MOE_PREP_PRE_ONLY)
HC_FLAT(vj_ds41_verify_moe_prep_pre6, run_pre)
#else
HC_FLAT(vj_verify_pmc_hc6_flat, run_flat<false>)
HC_FLAT(vj_verify_pmc_pre6_flat, run_flat<true>)
#endif
#undef HC_FLAT
