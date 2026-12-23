// SPDX-License-Identifier: AGPL-3.0-only
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"

namespace {
namespace sp = vjds41split;
namespace mg = vjhcmega;
constexpr uint32_t D = vjds41batch::kDim, H = D * mg::kHc;
#define DEV __device__ __forceinline__

template <int S> DEV int xor32(int x) { return __builtin_amdgcn_ds_swizzle(x, (S << 10) | 31); }
template <int S> DEV float xor32(float x) { return __int_as_float(xor32<S>(__float_as_int(x))); }

#if defined(VJ_DS41_VERIFY_HC_MIX_M) || defined(VJ_HC_COMBINED)
using F4 = float __attribute__((ext_vector_type(4)));
DEV F4 load4(VJGC<float> p) { return *reinterpret_cast<VJGC<F4>>(p); }

// Same four FMA chains as scalar Mega, then its conceptual half-wave tree
// and ordered eight partials. Each WG owns a complete scalar reduction.
DEV float reduce(F4 a, float* red, uint32_t tid) {
    float x = (a[0] + a[1]) + (a[2] + a[3]);
    x += xor32<16>(x); x += xor32<8>(x); x += xor32<4>(x); x += xor32<2>(x); x += xor32<1>(x);
    if (!(tid & 31u)) red[tid/32] = x;
    __syncthreads();
    if (!tid) return mg::ordered8(red[0],red[1],red[2],red[3],red[4],red[5],red[6],red[7]);
    return 0.f;
}

DEV F4 collapse4(F4 p, VJGC<float> h) {
    const F4 x0 = load4(h), x1 = load4(h+D), x2 = load4(h+2*D), x3 = load4(h+3*D);
    F4 y;
    #pragma unroll
    for (uint32_t j = 0; j < 4; ++j)
#ifdef VJ_HC_PRE_STREAM
        y[j] = vjf::hc_verify_collapse(p[0],p[1],p[2],p[3],x0[j],x1[j],x2[j],x3[j]);
#else
        y[j] = sp::collapse(p[0],p[1],p[2],p[3],x0[j],x1[j],x2[j],x3[j]);
#endif
    return y;
}
#endif
#if !defined(VJ_DS41_VERIFY_HC_MIX_M)
template <bool Row, uint32_t J> DEV float gather(float v) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), mg::kGather<Row, J>));
}
template <bool Row> DEV float axis_sum(float v) {
    return ((gather<Row,0>(v) + gather<Row,1>(v)) + gather<Row,2>(v)) + gather<Row,3>(v);
}
DEV void sinkhorn(const sp::HcArgs& a, VJGC<sp::RowScratch> row, uint32_t m, uint32_t lane) {
    const auto sc = vjgc<float>(a.hc_scale), base = vjgc<float>(a.hc_base);
    const float inv = 1.0f / sqrtf(row->x2 / H + a.norm_eps);
    if (lane < 4u) {
        const float pre = row->dot[lane] * inv, post = row->dot[4+lane] * inv;
        vjg<float>(a.pre)[m*4+lane] = vj_ds41::sigmoidf(pre * sc[0] + base[lane]) + a.hc_eps;
        vjg<float>(a.post)[m*4+lane] = 2.0f * vj_ds41::sigmoidf(post * sc[1] + base[4+lane]);
    }
    const uint32_t j = lane & 15u;
    const float x = row->dot[8+j] * inv;
    float c = x * sc[2] + base[8+j];
    const float m0 = gather<true,0>(c), m1 = gather<true,1>(c), m2 = gather<true,2>(c), m3 = gather<true,3>(c);
    float mx = m1 > m0 ? m1 : m0;
    mx = m2 > mx ? m2 : mx;
    mx = m3 > mx ? m3 : mx;
    const float e = expf(c - mx);
    c = e / axis_sum<true>(e) + a.hc_eps;
    c /= axis_sum<false>(c) + a.hc_eps;
    #pragma nounroll
    for (uint32_t it = 1; it < mg::kIters; ++it) {
        c /= axis_sum<true>(c) + a.hc_eps;
        c /= axis_sum<false>(c) + a.hc_eps;
    }
    if (lane < 16) vjg<float>(a.comb)[m*16+j] = c;
}

struct Q8_1 { int8_t qs[32]; uint16_t d, s; };
static_assert(sizeof(Q8_1) == 36);
DEV void emit_hc(const sp::HcArgs& a, uint32_t m, uint32_t c, float raw, float iv);
#endif
#undef DEV
} // namespace

#if defined(VJ_HC_HELPERS_ONLY)
// Shared reduction and Sinkhorn helpers for independently gated entries.
#elif defined(VJ_HC_COMBINED)
#include "ops/kernels/vj_ds41_verify_hc_combined.hiph"
#elif defined(VJ_DS41_VERIFY_HC_MIX_M)
// [25,M]: 24 independent dot WGs and one collapse/RMS statistic WG per
// token, with no cross-WG dependencies. Raw collapse goes to local scratch
// for the tiled output pass rather than a 20 KiB LDS image or NT reloads.
extern "C" __global__ __launch_bounds__(sp::kHcThreads, 6)
void vj_ds41_verify_hc_mix_m(const sp::HcArgs a) {
    const uint32_t tid = threadIdx.x, r = blockIdx.x, m = blockIdx.y;
    const auto tmp = vjg<sp::Scratch>(a.scratch);
    const auto hp = vjgc<float>(a.hc) + m * H + tid * 4;
    const auto row = &tmp->row[m];
    __shared__ float dots[8], squares[8];
    if (r < sp::kMixRows) {
        const auto wp = vjgc<float>(a.hc_fn) + r * H + tid * 4;
        F4 d{}, q{};
        #pragma nounroll
        for (uint32_t i = 0; i < H; i += sp::kHcThreads * 4) {
            const F4 x = load4(hp + i), w = load4(wp + i);
            #pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                d[j] = fmaf(x[j],w[j],d[j]);
                if (!r) q[j] = fmaf(x[j],x[j],q[j]);
            }
        }
        const float dot = reduce(d, dots, tid);
        if (!tid) row->dot[r] = dot;
        if (!r) {
            const float x2 = reduce(q, squares, tid);
            if (!tid) row->x2 = x2;
        }
        return;
    }

    // Exactly one writer per rank; A's tile verdicts are visible by the
    // AGENT barrier. Other WGs only write ephemeral scratch; C will not
    // publish any outputs on timeout. No atomic status RMW is necessary.
    if (!m && tid < 64) {
        const uint32_t tiles = (a.flags & sp::kMixArV4) ? sp::kArV4Tiles :
                               (a.flags & sp::kMixArV2) ? sp::kArV2Tiles : vjds41batch::kTiles;
        const bool failed = tid < tiles && tmp->failed[tid];
        const auto mask = __ballot(failed);
        if (!tid && mask) *vjg<uint32_t>(a.status) |= 2u;
    }
    if (!(a.flags & ~(sp::kMixArV2 | sp::kMixArV4))) return;
    const F4 p = load4(vjgc<float>(a.pre_in) + m*4);
    const auto raw = reinterpret_cast<VJG<F4>>(&tmp->raw[m][0]) + tid;
    F4 q{};
    #pragma nounroll
    for (uint32_t i = 0; i < D; i += sp::kHcThreads * 4) {
        const F4 y = collapse4(p, hp + i);
        raw[i/4] = y;
        #pragma unroll
        for (uint32_t j = 0; j < 4; ++j) q[j] = fmaf(y[j],y[j],q[j]);
    }
    const float x2 = reduce(q, squares, tid);
    if (!tid) row->inv_rms = 1.0f / sqrtf(x2 / D + a.norm_eps);
}
#else
// [21,M]: Sinkhorn is independent of the output tiles, which use pre_in
// from the *previous* HC site. Each quant block has one scale writer.
extern "C" __global__ __launch_bounds__(sp::kHcThreads, 6)
void vj_ds41_verify_hc_collapse_m(const sp::HcArgs a) {
    if (*vjgc<uint32_t>(a.status)) return;
    const uint32_t m = blockIdx.y, tile = blockIdx.x, tid = threadIdx.x;
    const auto tmp = vjgc<sp::Scratch>(a.scratch);
    const auto row = &tmp->row[m];
    if (!tile) {
        if (tid < 32) sinkhorn(a, row, m, tid);
        return;
    }
    if (!a.flags) return;
    const uint32_t c = (tile - 1) * sp::kHcThreads + tid;
    emit_hc(a,m,c,tmp->raw[m][c],row->inv_rms);
}
#endif
#if !defined(VJ_DS41_VERIFY_HC_MIX_M)
namespace {
__device__ __forceinline__ void emit_hc(const sp::HcArgs& a, uint32_t m, uint32_t c, float raw, float iv) {
    const uint32_t lane = c & 31u, blk = c / 32;
    float y = raw * iv;
    if (a.norm_w) raw = y = y * vjgc<float>(a.norm_w)[c];
    if (a.y) vjg<float>(a.y)[m*D+c] = y;
    if (a.ybf16) vjg<uint16_t>(a.ybf16)[m*D+c] = vjf::f2bf(y);
    if (a.yq8 || a.yq1) {
        float amax = fabsf(raw);
        amax = fmaxf(amax,xor32<16>(amax)); amax = fmaxf(amax,xor32<8>(amax));
        amax = fmaxf(amax,xor32<4>(amax)); amax = fmaxf(amax,xor32<2>(amax));
        amax = fmaxf(amax,xor32<1>(amax));
        const float d0 = vjf::q8_scale(amax), d = a.norm_w ? d0 : d0 * iv;
        const int8_t code = vjf::q8_code(raw, amax);
        if (a.yq8) vjg<int8_t>(a.yq8)[m*D+c] = code;
        if (a.yq8s && !lane) vjg<float>(a.yq8s)[m*(D/32)+blk] = d;
        if (a.yq1) {
            const auto o = vjg<Q8_1>(a.yq1) + m*(D/32)+blk;
            o->qs[lane] = code;
            int32_t sum = code;
            sum += xor32<16>(sum); sum += xor32<8>(sum); sum += xor32<4>(sum); sum += xor32<2>(sum); sum += xor32<1>(sum);
            if (!lane) { o->d = vjf::f2h(d); o->s = vjf::f2h(d * static_cast<float>(sum)); }
        }
    }
}
} // namespace
#endif
