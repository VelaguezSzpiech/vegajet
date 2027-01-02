// SPDX-License-Identifier: AGPL-3.0-only
// Far decode only. One group owns a complete head, so the two projections
// meet in LDS, not in a global counter. No scan or exchange changes.
#include "ops/kernels/hy41/vj_hy41_attn_common.hiph"
#include "core/hy41_far.hpp"
using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;

extern "C" __global__ __launch_bounds__(1024, 1) void vj_hy41_far_query(far::QueryKA) {
    static_assert(kDim == 3072 && kQRank == 1024 && kIdxHeads == 16 && kIdxDim == 128 && kBins == 1024);
    const Args<far::QueryKA> a;
    const uint32_t id = __builtin_amdgcn_workgroup_id_x(), h = id % kIdxHeads, m = id / kIdxHeads;
    const uint32_t t = __builtin_amdgcn_workitem_id_x(), w = __builtin_amdgcn_readfirstlane(t >> 6), lane = t & 63;
    const uint32_t at = lane * 16;
    const uint64_t tmp = a->row[m].tmp;
    __shared__ float norm[1024], part[4][128], weight;
    if (!w) {
        float x[16], ss = 0;
        UN for (int j = 0; j < 4; ++j) {
            f4 y = ld<f4>(a->row[m].qa + 4 * at + 16 * j);
            UN for (int i = 0; i < 4; ++i) { x[j*4+i] = y[i]; ss = __builtin_fmaf(y[i], y[i], ss); }
        }
        const float inv = 1.f / __builtin_sqrtf(wave_sum(ss) * (1.f / kQRank) + kRmsEps);
        UN for (int i = 0; i < 16; ++i) norm[at+i] = x[i] * inv * gp<const float>(a->norm)[at+i];
    }
    __syncthreads();
    if (!w) {
        // vj_hy41_dense FP32, including its ascending XOR tree (not wave_sum).
        const auto x = gp<const float>(a->row[m].x), p = gp<const float>(a->proj) + h*kDim;
        float s = 0;
        #pragma unroll 8
        for (uint32_t i = lane; i < kDim; i += 64) s += p[i] * x[i];
        s += vjlane::xr<1>(s); s += vjlane::xr<2>(s); s += vjlane::xr<4>(s);
        s += vjlane::xr<8>(s); s += vjlane::xr<16>(s); s += vjlane::xr<32>(s);
        if (!lane) weight = s;
    } else {
        float x[16]; UN for (int i = 0; i < 16; i++) x[i] = norm[at+i];
        #pragma unroll 1
        for (uint32_t i = w-1; i < kIdxDim; i += 15) {
            const uint64_t row = a->qb + (h*kIdxDim+i)*q8_stride(kQRank);
            const q16 q = ld_q16(row + at);
            const float d = float(ld<_Float16>(row + kQRank + (at / 32) * 2));
            float v = 0; UN for (int j = 0; j < 4; ++j) v = dot4(q[j], x+4*j, v);
            v = sum16(v*d);
            if ((lane & 15) == 15) part[lane >> 4][i] = v;
        }
    }
    __syncthreads();
    if (!h && !t) gp<uint32_t>(tmp)[kXP+kPT] = 0;
    if (h < 2) gp<uint32_t>(tmp)[(h ? kXHist : kXQr)+t] = 0;
    if (!w) {
        const auto sum = [&](uint32_t i) { return (part[0][i]+part[1][i]) + (part[2][i]+part[3][i]); };
        const float q0 = sum(lane), x = sum(64+lane), q1 = rotated(x, vjlane::xr<1>(x), a->row[m].rope, lane);
        const uint32_t off = kXQ + h*kIdxDim + lane;
        gp<float>(tmp)[off] = q0; gp<float>(tmp)[off+64] = q1;
        const float top = wave_max(fmaxf(fabsf(q0), fabsf(q1))), scale = top > 0 ? top / 127.f : 1.f;
        const float r0 = rintf(q0/scale), r1 = rintf(q1/scale), d0 = q0-r0*scale, d1 = q1-r1*scale;
        const float wt = weight * (1.f / __builtin_sqrtf(float(kIdxHeads * kIdxDim)));
        const float A = fabsf(wt) * __builtin_sqrtf(wave_sum(q0*q0+q1*q1)), B = fabsf(wt) * __builtin_sqrtf(wave_sum(d0*d0+d1*d1));
        uint32_t lo = (uint32_t(int(r0)) & 255u) << (8 * (lane & 3)), hi = (uint32_t(int(r1)) & 255u) << (8 * (lane & 3));
        lo |= vjlane::xr<1>(lo); lo |= vjlane::xr<2>(lo); hi |= vjlane::xr<1>(hi); hi |= vjlane::xr<2>(hi);
        if (!(lane & 3)) { gp<uint32_t>(tmp)[kXQ8+h*32+lane/4] = lo; gp<uint32_t>(tmp)[kXQ8+h*32+16+lane/4] = hi; }
        if (!lane) {
            gp<float>(tmp)[kXP+kPW+h] = wt; gp<float>(tmp)[kXP+kPS+h] = wt*scale;
            gp<float>(tmp)[kXCnt+h] = A; gp<float>(tmp)[kXCnt+64+h] = B; gp<float>(tmp)[kXCnt+32+h] = wt < 0 ? -A : A;
        }
    }
}
