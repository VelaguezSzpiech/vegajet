// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_CSA_PART 3
#define VJ_SOL_CSA
#include "vj_ds41_csa.hip"
#include "vj_ds41_csa_attn_ultra_wave.hiph"
#include "vj_ds41_raw_sol.hpp"

// Four independent WGs/head: one per original online-softmax chain. Each
// wave computes one full score, then the WG consumes the four scores in
// order. Never regroup online updates (including holes in the selection).
template<bool Fused>
__device__ __forceinline__ bool sol_head(vjds41spec::MlaLatentArgs a) {
    using namespace vjds41spec;
    using G = float __attribute__((address_space(1)));
    using F2 = float __attribute__((ext_vector_type(2)));
    using G2 = F2 __attribute__((address_space(1)));
    using G4 = const float4 __attribute__((address_space(1)));
    const vjsol::Drain drain;
    const unsigned local = blockIdx.x / 4, plane = blockIdx.x % 4, tid = threadIdx.x, lane = tid % 64;
    const unsigned h0 = csa_head0(a), lh = csa_local_heads(a), head = h0 + local;
    const unsigned nl = (a.flags >> kMlaClearLeftShift) & kMlaClearCountMask;
    const unsigned nr = (a.flags >> kMlaClearRightShift) & kMlaClearCountMask;
    unsigned cv = 0;
    if (!csa_validate_args(a, &cv) || !a.os || !(a.flags & kMlaFlagBf16Out) || (!Fused && gridDim.x != lh * 4) || a.pos > 512 ||
        cv > 512 || nl > h0 || nr > a.heads - h0 - lh || nl + nr > lh) {
        if (a.status && !tid && !blockIdx.x) *reinterpret_cast<csa_gu32*>(a.status) = 1;
        return false;
    }
    __shared__ float lut[256], scale[256], fp4[16], scores[4];
    __shared__ float2 values[4][256];
    __shared__ unsigned valid[4], last;
    const unsigned wave = csa_ultra_uniform(tid / 64);
    const auto q = reinterpret_cast<G4*>(a.qh) + local * 128 + lane * 2;
    const float4 x = q[0], y = q[1];
    const float qr[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
    lut[tid] = csa_e4m3_scaled8(tid);
    scale[tid] = vj_csa::e8m0_dec(uint8_t(tid)) * 256.f;
    if (tid < 16) fp4[tid] = vj_csa::e2m1_dec(tid);
    const unsigned lo = a.pos < 127 ? 127 - a.pos : 0, end = 128 + min(cv, a.n_sel);
    float m = -1e30f, l = 0.f;
    F2 acc{};
    __syncthreads();
#pragma nounroll
    for (unsigned base = vjsol::plane_start(lo, plane); base < end; base += 16) {
        const unsigned t = base + 4 * wave;
        bool live = t < end;
        float kv[8];
        if (t < 128) {
            const unsigned slot = (a.pos + 1 + t) & 127;
            csa_load_window8_verify(reinterpret_cast<csa_gcu8*>(a.win) + slot * a.win_stride, lane, lut, scale, kv);
        } else if (live) {
            const int idx = (cv <= a.n_sel) ? int(t - 128) : csa_ultra_uniform(reinterpret_cast<csa_gci32*>(a.sel)[t - 128]);
            live = unsigned(idx) < cv;
            if (live)
                csa_load_row8(reinterpret_cast<csa_gcu8*>(a.cmp) + unsigned(idx) * a.cmp_stride, false, lane, lut, fp4,
                              kv);
        }
        if (!lane) valid[wave] = live;
        if (live) {
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                dot += qr[j] * kv[j];
            const float s = csa_ultra_sum64(dot) * a.softmax_scale;
            if (!lane) scores[wave] = s;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                values[wave][4 * lane + j] = {kv[2 * j], kv[2 * j + 1]};
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < 4; ++j)
            if (valid[j]) {
                const float s = scores[j];
                const auto v = values[j][tid];
                if (s > m) {
                    const float al = csa_exp_le0(m - s);
                    l = l * al + 1.f;
                    acc.x = acc.x * al + v.x;
                    acc.y = acc.y * al + v.y;
                    m = s;
                } else {
                    const float w = csa_exp_le0(s - m);
                    l += w;
                    acc.x += w * v.x;
                    acc.y += w * v.y;
                }
            }
        __syncthreads();
    }
    auto planes = reinterpret_cast<G*>(a.os) + local * 4 * vjsol::kPlaneWords;
    auto dst = planes + plane * vjsol::kPlaneWords;
    __builtin_nontemporal_store(acc, reinterpret_cast<G2*>(dst) + tid);
    if (!tid) {
        dst[512] = m;
        dst[513] = l;
    }
    __threadfence();
    __syncthreads();
    auto count = reinterpret_cast<csa_gu32*>(a.os + vjsol::kCsaCount) + local * 16;
    if (!tid) last = __hip_atomic_fetch_add(count, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == 3;
    __syncthreads();
    if (!last) return false;
    __threadfence();
    F2 part[4];
#pragma unroll
    for (int j = 0; j < 4; ++j)
        part[j] = __builtin_nontemporal_load(reinterpret_cast<G2*>(planes + j * vjsol::kPlaneWords) + tid);
    __shared__ float alpha[4], den;
    if (!tid) {
        float mx = planes[512];
        for (int j = 1; j < 4; ++j) {
            const float v = planes[j * vjsol::kPlaneWords + 512];
            if (v > mx) mx = v;
        }
        float sum = 0;
        for (int j = 0; j < 4; ++j) {
            const auto v = planes + j * vjsol::kPlaneWords;
            const float al = csa_exp_le0(v[512] - mx);
            alpha[j] = al;
            sum += v[513] * al;
        }
        den = sum + csa_exp_le0(reinterpret_cast<csa_gcf32*>(a.sink)[head] - mx);
        __hip_atomic_store(count, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    const auto output = [&](float a0, float a1, float a2, float a3) {
        const float u = fmaf(a1, alpha[1], a0 * alpha[0]);
        const float v = fmaf(a3, alpha[3], a2 * alpha[2]);
        return vj_csa::bf16_round((u + v) / den);
    };
    float u = output(part[0].x, part[1].x, part[2].x, part[3].x);
    float v = output(part[0].y, part[1].y, part[2].y, part[3].y);
    if (tid >= 224) {
        float sn, cs, rx, ry;
        vj_csa::sincosf_local(float(a.pos) * reinterpret_cast<csa_gcf32*>(a.rope)[tid - 224], &sn, &cs);
        vj_csa::rope_pair(u, v, cs, sn, -1, &rx, &ry);
        u = rx;
        v = ry;
    }
    auto out = reinterpret_cast<csa_gu32*>(a.oq);
    out[head * 256 + tid] = uint32_t(vj_csa::f32_to_bf16(u)) | (uint32_t(vj_csa::f32_to_bf16(v)) << 16);
    if (Fused) {
        // Clear within the publishing group, not from an unrelated head.
        if (!local) for (unsigned j = 0; j < nl; ++j) out[(h0 - nl + j) * 256 + tid] = 0;
        if (local + 1 == lh) for (unsigned j = 0; j < nr; ++j) out[(h0 + lh + j) * 256 + tid] = 0;
    } else if (local < nl + nr) out[((local < nl ? h0 - nl : h0 + lh - nl) + local) * 256 + tid] = 0;
    return true;
}

extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_sol_csa(vjds41spec::MlaLatentArgs a) {
    sol_head<false>(a);
}

#define VJ_WOA_TILE_ONLY
#include "vj_ds41_raw_strip.hip"
#undef VJ_WOA_TILE_ONLY
#include "vj_ds41_sol_csa_woa.hip"
