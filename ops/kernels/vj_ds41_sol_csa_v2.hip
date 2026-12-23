// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_CSA_PART 3
#define VJ_SOL_CSA
#define VJ_CSA_V2_ROWS 2
#include "vj_ds41_csa.hip"
#include "vj_ds41_csa_attn_ultra_wave.hiph"
#include "vj_ds41_raw_sol.hpp"

// Batched-load SOL CSA (opt-in via VJ_DS41_SOL_CSA_V2=1). Grid and merge are those of vj_ds41_sol_csa
// (4 WGs/head x 256); only the candidate loop differs. Never regroup the online updates.
// csa_ultra_sum64 with the last fold done by two readlanes: both 32-lane halves already hold one value each.
__device__ __forceinline__ float csa_v2_sum64(float v) {
    v += vjmla::swz<0x401F>(v);
    v += vjmla::swz<0x201F>(v);
    v += vjmla::swz<0x101F>(v);
    v += vj_csa::u2f(__builtin_amdgcn_mov_dpp(vj_csa::f2u(v), 0x4e, 15, 15, false));
    v += vj_csa::u2f(__builtin_amdgcn_mov_dpp(vj_csa::f2u(v), 0xb1, 15, 15, false));
    return vj_csa::u2f(__builtin_amdgcn_readlane(vj_csa::f2u(v), 0)) + vj_csa::u2f(__builtin_amdgcn_readlane(vj_csa::f2u(v), 32));
}
__device__ __forceinline__ bool csa_v2_head(vjds41spec::MlaLatentArgs a) {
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
    if (!csa_validate_args(a, &cv) || !a.os || !(a.flags & kMlaFlagBf16Out) || gridDim.x != lh * 4 || a.pos > 512 ||
        cv > 512 || nl > h0 || nr > a.heads - h0 - lh || nl + nr > lh) {
        if (a.status && !tid && !blockIdx.x) *reinterpret_cast<csa_gu32*>(a.status) = 1;
        return false;
    }
    // Chunk = 4 waves x kRows consecutive candidates of this plane. The next chunk's rows are requested
    // before the current one is computed. Decode, score and exp() run once per row; the ordered online
    // update that every thread repeats is then one LDS read and two multiply-adds.
    constexpr unsigned kRows = VJ_CSA_V2_ROWS, kChunk = 4 * kRows;
    __shared__ float tab[256 + 16], scale[256], scores[kChunk], coef[kChunk];
    __shared__ float2 values[kChunk][256];
    __shared__ unsigned grow, last;
    const unsigned wave = csa_ultra_uniform(tid / 64);
    const auto q = reinterpret_cast<G4*>(a.qh) + local * 128 + lane * 2;
    __shared__ float4 qs[64][2];
    { const float4 x = q[0], y = q[1]; if (!wave) { qs[lane][0] = x; qs[lane][1] = y; } }
    cv = csa_ultra_uniform(cv);
    const unsigned lo = a.pos < 127 ? 127 - a.pos : 0, end = 128 + min(cv, a.n_sel);
    float m = -1e30f, l = 0.f;
    F2 acc{};
    using U2 = uint32_t __attribute__((ext_vector_type(2)));
    const auto srd = [](uint64_t va) {
        const uint64_t u = uint64_t(csa_ultra_uniform(uint32_t(va))) | (uint64_t(csa_ultra_uniform(uint32_t(va >> 32))) << 32);
        return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), short(0), 0x7FFFFFFF, 0x00027000);
    };
    const auto srd_win = srd(a.win), srd_cmp = srd(a.cmp);
    const uint32_t vo8 = lane * 8, vo4 = lane * 4, vs4 = 512 + (lane >> 2), vs2 = 256 + (lane >> 1);
    struct Batch { uint32_t w0[kRows], w1[kRows], sc[kRows]; unsigned live; };
    const auto issue = [&](Batch& b, unsigned base) {
        b.live = 0;
#pragma unroll
        for (unsigned r = 0; r < kRows; ++r) {
            const unsigned t = base + 4 * (wave + 4 * r);
            const bool win = t < 128;
            unsigned idx = 0;
            bool on = t < end;
            if (!win && on) {
                idx = (cv <= a.n_sel) ? t - 128 : csa_ultra_uniform(reinterpret_cast<csa_gci32*>(a.sel)[t - 128]);
                on = idx < cv;
                if (!on) idx = 0;
            }
            const uint32_t so = csa_ultra_uniform(win ? ((a.pos + 1 + t) & 127) * a.win_stride : idx * a.cmp_stride);
            const auto rs = win ? srd_win : srd_cmp;
            const U2 w = __builtin_bit_cast(U2, __builtin_amdgcn_raw_buffer_load_b64(rs, win ? vo8 : vo4, so, 0));
            b.live |= unsigned(on) << r;
            b.w0[r] = w.x;
            b.w1[r] = w.y;
            b.sc[r] = __builtin_amdgcn_raw_buffer_load_b8(rs, win ? vs4 : vs2, so, 0);
        }
    };
    unsigned base = vjsol::plane_start(lo, plane);
    Batch cur, nxt;
    issue(cur, base);
    tab[tid] = csa_e4m3_scaled8(tid);
    scale[tid] = vj_csa::e8m0_dec(uint8_t(tid)) * 256.f;
    if (tid < 16) tab[256 + tid] = vj_csa::e2m1_dec(tid);
    __syncthreads();
#pragma nounroll
    for (; base < end; base += 4 * kChunk) {
        const bool more = base + 4 * kChunk < end;
        if (more) issue(nxt, base + 4 * kChunk);
        uint32_t pv = wave * 2048 + lane * 32;
        asm volatile("" : "+v"(pv));
        const auto vb = (__attribute__((address_space(3))) uint8_t*)(&values[0][0]);
#pragma unroll
        for (unsigned r = 0; r < kRows; ++r) {
            const unsigned i = wave + 4 * r, t = base + 4 * i;
            if (!(cur.live >> r & 1u)) {
                if (!lane) scores[i] = -__builtin_inff();
#pragma unroll
                for (int j = 0; j < 4; ++j)
                    *(__attribute__((address_space(3))) F2*)(vb + pv + r * 8192 + j * 8) = F2{-0.f, -0.f};
                continue;
            }
            float kv[8];
            if (t < 128) {
                const float b = scale[cur.sc[r]];
#pragma unroll
                for (unsigned j = 0; j < 4; ++j) {
                    kv[j] = tab[(cur.w0[r] >> (8 * j)) & 255] * b;
                    kv[4 + j] = tab[(cur.w1[r] >> (8 * j)) & 255] * b;
                }
            } else {
                const float b = tab[cur.sc[r]] * 256.f;
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) kv[j] = tab[256 + ((cur.w0[r] >> (4 * j)) & 15)] * b;
            }
            const float4 x = qs[lane][0], y = qs[lane][1];
            const float qr[8] = {x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                dot += qr[j] * kv[j];
            const float s = csa_v2_sum64(dot) * a.softmax_scale;
            if (!lane) scores[i] = s;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                *(__attribute__((address_space(3))) F2*)(vb + pv + r * 8192 + j * 8) = F2{kv[2 * j], kv[2 * j + 1]};
        }
        __syncthreads();
        // The first wave turns ordered scores into updates: grow -> acc*c + v, else acc + c*v. All scores are
        // read before the walk; -|s-m| is both exponents, so the chain is branch-free ALU.
        // Dead rows hold s = -inf: c = 0, and their values are -0.0, so acc + 0*(-0.0) is exactly acc.
        if (tid < 64) {
            float sv[kChunk], cf[kChunk];
            uint32_t ps = 0;
            asm volatile("" : "+v"(ps));
            const auto sb = (__attribute__((address_space(3))) uint8_t*)(&scores[0]);
#pragma unroll
            for (unsigned i = 0; i < kChunk; ++i) sv[i] = *(__attribute__((address_space(3))) float*)(sb + ps + i * 4);
            unsigned g = 0;
#pragma unroll
            for (unsigned i = 0; i < kChunk; ++i) {
                const float s = sv[i];
                const bool up = s > m;
                const float c = csa_exp_le0(-fabsf(s - m));
                l = up ? fmaf(l, c, 1.f) : l + c;
                m = up ? s : m;
                g |= unsigned(up) << i;
                cf[i] = c;
            }
            if (!lane) {
#pragma unroll
                for (unsigned i = 0; i < kChunk; ++i) coef[i] = cf[i];
                grow = g;
            }
        }
        __syncthreads();
        const unsigned gm = csa_ultra_uniform(grow);
        uint32_t pt = tid * 8, p0 = 0;
        asm volatile("" : "+v"(pt), "+v"(p0));
        const auto fb = (__attribute__((address_space(3))) uint8_t*)(&coef[0]);
#pragma unroll
        for (unsigned h = 0; h < kChunk; h += 4) {
            F2 vv[4];
            float cc[4];
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                vv[i] = *(__attribute__((address_space(3))) F2*)(vb + pt + (h + i) * 2048);
                cc[i] = *(__attribute__((address_space(3))) float*)(fb + p0 + (h + i) * 4);
            }
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const bool up = gm >> (h + i) & 1u;
                acc.x = fmaf(up ? acc.x : vv[i].x, cc[i], up ? vv[i].x : acc.x);
                acc.y = fmaf(up ? acc.y : vv[i].y, cc[i], up ? vv[i].y : acc.y);
            }
            asm volatile("" : "+v"(acc.x), "+v"(acc.y));
        }
        __syncthreads();
        cur = nxt;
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
    if (local < nl + nr) out[((local < nl ? h0 - nl : h0 + lh - nl) + local) * 256 + tid] = 0;
    return true;
}


extern "C" __global__ __launch_bounds__(256, 6) void vj_ds41_sol_csa_v2(vjds41spec::MlaLatentArgs a) {
    csa_v2_head(a);
}
