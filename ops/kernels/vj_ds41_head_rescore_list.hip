// SPDX-License-Identifier: AGPL-3.0-only
// Standalone DS41 scalar-head side launch. No partials, peers or selection:
// WG 256, grid_x = 256 * ceil(n_cands / 8) workitems, Y = Z = 1.
// IDs are shard-local, not global. Preserve order and duplicates. Never truncate
// a longer list: split it on the host. Use the same frozen inputs as the head.
#define VJ_DS41_HEAD_NO_KERNEL 1
#include "ops/kernels/vj_ds41_head.hip"
#undef VJ_DS41_HEAD_NO_KERNEL

#include "ops/kernels/vj_ds41_head_rescore_list.hpp"

namespace vjds41list {
namespace h = vjds41head;

#if VJ_HEAD_CPU
struct Words { uint32_t x, y, z, w; };
inline int dot8(uint32_t w, uint32_t x, int d) {
    auto s4 = [](uint32_t u) { return int((u & 15u) ^ 8u) - 8; };
    for (unsigned j = 0; j < 8; ++j) d += s4(w >> (4 * j)) * s4(x >> (4 * j));
    return d;
}
#else
using Words = uint4;
VJ_HEAD_DEV int dot8(uint32_t w, uint32_t x, int d) {
    return __builtin_amdgcn_sdot8(int(w), int(x), d, false);
}
#endif

// Four Q8 codes -> two 16-bit streams. Unlike the scalar head's sdot4
// (bias W by 8, subtract 8*sum(Q)), sdot8 takes two *signed* nibble inputs.
// Bias the low Q nibble instead: Q = 16*s4(Q>>4) + s4((Q&15)^8) - (-8).
// This is an integer identity for every Q8 code, not an A4 requantization.
VJ_HEAD_DEV uint32_t planes(uint32_t q) {
    return (q & 15u) | ((q & 240u) << 12);
}
VJ_HEAD_DEV uint32_t pack4(int a, int b, int c, int d) {
    return (planes(a) | (planes(b) << 4) | (planes(c) << 8) | (planes(d) << 12)) ^ 0x8888u;
}
VJ_HEAD_DEV uint32_t low8(uint32_t a, uint32_t b) { return (a & 0xffffu) | (b << 16); }
VJ_HEAD_DEV uint32_t high8(uint32_t a, uint32_t b) { return (a >> 16) | (b & 0xffff0000u); }
VJ_HEAD_DEV int dot32(Words w, Words x) {
    int d = dot8(w.x, x.x, 0);
    d = dot8(w.y, x.y, d);
    d = dot8(w.z, x.z, d);
    return dot8(w.w, x.w, d);
}
VJ_HEAD_DEV int block_dot(Words w, Words lo, Words hi) {
    const uint32_t m = 0x88888888u;
    return 16 * dot32(w, hi) + dot32(w, lo) - dot32(w, Words{m, m, m, m});
}
// Mirror the scalar head's paired b,b+32 loads plus tail in FMA order.
VJ_HEAD_DEV float lane(uint32_t sub, const Words* w, const uint32_t* s,
                       const Words* lo, const Words* hi, const float* xd) {
    float acc = 0.f;
#if !VJ_HEAD_CPU
    #pragma unroll
#endif
    for (int k = 0; k < 5; ++k) {
        const uint32_t b = sub + 32u * k;
#if VJ_HEAD_CPU
        const float scale = h::f16_to_f32(uint16_t(s[k]));
#else
        const float scale = h::h2f(s[k]);
#endif
        acc = fmaf(float(block_dot(w[k], lo[b], hi[b])), scale * xd[b], acc);
    }
    return acc;
}
VJ_HEAD_DEV int quant(float x, float id) {
#if VJ_HEAD_CPU
    const int q = int(nearbyintf(x * id));
#else
    const int q = __float2int_rn(x * id);
#endif
    return q > 127 ? 127 : (q < -127 ? -127 : q);
}

#if !VJ_HEAD_CPU
// Eight lanes per Q8 block, four consecutive columns per lane. Max over
// finite magnitudes is independent of grouping. Issue 3+2 vector pairs in
// two bursts to bound the number of live inputs; LLVM owns all load waits.
template<int N>
VJ_HEAD_DEV void stage(uint32_t t, float inv, h::SRD sx, h::SRD sg, bool gamma,
                       uint4* lo, uint4* hi, float* xd) {
    float4 v[N], g[N];
    #pragma unroll
    for (int k = 0; k < N; ++k) {
        const uint32_t off = (t + 256u * k) * 16u;
        v[k] = __builtin_bit_cast(float4, h::ld128_stream(sx, off));
    }
    #pragma unroll
    for (int k = 0; k < N; ++k) {
        const uint32_t off = (t + 256u * k) * 16u;
        g[k] = gamma ? __builtin_bit_cast(float4, h::ld128_stream(sg, off)) : make_float4(1, 1, 1, 1);
    }
    __builtin_amdgcn_sched_barrier(0);
    #pragma unroll
    for (int k = 0; k < N; ++k) {
        const uint32_t b = (t >> 3) + 32u * k;
        const float vx = (v[k].x * inv) * g[k].x;
        const float vy = (v[k].y * inv) * g[k].y;
        const float vz = (v[k].z * inv) * g[k].z;
        const float vw = (v[k].w * inv) * g[k].w;
        float mx = fmaxf(fmaxf(fabsf(vx), fabsf(vy)), fmaxf(fabsf(vz), fabsf(vw)));
        mx = fmaxf(mx, h::swz32<0x101F>(mx));
        mx = fmaxf(mx, h::swz32<0x081F>(mx));
        mx = fmaxf(mx, h::swz32<0x041F>(mx));
        const float id = mx > 0.f ? 127.f / mx : 0.f;
        const uint32_t p = pack4(quant(vx, id), quant(vy, id), quant(vz, id), quant(vw, id));
        const uint32_t next = __shfl_xor(p, 1, 32);
        if (!(t & 1u)) {
            reinterpret_cast<uint32_t*>(&lo[b])[(t & 7u) >> 1] = low8(p, next);
            reinterpret_cast<uint32_t*>(&hi[b])[(t & 7u) >> 1] = high8(p, next);
        }
        if (!(t & 7u)) xd[b] = mx * (1.f / 127.f);
    }
}

extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_head_rescore_list(const Args a) {
    __shared__ uint4 lo[kBlocks], hi[kBlocks];
    __shared__ float xd[kBlocks];
    const uint32_t t = threadIdx.x, sub = t & 31u;
    const uint32_t i = blockIdx.x * 8u + (t >> 5);
    // Keep every byte of both planes inside make_srd's signed 31-bit range.
    if (!a.x || !a.w || !a.ws || !a.cand_ids || !a.out_scores || a.dim != kDim ||
        !a.n_cands || a.n_cands > kLimit || !a.rows || a.rows > 0x7fffffffu / (kDim / 2) ||
        gridDim.x != (a.n_cands + 7u) / 8u || blockDim.x != 256u) return;

    // Prefetch a valid slot even on the padded half-waves. No lane exits
    // before staging: those half-waves still own live activation blocks.
    const uint32_t slot = i < a.n_cands ? i : 0u;
    const uint32_t r = __builtin_nontemporal_load(reinterpret_cast<h::GPCU>(a.cand_ids) + slot);
    const h::GPCF x = reinterpret_cast<h::GPCF>(a.x);
    float ss = 0.f;
    #pragma unroll 1
    for (uint32_t c = 0; c < kDim; c += 512u) {
        float v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __builtin_nontemporal_load(x + c + (t & 63u) + 64u * k);
        #pragma unroll
        for (int k = 0; k < 8; ++k) ss = fmaf(v[k], v[k], ss);
    }
    const float inv = rsqrtf(h::wave_sum64(ss) / float(a.dim) + a.eps);
    const h::SRD sx = h::make_srd(a.x), sg = h::make_srd(a.gamma ? a.gamma : a.x);
    stage<3>(t, inv, sx, sg, a.gamma != 0, lo, hi, xd);
    stage<2>(t + 768, inv, sx, sg, a.gamma != 0, lo, hi, xd);
    __syncthreads();
    if (i < a.n_cands) {
        float score = h::as_f32(0x7fc00000u); // bad ID: rejected by certified_head::rescan
        if (r < a.rows) {
            const h::SRD sw = h::make_srd(a.w), ssr = h::make_srd(a.ws);
            // LLVM widens __umul24 with this constant stride. Both operands
            // fit u24 by the SRD bound above; keep the native address op.
            uint32_t rb;
            asm("v_mul_u32_u24 %0, %1, %2" : "=v"(rb) : "s"(kBlocks), "v"(r));
            uint4 w[5];
            uint32_t s[5];
            #pragma unroll
            for (int k = 0; k < 5; ++k) {
                const uint32_t off = rb + sub + 32u * k;
                w[k] = h::ld128_stream(sw, off * 16u);
                s[k] = h::ld16_stream(ssr, off * 2u);
            }
            __builtin_amdgcn_sched_barrier(0);
            score = h::warp32_sum(lane(sub, w, s, lo, hi, xd));
        }
        if (sub == 0) reinterpret_cast<h::GPF>(a.out_scores)[i] = score;
    }
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
}
#endif
} // namespace vjds41list
