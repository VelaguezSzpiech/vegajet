// Hy4.1 batched prefill: attention half and hyper connections for groups of 32 tokens. FP32, same formulas as ops/kernels/vj_hy41_step.hip.
// Activations are [group][column][32]. Products with the matrices of the heads are vj_hy41_pre_gemm_q8 (one matrix per head).
//   query:  qa [G][1024][32] -> qr;  kv [G][576][32] -> cache rows of the tokens (fp16: latent 512, rotary key 64)
//   turn:   q [G][nh][256][32], columns 192..255 -> qh [G][nh][576][32], rows 512..575
//   score:  64 positions per wave, all 32 tokens: e = exp(s - m), m = largest score of the wave (per token); the wave that arrives last at
//           (group, head) forms f = exp(m - top) / (sum of all + sink)
//   values: 64 of the 512 latent columns per wave: lat = sum over the waves of f * sum e * V
//   gate:   o = values * sigmoid(gate);  site: closes one hyper connection and opens the next
#include "vj_hy41_prefill_common.hiph"
#define VJ_FI __device__ __forceinline__
#define VJ_WG(n) __attribute__((amdgpu_flat_work_group_size(n, n)))
typedef float VjF2 __attribute__((ext_vector_type(2)));
typedef float VjF16 __attribute__((ext_vector_type(16)));
typedef const __attribute__((address_space(4))) VjF16* VjScalarPtr;
VJ_FI uint32_t vj_f2h(float v) { const _Float16 h = (_Float16)v; uint16_t b; __builtin_memcpy(&b, &h, 2); return b; }
VJ_FI float vj_rinv(float x) { return 1.f / sqrtf(x); }
VJ_FI float vj_sigm(float x) { return 1.f / (1.f + expf(-x)); }
// Cache cell of (position, value): window ring [pos % 1024][576], sparse tiles [pos / 4][576][4] (positions below kMirrored only)
VJ_FI uint64_t vj_cell(uint32_t pos, uint32_t d, uint32_t sparse) { return sparse ? ((uint64_t)(pos >> 2) * 576 + d) * 4 + (pos & 3) : (uint64_t)(pos & 1023) * 576 + d; }

// ---------------- query and cache row. grid x = G, 1024 threads: wave w, lane = half * 32 + token
struct VjHy41PreQueryArgs { uint64_t qa, kv, qa_norm, kv_norm, rope, cache, qr; uint32_t pos, sparse; };   // rope f32[N][32][2]
__shared__ float vj_sum[16][2][64];
VJ_FI float vj_total(uint32_t lane, int k) { float s = 0; const uint32_t t = lane & 31;
#pragma unroll
    for (int w = 0; w < 16; ++w) { s += vj_sum[w][k][t]; s += vj_sum[w][k][32 + t]; } return s; }
VJ_FI void vj_query_read(const VjHy41PreQueryArgs& a) {
    const uint32_t G = blockIdx.x, w = threadIdx.x >> 6, lane = threadIdx.x & 63, h = lane >> 5, t = lane & 31; float s0 = 0, s1 = 0;
    const uint64_t q = a.qa + (((uint64_t)G * 1024 + w * 64 + h * 32) * 32 + t) * 4, k = a.kv + (((uint64_t)G * 576 + w * 32 + h * 16) * 32 + t) * 4;
#pragma unroll
    for (int i = 0; i < 32; ++i) { const float v = vj_ld<float>(q + i * 128); s0 += v * v; }
#pragma unroll
    for (int i = 0; i < 16; ++i) { const float v = vj_ld<float>(k + i * 128); s1 += v * v; }
    vj_sum[w][0][lane] = s0; vj_sum[w][1][lane] = s1;
}
VJ_FI void vj_query_write(const VjHy41PreQueryArgs& a) {
    const uint32_t G = blockIdx.x, w = threadIdx.x >> 6, lane = threadIdx.x & 63, h = lane >> 5, t = lane & 31, pos = a.pos + G * 32 + t;
    const float qi = vj_rinv(vj_total(lane, 0) / 1024.f + 1e-5f), li = vj_rinv(vj_total(lane, 1) / 512.f + 1e-5f); const uint32_t c = w * 64 + h * 32, d = w * 32 + h * 16;
    const uint64_t j = (((uint64_t)G * 1024 + c) * 32 + t) * 4, l = a.kv + (((uint64_t)G * 576 + d) * 32 + t) * 4;
#pragma unroll
    for (int i = 0; i < 32; ++i) vj_st<float>(a.qr + j + i * 128, vj_ld<float>(a.qa + j + i * 128) * qi * vj_ld<float>(a.qa_norm + (c + i) * 4));
#pragma unroll
    for (int i = 0; i < 16; ++i) vj_st<uint16_t>(a.cache + vj_cell(pos, d + i, a.sparse) * 2, (uint16_t)vj_f2h(vj_ld<float>(l + i * 128) * li * vj_ld<float>(a.kv_norm + (d + i) * 4)));
    const uint32_t p = w * 2 + h; const uint64_t k = a.kv + (((uint64_t)G * 576 + 512 + 2 * p) * 32 + t) * 4; const VjF2 cs = vj_ld<VjF2>(a.rope + ((uint64_t)(G * 32 + t) * 64 + 2 * p) * 4);
    const float x = vj_ld<float>(k), y = vj_ld<float>(k + 128);
    vj_st<uint16_t>(a.cache + vj_cell(pos, 512 + 2 * p, a.sparse) * 2, (uint16_t)vj_f2h(x * cs[0] - y * cs[1])); vj_st<uint16_t>(a.cache + vj_cell(pos, 513 + 2 * p, a.sparse) * 2, (uint16_t)vj_f2h(y * cs[0] + x * cs[1]));
}
// ---------------- rotary part of the queries. grid nh x G, 64 threads
struct VjHy41PreTurnArgs { uint64_t q, rope, qh; uint32_t nh, pad; };
VJ_FI void vj_turn(const VjHy41PreTurnArgs& a) {
    const uint32_t G = blockIdx.y, lane = threadIdx.x, h = lane >> 5, t = lane & 31; const uint64_t g = (uint64_t)G * a.nh + blockIdx.x;
#pragma unroll
    for (int i = 0; i < 16; ++i) { const uint32_t p = 2 * (h * 16 + i); const uint64_t q = a.q + ((g * 256 + 192 + p) * 32 + t) * 4, o = a.qh + ((g * 576 + 512 + p) * 32 + t) * 4;
        const VjF2 cs = vj_ld<VjF2>(a.rope + ((uint64_t)(G * 32 + t) * 64 + p) * 4); const float x = vj_ld<float>(q), y = vj_ld<float>(q + 128); vj_st<float>(o, x * cs[0] - y * cs[1]); vj_st<float>(o + 128, y * cs[0] + x * cs[1]); }
}
// ---------------- scores. Positions of group g: first(g) .. first(g) + 64 W - 1; those a token must not see count nothing.
// Window: the 511 before the group's first token up to its last, W = 9. Sparse without selection (positions below 2048): from 0, W = the largest of the batch.
struct VjHy41PreScoreArgs { uint64_t qh, cache, sinks, e, mz, f, count; uint32_t pos, nh, W, sparse; };   // e [G][nh][64 W][32], mz [G][nh][W][2][32], f [G][nh][W][32], count [G][nh] zero
VJ_FI uint32_t vj_first(const VjHy41PreScoreArgs& a, uint32_t G) { const uint32_t p = a.pos + G * 32; return a.sparse || p < 512 ? 0 : p - 512; }   // p - 512 itself is seen by nobody: a multiple of 32
VJ_FI void vj_mac32(float* acc, float v, VjScalarPtr xp) {
    const VjF16 xa = xp[0], xc = xp[1];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] += v * xa[t];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[16 + t] += v * xc[t];
}
VJ_FI void vj_mac32_f(float* acc, const float* s, VjScalarPtr f) {   // acc[t] += s[t] * f[t]
    const VjF16 a = f[0], b = f[1];
#pragma unroll
    for (int t = 0; t < 16; ++t) { acc[t] += s[t] * a[t]; acc[16 + t] += s[16 + t] * b[t]; }
}
VJ_FI void vj_mac16(float* acc, float v, VjScalarPtr xp) {
    const VjF16 xa = xp[0];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] += v * xa[t];
}
VJ_FI void vj_mac16_f(float* acc, const float* s, VjScalarPtr f) {
    const VjF16 a = f[0];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] += s[t] * a[t];
}
constexpr float kVjUnseen = -1e30f;
VJ_FI void vj_score_dots_half(const VjHy41PreScoreArgs& a, float* s, uint32_t half) {
    const uint32_t G = blockIdx.y, h = blockIdx.x / a.W, w = blockIdx.x % a.W, first = vj_first(a, G), pos = first + w * 64 + threadIdx.x, p0 = a.pos + G * 32;
    uint64_t x = a.qh + ((uint64_t)G * a.nh + h) * 576 * 128 + half * 64;
#pragma unroll
    for (int t = 0; t < 16; ++t) s[t] = 0.f;
    if (pos < p0 + 32) {       // positions behind the batch may lie outside the cache
        const uint64_t row = a.cache + vj_cell(pos, 0, a.sparse) * 2;
#pragma nounroll
        for (uint32_t d = 0; d < 576; d += 8, x += 8 * 128) {
            const VjScalarPtr xp = (VjScalarPtr)x;
            if (a.sparse) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#ifndef VJ_EMU
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    vj_mac16(s, vj_h2f(vj_ld<uint16_t>(row + (d + i) * 8)), xp + 2 * i);
                }
            } else {
                const VjU4 q = vj_ld<VjU4>(row + d * 2);
#pragma unroll
                for (int i = 0; i < 8; ++i) {
#ifndef VJ_EMU
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    vj_mac16(s, vj_h2f(q[i >> 1] >> (16 * (i & 1))), xp + 2 * i);
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 16; ++t) { const uint32_t tok = half * 16 + t; s[t] = pos <= p0 + tok && (a.sparse || pos + 512 > p0 + tok) ? s[t] * (1.f / 16.f) : kVjUnseen; }
}
VJ_FI void vj_score_dots(const VjHy41PreScoreArgs& a, float* s) {
    vj_score_dots_half(a, s, 0);
    vj_score_dots_half(a, s + 16, 1);
}
VJ_FI void vj_score_store(const VjHy41PreScoreArgs& a, const float* e, const float* m, const float* z) {
    const uint32_t G = blockIdx.y, h = blockIdx.x / a.W, w = blockIdx.x % a.W, l = threadIdx.x; const uint64_t g = (uint64_t)G * a.nh + h, o = a.e + ((g * a.W + w) * 64 + l) * 128;
#pragma unroll
    for (int t = 0; t < 32; t += 4) vj_st<VjF4>(o + 4 * t, VjF4{e[t], e[t + 1], e[t + 2], e[t + 3]});
    if (l == 0) { const uint64_t q = a.mz + (g * a.W + w) * 256;
#pragma unroll
        for (int t = 0; t < 32; t += 4) { vj_st<VjF4>(q + 4 * t, VjF4{m[t], m[t + 1], m[t + 2], m[t + 3]}); vj_st<VjF4>(q + 128 + 4 * t, VjF4{z[t], z[t + 1], z[t + 2], z[t + 3]}); } }
}
VJ_FI void vj_score_join(const VjHy41PreScoreArgs& a) {   // lanes 0..31 = tokens
    const uint32_t t = threadIdx.x; if (t >= 32) return; const uint32_t h = blockIdx.x / a.W; const uint64_t g = (uint64_t)blockIdx.y * a.nh + h, q = a.mz + g * a.W * 256 + 4 * t;
    const float sink = vj_ld<float>(a.sinks + 4 * h); float top = sink, z = 0;
    for (uint32_t w = 0; w < a.W; ++w) top = fmaxf(top, vj_ld<float>(q + w * 256));
    for (uint32_t w = 0; w < a.W; ++w) z += vj_ld<float>(q + w * 256 + 128) * expf(vj_ld<float>(q + w * 256) - top);
    const float inv = 1.f / (z + expf(sink - top));
    for (uint32_t w = 0; w < a.W; ++w) vj_st<float>(a.f + ((g * a.W + w) * 32 + t) * 4, expf(vj_ld<float>(q + w * 256) - top) * inv);
}
// ---------------- weighted latents. grid x = nh * 8, y = G, 64 threads = latent columns
struct VjHy41PreValuesArgs { uint64_t cache, e, f, lat; uint32_t pos, nh, W, sparse; };
VJ_FI void vj_values(const VjHy41PreValuesArgs& a) {
    const uint32_t G = blockIdx.y, h = blockIdx.x >> 3, d = (blockIdx.x & 7) * 64 + threadIdx.x, p0 = a.pos + G * 32, first = a.sparse || p0 < 512 ? 0 : p0 - 512; const uint64_t g = (uint64_t)G * a.nh + h;
    const uint64_t o = a.lat + (g * 512 + d) * 128;
#pragma nounroll
    for (uint32_t half = 0; half < 2; ++half) {
        float acc[16];
#pragma unroll
        for (int t = 0; t < 16; ++t) acc[t] = 0.f;
        for (uint32_t w = 0; w < a.W; ++w) {
            if (first + w * 64 >= p0 + 32) break; float s[16];
#pragma unroll
            for (int t = 0; t < 16; ++t) s[t] = 0.f;
#pragma nounroll
            for (uint32_t b = 0; b < 64; b += 4) {
                const uint32_t pos = first + w * 64 + b; if (pos >= p0 + 32) break; const VjScalarPtr xp = (VjScalarPtr)(a.e + ((g * a.W + w) * 64 + b) * 128 + half * 64);
                float v[4];
                if (a.sparse) {
                    const VjU2 q = vj_ld<VjU2>(a.cache + vj_cell(pos, d, 1) * 2);
                    v[0] = vj_h2f(q[0]); v[1] = vj_h2f(q[0] >> 16); v[2] = vj_h2f(q[1]); v[3] = vj_h2f(q[1] >> 16);
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) v[i] = vj_h2f(vj_ld<uint16_t>(a.cache + vj_cell(pos + i, d, 0) * 2));
                }
#pragma unroll
                for (int i = 0; i < 4; ++i) {
#ifndef VJ_EMU
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    vj_mac16(s, v[i], xp + 2 * i);
                }
            }
            vj_mac16_f(acc, s, (VjScalarPtr)(a.f + (g * a.W + w) * 128 + half * 64));
        }
#pragma unroll
        for (int t = 0; t < 16; t += 4) vj_st<VjF4>(o + half * 64 + 4 * t, VjF4{acc[t], acc[t + 1], acc[t + 2], acc[t + 3]});
    }
}
// ---------------- o = v * sigmoid(gate), 1024 floats per group of 256
struct VjHy41PreGateArgs { uint64_t v, gate, o; };
VJ_FI void vj_gate(const VjHy41PreGateArgs& a) {
    const uint64_t i = ((uint64_t)blockIdx.x * 256 + threadIdx.x) * 16; const VjF4 v = vj_ld<VjF4>(a.v + i), g = vj_ld<VjF4>(a.gate + i);
    vj_st<VjF4>(a.o + i, VjF4{v[0] * vj_sigm(g[0]), v[1] * vj_sigm(g[1]), v[2] * vj_sigm(g[2]), v[3] * vj_sigm(g[3])});
}
// ---------------- hyper connections. grid x = G, 512 threads (1024 would leave 64 registers): wave w has columns 384 w .., lane = half * 32 + token
// part[c], more[c]: partial sums of card c, added card by card (0 + 1 + 2), so all cards get the same bits; 0 = none.
// mixes: 8 = open attn/ffn site; 4 = open head site (scale has 1 float, base has 4 floats); 0 = close only (before Engram).
struct VjHy41PreSiteArgs { uint64_t part[3], more[3], streams, post_norm, post, fn, scale, base, next_norm, out; uint32_t mixes, pad; };   // streams [G][4][3072][32], post [G][4][32], out [G][3072][32]
__shared__ float vj_mix[8][9][64];
VJ_FI float vj_mixsum(uint32_t lane, int k) { float s = 0; const uint32_t t = lane & 31;
#pragma nounroll
    for (int w = 0; w < 8; ++w) { s += vj_mix[w][k][t]; s += vj_mix[w][k][32 + t]; } return s; }
struct VjSiteAt { uint32_t G, w, lane, t, c; };
VJ_FI VjSiteAt vj_site_at() { const uint32_t l = threadIdx.x & 63, w = threadIdx.x >> 6; return {blockIdx.x, w, l, l & 31, w * 384 + (l >> 5) * 192}; }
VJ_FI float vj_site_y(const VjHy41PreSiteArgs& a, uint64_t o) {
    float y = 0;
#pragma unroll
    for (int k = 0; k < 3; ++k) if (a.part[k]) { float p = vj_ld<float>(a.part[k] + o); if (a.more[k]) p += vj_ld<float>(a.more[k] + o); y = k ? y + p : p; }
    return y;
}
VJ_FI void vj_site_1(const VjHy41PreSiteArgs& a) {          // norm of the sum
    const VjSiteAt s = vj_site_at(); float ss = 0; if (a.part[0] | a.part[1] | a.part[2])
#pragma nounroll
        for (int i = 0; i < 192; ++i) { const float y = vj_site_y(a, (((uint64_t)s.G * 3072 + s.c + i) * 32 + s.t) * 4); ss += y * y; }
    vj_mix[s.w][8][s.lane] = ss;
}
VJ_FI void vj_site_2(const VjHy41PreSiteArgs& a, float inv) {   // add to the streams, mixes of the next site
    const VjSiteAt s = vj_site_at(); const bool add = a.part[0] | a.part[1] | a.part[2]; float m[8] = {}, ss[4] = {};
#pragma nounroll
    for (int k = 0; k < 4; ++k) {
        const float w = add ? vj_ld<float>(a.post + ((uint64_t)s.G * 128 + k * 32 + s.t) * 4) * inv : 0.f;
#pragma nounroll
        for (int i = 0; i < 192; i += 4) {
            const uint64_t c = s.c + i, at = a.streams + ((((uint64_t)s.G * 4 + k) * 3072 + c) * 32 + s.t) * 4; float x[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) x[j] = vj_ld<float>(at + 128 * j);
            if (add) { const VjF4 g = vj_ld<VjF4>(a.post_norm + c * 4);
#pragma unroll
                for (int j = 0; j < 4; ++j) { x[j] += vj_site_y(a, (((uint64_t)s.G * 3072 + c + j) * 32 + s.t) * 4) * g[j] * w; vj_st<float>(at + 128 * j, x[j]); } }
            if (a.mixes) {
#pragma unroll
                for (int j = 0; j < 4; ++j) ss[j] += x[j] * x[j];
#pragma nounroll
                for (uint32_t q = 0; q < a.mixes; ++q) { const VjF4 f = vj_ld<VjF4>(a.fn + (q * 12288ull + k * 3072 + c) * 4); m[q] += f[0] * x[0] + f[1] * x[1] + f[2] * x[2] + f[3] * x[3]; }
            }
        }
    }
    if (a.mixes) {
#pragma unroll
        for (int q = 0; q < 8; ++q) vj_mix[s.w][q][s.lane] = m[q];
        vj_mix[s.w][8][s.lane] = (ss[0] + ss[1]) + (ss[2] + ss[3]);
    }
}
VJ_FI void vj_site_3(const VjHy41PreSiteArgs& a, float* pre) {  // weights
    const VjSiteAt s = vj_site_at(); const float inv = vj_rinv(vj_mixsum(s.lane, 8) / 12288.f + 1e-5f); const float sc0 = vj_ld<float>(a.scale);
#pragma nounroll
    for (int k = 0; k < 4; ++k) pre[k] = vj_sigm(vj_mixsum(s.lane, k) * inv * sc0 + vj_ld<float>(a.base + 4 * k)) + 1e-6f;
    if (a.mixes == 8 && threadIdx.x < 128 && s.lane < 32) { const float sc1 = vj_ld<float>(a.scale + 4); const int k0 = s.w * 2;
#pragma nounroll
        for (int k = k0; k < k0 + 2; ++k) vj_st<float>(a.post + ((uint64_t)s.G * 128 + k * 32 + s.t) * 4, vj_sigm(vj_mixsum(s.lane, 4 + k) * inv * sc1 + vj_ld<float>(a.base + 16 + 4 * k)) * 2.f + 1e-6f); }
}
VJ_FI void vj_site_4(const VjHy41PreSiteArgs& a, const float* pre) {   // cur, not normed yet
    const VjSiteAt s = vj_site_at(); float ss = 0;
#pragma nounroll
    for (int i = 0; i < 192; ++i) { const uint64_t x = a.streams + (((uint64_t)s.G * 12288 + s.c + i) * 32 + s.t) * 4; float c = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) c += vj_ld<float>(x + k * 3072ull * 128) * pre[k];
        ss += c * c; vj_st<float>(a.out + (((uint64_t)s.G * 3072 + s.c + i) * 32 + s.t) * 4, c); }
    vj_mix[s.w][0][s.lane] = ss;
}
VJ_FI void vj_site_5(const VjHy41PreSiteArgs& a, float inv) {
    const VjSiteAt s = vj_site_at();
#pragma nounroll
    for (int i = 0; i < 192; ++i) { const uint64_t o = a.out + (((uint64_t)s.G * 3072 + s.c + i) * 32 + s.t) * 4; vj_st<float>(o, vj_ld<float>(o) * inv * vj_ld<float>(a.next_norm + (s.c + i) * 4)); }
}
VJ_FI float vj_inv3072(uint32_t lane, int k) { return vj_rinv(vj_mixsum(lane, k) / 3072.f + 1e-5f); }
#ifndef VJ_EMU
VJ_FI float vj_wmax(float v) { v = fmaxf(v, __shfl_xor(v, 1, 64)); v = fmaxf(v, __shfl_xor(v, 2, 64)); v = fmaxf(v, __shfl_xor(v, 4, 64)); v = fmaxf(v, __shfl_xor(v, 8, 64)); v = fmaxf(v, __shfl_xor(v, 16, 64)); return fmaxf(v, __shfl_xor(v, 32, 64)); }
VJ_FI float vj_wsum(float v) { v += __shfl_xor(v, 1, 64); v += __shfl_xor(v, 2, 64); v += __shfl_xor(v, 4, 64); v += __shfl_xor(v, 8, 64); v += __shfl_xor(v, 16, 64); return v + __shfl_xor(v, 32, 64); }
#endif
#if !defined(VJ_EMU) && !defined(VJ_ATTN_LIB)
extern "C" __global__ VJ_WG(1024) void vj_hy41_pre_query(VjHy41PreQueryArgs a) { vj_query_read(a); __syncthreads(); vj_query_write(a); }
extern "C" __global__ VJ_WG(64) void vj_hy41_pre_turn(VjHy41PreTurnArgs a) { vj_turn(a); }
extern "C" __global__ VJ_WG(64) void vj_hy41_pre_score(VjHy41PreScoreArgs a) {
    const uint32_t G = blockIdx.y, h = blockIdx.x / a.W, w = blockIdx.x % a.W, l = threadIdx.x;
    const uint64_t g = (uint64_t)G * a.nh + h, o = a.e + ((g * a.W + w) * 64 + l) * 128, q = a.mz + (g * a.W + w) * 256;
#pragma nounroll
    for (uint32_t half = 0; half < 2; ++half) {
        float s[16]; vj_score_dots_half(a, s, half);
#pragma unroll
        for (int t = 0; t < 16; ++t) {
            const float mt = vj_wmax(s[t]);
            const float et = s[t] > kVjUnseen ? expf(s[t] - mt) : 0.f;
            const float zt = vj_wsum(et);
            s[t] = et;
            if (l == 0) { vj_st<float>(q + half * 64 + 4 * t, mt); vj_st<float>(q + 128 + half * 64 + 4 * t, zt); }
        }
#pragma unroll
        for (int t = 0; t < 16; t += 4) vj_st<VjF4>(o + half * 64 + 4 * t, VjF4{s[t], s[t + 1], s[t + 2], s[t + 3]});
    }
    uint32_t n = 0; auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + (blockIdx.y * a.nh + blockIdx.x / a.W); __syncthreads();
    if (threadIdx.x == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n); if (n != a.W) return;
    vj_score_join(a); if (threadIdx.x == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
extern "C" __global__ VJ_WG(64) void vj_hy41_pre_values(VjHy41PreValuesArgs a) { vj_values(a); }
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_gate(VjHy41PreGateArgs a) { vj_gate(a); }
extern "C" __global__ VJ_WG(512) void vj_hy41_pre_site(VjHy41PreSiteArgs a) {
    const uint32_t lane = threadIdx.x & 63; vj_site_1(a); __syncthreads(); const float i1 = vj_inv3072(lane, 8); __syncthreads();
    vj_site_2(a, i1); if (!a.mixes) return; __syncthreads(); float pre[4]; vj_site_3(a, pre); __syncthreads(); vj_site_4(a, pre); __syncthreads(); vj_site_5(a, vj_inv3072(lane, 0));
}
#endif

// ================ v6 structural kernels (wait-free parallel site, parallel single-pass values_v2, batched single-pass score_v2) ================

// ---------------- score_v2: single pass over all 32 tokens, batched 8-wide cache loads (no per-dim sched_barrier stall).
VJ_FI void vj_score_dots_v2(const VjHy41PreScoreArgs& a, float* s) {
    const uint32_t G = blockIdx.y, h = blockIdx.x / a.W, w = blockIdx.x % a.W, first = vj_first(a, G), pos = first + w * 64 + threadIdx.x, p0 = a.pos + G * 32;
    uint64_t x = a.qh + ((uint64_t)G * a.nh + h) * 576 * 128;
#pragma unroll
    for (int t = 0; t < 32; ++t) s[t] = 0.f;
    if (pos < p0 + 32) {
        const uint64_t row = a.cache + vj_cell(pos, 0, a.sparse) * 2;
#pragma nounroll
        for (uint32_t d = 0; d < 576; d += 8, x += 8 * 128) {
            uint32_t hpack[4];
            if (a.sparse) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const uint32_t lo = vj_ld<uint16_t>(row + (d + 2 * i) * 8);
                    const uint32_t hi = vj_ld<uint16_t>(row + (d + 2 * i + 1) * 8);
                    hpack[i] = lo | (hi << 16);
                }
            } else {
                const VjU4 q = vj_ld<VjU4>(row + d * 2);
                hpack[0] = q[0]; hpack[1] = q[1]; hpack[2] = q[2]; hpack[3] = q[3];
            }
            const VjScalarPtr xp = (VjScalarPtr)x;
            VjF16 xa = xp[0];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float kv = vj_h2f(hpack[i >> 1] >> (16 * (i & 1)));
                const VjF16 xc = xp[2 * i + 1];
#pragma unroll
                for (int t = 0; t < 16; ++t) s[t] += kv * xa[t];
                if (i < 7) xa = xp[2 * i + 2];
#ifndef VJ_EMU
                __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
                for (int t = 0; t < 16; ++t) s[16 + t] += kv * xc[t];
            }
        }
    }
#pragma unroll
    for (int t = 0; t < 32; ++t) s[t] = pos <= p0 + t && (a.sparse || pos + 512 > p0 + t) ? s[t] * (1.f / 16.f) : kVjUnseen;
}

// ---------------- values_v2: grid x = nh * 2, y = G * chunks, 256 threads (4 waves = 256 latent cols share K-cache for a.e).
// Parallelizes across W in chunks of chunk_w position-waves, single-pass 32 tokens, pipelined s_load, wait-free last-to-arrive join.
struct VjHy41PreValuesV2Args { uint64_t cache, e, f, lat, scratch, count; uint32_t pos, nh, W, sparse, chunk_w, chunks; };
VJ_FI uint64_t vj_val_part(const VjHy41PreValuesV2Args& a, uint64_t g, uint32_t d, uint32_t k) {
    return a.scratch + (((g * 512 + d) * a.chunks + k) << 7);
}
VJ_FI void vj_values_v2_part(const VjHy41PreValuesV2Args& a) {
    const uint32_t wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const uint32_t h = blockIdx.x >> 1, d = ((blockIdx.x & 1) * 4 + wave) * 64 + lane;
    const uint32_t G = blockIdx.y / a.chunks, part = blockIdx.y % a.chunks;
    const uint32_t p0 = a.pos + G * 32, first = a.sparse || p0 < 512 ? 0 : p0 - 512;
    const uint64_t g = (uint64_t)G * a.nh + h;
    const uint32_t w0 = part * a.chunk_w, w1 = w0 + a.chunk_w < a.W ? w0 + a.chunk_w : a.W;
    const uint64_t dst = a.chunks == 1 ? a.lat + (g * 512 + d) * 128 : vj_val_part(a, g, d, part);
    bool wrote = false;
#pragma nounroll
    for (uint32_t w = w0; w < w1; ++w) {
        if (first + w * 64 >= p0 + 32) break;
        float s[32];
#pragma unroll
        for (int t = 0; t < 32; ++t) s[t] = 0.f;
        const uint32_t lim = p0 + 32;
        if (a.sparse) {
#pragma nounroll
            for (uint32_t b = 0; b < 64; b += 4) {
                const uint32_t pos = first + w * 64 + b;
                if (pos >= lim) break;
                const VjU2 q = vj_ld<VjU2>(a.cache + vj_cell(pos, d, 1) * 2);
                const VjScalarPtr xp = (VjScalarPtr)(a.e + ((g * a.W + w) * 64 + b) * 128);
                VjF16 xa = xp[0];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float vi = vj_h2f(q[i >> 1] >> (16 * (i & 1)));
                    const VjF16 xc = xp[2 * i + 1];
#pragma unroll
                    for (int t = 0; t < 16; ++t) s[t] += vi * xa[t];
                    if (i < 3) xa = xp[2 * i + 2];
#ifndef VJ_EMU
                    __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
                    for (int t = 0; t < 16; ++t) s[16 + t] += vi * xc[t];
                }
            }
        } else {
#pragma nounroll
            for (uint32_t b = 0; b < 64; b += 4) {
                const uint32_t pos = first + w * 64 + b;
                if (pos >= lim) break;
                uint16_t raw[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) raw[i] = vj_ld<uint16_t>(a.cache + vj_cell(pos + i, d, 0) * 2);
                const VjScalarPtr xp = (VjScalarPtr)(a.e + ((g * a.W + w) * 64 + b) * 128);
                VjF16 xa = xp[0];
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float vi = vj_h2f(raw[i]);
                    const VjF16 xc = xp[2 * i + 1];
#pragma unroll
                    for (int t = 0; t < 16; ++t) s[t] += vi * xa[t];
                    if (i < 3) xa = xp[2 * i + 2];
#ifndef VJ_EMU
                    __builtin_amdgcn_sched_barrier(0);
#endif
#pragma unroll
                    for (int t = 0; t < 16; ++t) s[16 + t] += vi * xc[t];
                }
            }
        }
        const VjScalarPtr fp = (VjScalarPtr)(a.f + (g * a.W + w) * 128);
        const VjF16 f0 = fp[0], f1 = fp[1];
        if (!wrote) {
#pragma unroll
            for (int t = 0; t < 16; t += 4) vj_st<VjF4>(dst + 4 * t, VjF4{s[t] * f0[t], s[t + 1] * f0[t + 1], s[t + 2] * f0[t + 2], s[t + 3] * f0[t + 3]});
#pragma unroll
            for (int t = 0; t < 16; t += 4) vj_st<VjF4>(dst + 64 + 4 * t, VjF4{s[16 + t] * f1[t], s[17 + t] * f1[t + 1], s[18 + t] * f1[t + 2], s[19 + t] * f1[t + 3]});
            wrote = true;
        } else {
#pragma unroll
            for (int t = 0; t < 16; t += 4) {
                const VjF4 prev = vj_ld<VjF4>(dst + 4 * t);
                vj_st<VjF4>(dst + 4 * t, VjF4{prev[0] + s[t] * f0[t], prev[1] + s[t + 1] * f0[t + 1], prev[2] + s[t + 2] * f0[t + 2], prev[3] + s[t + 3] * f0[t + 3]});
            }
#pragma unroll
            for (int t = 0; t < 16; t += 4) {
                const VjF4 prev = vj_ld<VjF4>(dst + 64 + 4 * t);
                vj_st<VjF4>(dst + 64 + 4 * t, VjF4{prev[0] + s[16 + t] * f1[t], prev[1] + s[17 + t] * f1[t + 1], prev[2] + s[18 + t] * f1[t + 2], prev[3] + s[19 + t] * f1[t + 3]});
            }
        }
    }
    if (!wrote) {
        const VjF4 z{0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int t = 0; t < 8; ++t) vj_st<VjF4>(dst + 16 * t, z);
    }
}
VJ_FI void vj_values_v2_join(const VjHy41PreValuesV2Args& a) {
    const uint32_t wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const uint32_t h = blockIdx.x >> 1, d = ((blockIdx.x & 1) * 4 + wave) * 64 + lane;
    const uint32_t G = blockIdx.y / a.chunks;
    const uint64_t g = (uint64_t)G * a.nh + h;
    VjF4 s[8];
    uint64_t p = vj_val_part(a, g, d, 0);
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = vj_ld<VjF4>(p + 16 * t);
    for (uint32_t k = 1; k < a.chunks; ++k) {
        p += 128;
#pragma unroll
        for (int t = 0; t < 8; ++t) s[t] += vj_ld<VjF4>(p + 16 * t);
    }
    const uint64_t o = a.lat + (g * 512 + d) * 128;
#pragma unroll
    for (int t = 0; t < 8; ++t) vj_st<VjF4>(o + 16 * t, s[t]);
}

// ---------------- parallel hyper connections (4 wait-free kernels, grid = (48, G), block = 256 = 4 waves).
// Each WG owns 64 of the 3072 columns: wave w owns columns bx*64 + w*16 .. +15, half h owns 8 cols, lane & 31 = token.
// Scratch layout (floats, indexed by group G of 32 tokens, C = a.chunks = 48):
//   part_ss[G][C][32]      @ 0
//   inv1[G][32]            @ G_tot * C * 32
//   mix_part[G][9][C][32]  @ G_tot * (C + 1) * 32
//   pre_buf[G][4][32]      @ G_tot * (10 * C + 1) * 32
//   out_ss[G][C][32]       @ G_tot * (10 * C + 5) * 32
//   inv_out[G][32]         @ G_tot * (11 * C + 5) * 32
// To make each group's slice self-contained without needing G_tot in args, lay out per group G (stride = (11 * C + 6) * 32 floats):
//   within group G: part_ss [C][32] @ 0, inv1 [32] @ C*32, mix_part [9][C][32] @ (C+1)*32,
//                   pre_buf [4][32] @ (10*C+1)*32, out_ss [C][32] @ (10*C+5)*32, inv_out [32] @ (11*C+5)*32.
struct VjHy41PreSiteParArgs {
    uint64_t part[3], more[3], streams, post_norm, post, fn, scale, base, next_norm, out;
    uint64_t scratch, count;
    uint32_t mixes, chunks;
};
VJ_FI uint64_t vj_spar_grp(const VjHy41PreSiteParArgs& a, uint32_t G) {
    return a.scratch + (uint64_t)G * (11u * a.chunks + 6u) * 128ull;
}
VJ_FI float vj_spar_y(const VjHy41PreSiteParArgs& a, uint64_t o) {
    float y = 0;
#pragma unroll
    for (int k = 0; k < 3; ++k) if (a.part[k]) { float p = vj_ld<float>(a.part[k] + o); if (a.more[k]) p += vj_ld<float>(a.more[k] + o); y = k ? y + p : p; }
    return y;
}
__shared__ float vj_spar_lds[4][9][64];

VJ_FI void vj_spar_part_body(const VjHy41PreSiteParArgs& a) {
    const uint32_t G = blockIdx.y, bx = blockIdx.x, w = threadIdx.x >> 6, lane = threadIdx.x & 63, h = lane >> 5, t = lane & 31;
    const uint32_t c0 = bx * 64 + w * 16 + h * 8;
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float y = vj_spar_y(a, (((uint64_t)G * 3072 + c0 + i) * 32 + t) * 4);
        ss += y * y;
    }
    vj_spar_lds[w][0][lane] = ss;
}
VJ_FI void vj_spar_part_store(const VjHy41PreSiteParArgs& a) {
    if (threadIdx.x >= 32) return;
    const uint32_t G = blockIdx.y, bx = blockIdx.x, t = threadIdx.x;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) { s += vj_spar_lds[w][0][t]; s += vj_spar_lds[w][0][32 + t]; }
    vj_st<float>(vj_spar_grp(a, G) + ((uint64_t)bx * 32 + t) * 4, s);
}
// s + the n partial sums at p, 128 bytes apart, in index order. Eight reads travel together (one read at a time cost 432 round trips per site); same bits.
VJ_FI float vj_sum128(uint64_t p, uint32_t n, float s = 0.f) {
    uint32_t c = 0;
    for (; c + 8 <= n; c += 8) {
        float v[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) v[i] = vj_ld<float>(p + (uint64_t)c * 128 + 128 * i);
#pragma unroll
        for (int i = 0; i < 8; ++i) s += v[i];
    }
    for (; c < n; ++c) s += vj_ld<float>(p + (uint64_t)c * 128);
    return s;
}
VJ_FI void vj_spar_part_join(const VjHy41PreSiteParArgs& a) {
    if (threadIdx.x >= 32) return;
    const uint32_t G = blockIdx.y, t = threadIdx.x;
    const uint64_t base = vj_spar_grp(a, G);
    const float s = vj_sum128(base + 4 * t, a.chunks);
    vj_st<float>(base + ((uint64_t)a.chunks * 32 + t) * 4, vj_rinv(s / 3072.f + 1e-5f));
}

#ifdef VJ_EMU
VJ_FI uint32_t vj_uniform(uint32_t x) { return x; }
#else
VJ_FI uint32_t vj_uniform(uint32_t x) { return __builtin_amdgcn_readfirstlane(x); }
#endif
VJ_FI void vj_spar_mix_body(const VjHy41PreSiteParArgs& a) {
    const uint32_t G = blockIdx.y, bx = blockIdx.x, w = threadIdx.x >> 6, lane = threadIdx.x & 63, h = lane >> 5, t = lane & 31;
    const uint32_t w_col = vj_uniform(bx * 64 + w * 16), c0 = w_col + h * 8;
    const bool add = (a.part[0] | a.part[1] | a.part[2]) != 0;
    const uint64_t gbase = vj_spar_grp(a, G);
    const float inv1 = add ? vj_ld<float>(gbase + ((uint64_t)a.chunks * 32 + t) * 4) : 0.f;
    float m[8] = {}, ss[4] = {};
    float yv[8], gn[8];
    if (add) {
        const VjF16 pnv = *(VjScalarPtr)(a.post_norm + (uint64_t)w_col * 4);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            gn[i] = h ? pnv[8 + i] : pnv[i];
            yv[i] = vj_spar_y(a, (((uint64_t)G * 3072 + c0 + i) * 32 + t) * 4) * gn[i];
        }
    }
#pragma nounroll
    for (int k = 0; k < 4; ++k) {
        const float wk = add ? vj_ld<float>(a.post + ((uint64_t)G * 128 + k * 32 + t) * 4) * inv1 : 0.f;
        const uint64_t at = a.streams + ((((uint64_t)G * 4 + k) * 3072 + c0) * 32 + t) * 4;
        float x[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) x[i] = vj_ld<float>(at + 128 * i);
        if (add) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { x[i] += yv[i] * wk; vj_st<float>(at + 128 * i, x[i]); }
        }
        if (a.mixes) {
#pragma unroll
            for (int i = 0; i < 8; ++i) ss[i & 3] += x[i] * x[i];
#pragma nounroll
            for (uint32_t q = 0; q < a.mixes; ++q) {
                const VjF16 fv = *(VjScalarPtr)(a.fn + (q * 12288ull + k * 3072 + w_col) * 4);
#pragma unroll
                for (int i = 0; i < 8; ++i) m[q] += (h ? fv[8 + i] : fv[i]) * x[i];
            }
        }
    }
    if (a.mixes) {
#pragma unroll
        for (int q = 0; q < 8; ++q) vj_spar_lds[w][q][lane] = m[q];
        vj_spar_lds[w][8][lane] = (ss[0] + ss[1]) + (ss[2] + ss[3]);
    }
}
VJ_FI void vj_spar_mix_store(const VjHy41PreSiteParArgs& a) {
    if (!a.mixes || threadIdx.x >= 32) return;
    const uint32_t G = blockIdx.y, bx = blockIdx.x, t = threadIdx.x;
    const uint64_t mbase = vj_spar_grp(a, G) + (uint64_t)(a.chunks + 1u) * 128ull;
    for (uint32_t q = 0; q < a.mixes; ++q) {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) { s += vj_spar_lds[w][q][t]; s += vj_spar_lds[w][q][32 + t]; }
        vj_st<float>(mbase + (((uint64_t)q * a.chunks + bx) * 32 + t) * 4, s);
    }
    {
        float s = 0.f;
#pragma unroll
        for (int w = 0; w < 4; ++w) { s += vj_spar_lds[w][8][t]; s += vj_spar_lds[w][8][32 + t]; }
        vj_st<float>(mbase + (((uint64_t)8 * a.chunks + bx) * 32 + t) * 4, s);
    }
}
VJ_FI void vj_spar_mix_join(const VjHy41PreSiteParArgs& a) {
    if (!a.mixes || threadIdx.x >= 32) return;
    const uint32_t G = blockIdx.y, t = threadIdx.x;
    const uint64_t gbase = vj_spar_grp(a, G);
    const uint64_t mbase = gbase + (uint64_t)(a.chunks + 1u) * 128ull;
    const uint64_t pbase = gbase + (uint64_t)(10u * a.chunks + 1u) * 128ull;
    const float ss = vj_sum128(mbase + (uint64_t)8 * a.chunks * 128 + 4 * t, a.chunks);
    const float inv = vj_rinv(ss / 12288.f + 1e-5f);
    const float sc0 = vj_ld<float>(a.scale);
    for (uint32_t k = 0; k < 4; ++k) {
        const float mk = vj_sum128(mbase + (uint64_t)k * a.chunks * 128 + 4 * t, a.chunks);
        vj_st<float>(pbase + ((uint64_t)k * 32 + t) * 4, vj_sigm(mk * inv * sc0 + vj_ld<float>(a.base + 4 * k)) + 1e-6f);
    }
    if (a.mixes == 8) {
        const float sc1 = vj_ld<float>(a.scale + 4);
        for (uint32_t k = 0; k < 4; ++k) {
            const float mk = vj_sum128(mbase + (uint64_t)(4 + k) * a.chunks * 128 + 4 * t, a.chunks);
            vj_st<float>(a.post + ((uint64_t)G * 128 + k * 32 + t) * 4, vj_sigm(mk * inv * sc1 + vj_ld<float>(a.base + 16 + 4 * k)) * 2.f + 1e-6f);
        }
    }
}

VJ_FI void vj_spar_out_body(const VjHy41PreSiteParArgs& a) {
    const uint32_t G = blockIdx.y, bx = blockIdx.x, w = threadIdx.x >> 6, lane = threadIdx.x & 63, h = lane >> 5, t = lane & 31;
    const uint32_t c0 = bx * 64 + w * 16 + h * 8;
    const uint64_t pbase = vj_spar_grp(a, G) + (uint64_t)(10u * a.chunks + 1u) * 128ull;
    float pre[4];
#pragma unroll
    for (int k = 0; k < 4; ++k) pre[k] = vj_ld<float>(pbase + ((uint64_t)k * 32 + t) * 4);
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint64_t x = a.streams + (((uint64_t)G * 12288 + c0 + i) * 32 + t) * 4;
        float cv = 0.f;
#pragma unroll
        for (int k = 0; k < 4; ++k) cv += vj_ld<float>(x + k * 3072ull * 128) * pre[k];
        ss += cv * cv;
        vj_st<float>(a.out + (((uint64_t)G * 3072 + c0 + i) * 32 + t) * 4, cv);
    }
    vj_spar_lds[w][0][lane] = ss;
}
VJ_FI void vj_spar_out_store(const VjHy41PreSiteParArgs& a) {
    if (threadIdx.x >= 32) return;
    const uint32_t G = blockIdx.y, bx = blockIdx.x, t = threadIdx.x;
    const uint64_t obase = vj_spar_grp(a, G) + (uint64_t)(10u * a.chunks + 5u) * 128ull;
    float s = 0.f;
#pragma unroll
    for (int w = 0; w < 4; ++w) { s += vj_spar_lds[w][0][t]; s += vj_spar_lds[w][0][32 + t]; }
    vj_st<float>(obase + ((uint64_t)bx * 32 + t) * 4, s);
}
VJ_FI void vj_spar_out_join(const VjHy41PreSiteParArgs& a) {
    if (threadIdx.x >= 32) return;
    const uint32_t G = blockIdx.y, t = threadIdx.x;
    const uint64_t obase = vj_spar_grp(a, G) + (uint64_t)(10u * a.chunks + 5u) * 128ull;
    const float s = vj_sum128(obase + 4 * t, a.chunks);
    vj_st<float>(obase + ((uint64_t)a.chunks * 32 + t) * 4, vj_rinv(s / 3072.f + 1e-5f));
}

VJ_FI void vj_spar_norm_body(const VjHy41PreSiteParArgs& a) {
    const uint32_t G = blockIdx.y, bx = blockIdx.x, w = threadIdx.x >> 6, lane = threadIdx.x & 63, h = lane >> 5, t = lane & 31;
    const uint32_t w_col = vj_uniform(bx * 64 + w * 16), c0 = w_col + h * 8;
    const uint64_t obase = vj_spar_grp(a, G) + (uint64_t)(10u * a.chunks + 5u) * 128ull;
    const float inv = vj_ld<float>(obase + ((uint64_t)a.chunks * 32 + t) * 4);
    const VjF16 nnv = *(VjScalarPtr)(a.next_norm + (uint64_t)w_col * 4);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint64_t o = a.out + (((uint64_t)G * 3072 + c0 + i) * 32 + t) * 4;
        vj_st<float>(o, vj_ld<float>(o) * inv * (h ? nnv[8 + i] : nnv[i]));
    }
}

#if !defined(VJ_EMU) && !defined(VJ_ATTN_LIB)
extern "C" __global__ VJ_WG(64) void vj_hy41_pre_score_v2(VjHy41PreScoreArgs a) {
    const uint32_t G = blockIdx.y, h = blockIdx.x / a.W, w = blockIdx.x % a.W, l = threadIdx.x;
    const uint64_t g = (uint64_t)G * a.nh + h, o = a.e + ((g * a.W + w) * 64 + l) * 128, q = a.mz + (g * a.W + w) * 256;
    float s[32]; vj_score_dots_v2(a, s);
#pragma unroll
    for (int t = 0; t < 32; ++t) {
        const float mt = vj_wmax(s[t]);
        const float et = s[t] > kVjUnseen ? expf(s[t] - mt) : 0.f;
        const float zt = vj_wsum(et);
        s[t] = et;
        if (l == 0) { vj_st<float>(q + 4 * t, mt); vj_st<float>(q + 128 + 4 * t, zt); }
    }
#pragma unroll
    for (int t = 0; t < 32; t += 4) vj_st<VjF4>(o + 4 * t, VjF4{s[t], s[t + 1], s[t + 2], s[t + 3]});
    uint32_t n = 0; auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + (blockIdx.y * a.nh + blockIdx.x / a.W); __syncthreads();
    if (threadIdx.x == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n); if (n != a.W) return;
    vj_score_join(a); if (threadIdx.x == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_values_v2(VjHy41PreValuesV2Args a) {
    vj_values_v2_part(a);
    if (a.chunks == 1) return;
    const uint32_t wave = threadIdx.x >> 6, lane = threadIdx.x & 63;
    const uint32_t h = blockIdx.x >> 1, G = blockIdx.y / a.chunks;
    const uint64_t g = (uint64_t)G * a.nh + h;
    auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + (g * 8 + (blockIdx.x & 1) * 4 + wave);
    uint32_t n = 0;
    if (lane == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n);
    if (n != a.chunks) return;
    vj_values_v2_join(a);
    if (lane == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_site_part(VjHy41PreSiteParArgs a) {
    vj_spar_part_body(a); __syncthreads(); vj_spar_part_store(a);
    if (threadIdx.x >= 64) return;
    auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + blockIdx.y * 3u;
    uint32_t n = 0;
    if (threadIdx.x == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n); if (n != a.chunks) return;
    vj_spar_part_join(a);
    if (threadIdx.x == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_site_mix(VjHy41PreSiteParArgs a) {
    vj_spar_mix_body(a);
    if (!a.mixes) return;
    __syncthreads(); vj_spar_mix_store(a);
    if (threadIdx.x >= 64) return;
    auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + blockIdx.y * 3u + 1u;
    uint32_t n = 0;
    if (threadIdx.x == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n); if (n != a.chunks) return;
    vj_spar_mix_join(a);
    if (threadIdx.x == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_site_out(VjHy41PreSiteParArgs a) {
    vj_spar_out_body(a); __syncthreads(); vj_spar_out_store(a);
    if (threadIdx.x >= 64) return;
    auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + blockIdx.y * 3u + 2u;
    uint32_t n = 0;
    if (threadIdx.x == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n); if (n != a.chunks) return;
    vj_spar_out_join(a);
    if (threadIdx.x == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_site_norm(VjHy41PreSiteParArgs a) { vj_spar_norm_body(a); }
#endif
