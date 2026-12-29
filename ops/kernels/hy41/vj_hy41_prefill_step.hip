// SPDX-License-Identifier: AGPL-3.0-only
// Whole-model batched prefill helpers for Hy4.1 Flash: begin (embedding -> 4 streams), plain 3-card exchange (tx + rx, deadlock-free for any N),
// Engram (rows + apply), sparse index store (pool of 4), last-token BF16 head and argmax. Exact formulas of ops/kernels/vj_hy41_step.hip.
#include "vj_hy41_prefill_common.hiph"
#include "core/hy41_layout.hpp"
#define VJ_FI __device__ __forceinline__
#define VJ_WG(n) __attribute__((amdgpu_flat_work_group_size(n, n)))

VJ_FI uint32_t vj_bits(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }
VJ_FI float vj_unbits(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
VJ_FI uint16_t vj_f2h16(float v) { const _Float16 h = (_Float16)v; uint16_t b; __builtin_memcpy(&b, &h, 2); return b; }
VJ_FI float vj_bf2f16(uint32_t b) { uint32_t u = (b & 0xffffu) << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
VJ_FI float vj_rsqrt(float x) { return 1.f / sqrtf(x); }
VJ_FI float vj_sigm_s(float x) { return 1.f / (1.f + expf(-x)); }
VJ_FI uint32_t vj_cell_chk(uint32_t a, uint32_t b, uint32_t c, uint32_t tag) {
    uint32_t x = a ^ (b << 7 | b >> 25) ^ (c << 13 | c >> 19);
    return tag << 16 | ((x ^ x >> 16) & 0xFFFFu);
}
#ifndef VJ_EMU
VJ_FI float vj_wsum_s(float v) {
    v += __shfl_xor(v, 1, 64); v += __shfl_xor(v, 2, 64); v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 8, 64); v += __shfl_xor(v, 16, 64); v += __shfl_xor(v, 32, 64);
    return v;
}
#endif

// ---------------- 1. begin: emb f32[N][3072] -> streams f32[N/32][4][3072][32]. grid x = 96 * (N / 32), block = 1024
struct VjHy41PreBeginArgs { uint64_t emb, streams; uint32_t N, pad; };
VJ_FI void vj_pre_begin_body(const VjHy41PreBeginArgs& a) {
    const uint32_t idx = blockIdx.x * 1024u + threadIdx.x;
    const uint32_t g = idx / 98304u, rem = idx - g * 98304u, c = rem >> 5, t = rem & 31u;
    const float v = vj_ld<float>(a.emb + ((uint64_t)(g * 32u + t) * 3072u + c) * 4u);
    const uint64_t base = a.streams + (((uint64_t)g * 4u * 3072u + c) * 32u + t) * 4u;
#pragma unroll
    for (uint32_t s = 0; s < 4u; ++s) vj_st<float>(base + (uint64_t)s * 3072u * 128u, v);
}

// ---------------- 2. plain 3-card exchange (tx then rx). grid x = N, block = 1024
// part, more (optional 0), out: f32[N/32][3072][32]. tx[p]/rx[p]: Cell[N][1024] for this tag half, 0 for single card or self.
struct VjHy41PreExArgs {
    uint64_t tx[3], rx[3], status, part, more, out;
    uint32_t card, tag, N, pad;
};
VJ_FI void vj_pre_ex_tx_body(const VjHy41PreExArgs& a) {
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    if (!a.tx[p0]) return;
    if (a.status && vj_ld<uint32_t>(a.status)) return;
    const uint32_t m = blockIdx.x, c = threadIdx.x, g = m >> 5, t = m & 31u;
    float y[3];
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) {
        const uint64_t o = (((uint64_t)g * 3072u + i * 1024u + c) * 32u + t) * 4u;
        float v = vj_ld<float>(a.part + o);
        if (a.more) v += vj_ld<float>(a.more + o);
        y[i] = v;
    }
    const uint32_t b0 = vj_bits(y[0]), b1 = vj_bits(y[1]), b2 = vj_bits(y[2]);
    const VjU4 cell{b0, b1, b2, vj_cell_chk(b0, b1, b2, a.tag)};
    const uint64_t off = ((uint64_t)m * 1024u + c) * 16ull;
#ifdef VJ_EMU
    vj_st<VjU4>(a.tx[p0] + off, cell);
    vj_st<VjU4>(a.tx[p1] + off, cell);
#else
    const uint64_t dst0 = a.tx[p0] + off, dst1 = a.tx[p1] + off;
    // COMMON.md READ FIRST, SEND AFTERWARDS: wait for all loads before issuing peer stores; no loads after.
    asm volatile("s_waitcnt vmcnt(0)\n\tglobal_store_dwordx4 %1, %0, off glc slc\n\tglobal_store_dwordx4 %2, %0, off glc slc"
                 : : "v"(cell), "v"(dst0), "v"(dst1) : "memory");
#endif
}
VJ_FI uint32_t vj_pre_ex_rx_lane(const VjHy41PreExArgs& a, float* out_y) {
    const uint32_t m = blockIdx.x, c = threadIdx.x, g = m >> 5, t = m & 31u;
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    float y[3];
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) {
        const uint64_t o = (((uint64_t)g * 3072u + i * 1024u + c) * 32u + t) * 4u;
        float v = vj_ld<float>(a.part + o);
        if (a.more) v += vj_ld<float>(a.more + o);
        y[i] = v;
    }
    if (a.rx[p0]) {
        const uint64_t off = ((uint64_t)m * 1024u + c) * 16ull;
        const uint64_t ra = a.rx[p0] + off, rb = a.rx[p1] + off;
        VjU4 u, v;
#ifdef VJ_EMU
        u = vj_ld<VjU4>(ra);
        v = vj_ld<VjU4>(rb);
        if (u[3] != vj_cell_chk(u[0], u[1], u[2], a.tag) || v[3] != vj_cell_chk(v[0], v[1], v[2], a.tag)) return 1u;
#else
        const uint64_t start = __builtin_amdgcn_s_memrealtime();
        for (;;) {
            asm volatile("global_load_dwordx4 %0, %2, off glc slc\n\tglobal_load_dwordx4 %1, %3, off glc slc\n\ts_waitcnt vmcnt(0)"
                         : "=&v"(u), "=&v"(v) : "v"(ra), "v"(rb) : "memory");
            if (u[3] == vj_cell_chk(u[0], u[1], u[2], a.tag) && v[3] == vj_cell_chk(v[0], v[1], v[2], a.tag)) break;
            if (__builtin_amdgcn_s_memrealtime() - start > 5000000ull) return 1u;
        }
#endif
        const float o0[3] = {vj_unbits(u[0]), vj_unbits(u[1]), vj_unbits(u[2])};
        const float o1[3] = {vj_unbits(v[0]), vj_unbits(v[1]), vj_unbits(v[2])};
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i)
            y[i] = me == 0u ? (y[i] + o0[i]) + o1[i] : me == 1u ? (o0[i] + y[i]) + o1[i] : (o0[i] + o1[i]) + y[i];
    }
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) out_y[i] = y[i];
    return 0u;
}
VJ_FI void vj_pre_ex_rx_store(const VjHy41PreExArgs& a, const float* y) {
    const uint32_t m = blockIdx.x, c = threadIdx.x, g = m >> 5, t = m & 31u;
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i)
        vj_st<float>(a.out + (((uint64_t)g * 3072u + i * 1024u + c) * 32u + t) * 4u, y[i]);
}

// ---------------- 3. Engram (layers 1, 11, 21, 31)
struct VjHy41PreEngramArgs {
    uint64_t rows, norm, rn, kv, kv_b, gate, scale, gamma, streams;
    uint32_t N, pad;
};
// grid (6, N), block 256: rows f32[N][1536] -> rn f32[N/32][1536][32]
VJ_FI void vj_pre_engram_rows_body(const VjHy41PreEngramArgs& a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x, m = blockIdx.y, r = i / 96u, c = i % 96u;
    const uint64_t row = a.rows + ((uint64_t)m * 1536u + r * 96u) * 4u;
    float s = 0.f;
#pragma nounroll
    for (uint32_t k = 0; k < 96u; ++k) { const float v = vj_ld<float>(row + k * 4u); s += v * v; }
    const float out = vj_ld<float>(row + c * 4u) * vj_rsqrt(s / 96.f + 1.1920929e-07f) * vj_ld<float>(a.norm + i * 4u);
    vj_st<float>(a.rn + (((uint64_t)(m >> 5) * 1536u + i) * 32u + (m & 31u)) * 4u, out);
}
// apply: grid (1, N), block 1024. kv f32[N/32][15360][32], streams f32[N/32][4][3072][32]
VJ_FI void vj_pre_engram_stat(const VjHy41PreEngramArgs& a, uint32_t c, float& sk, float& sx, float& dot) {
    const uint32_t t = threadIdx.x, m = blockIdx.y, g = m >> 5, tok = m & 31u;
    sk = 0.f; sx = 0.f; dot = 0.f;
#pragma nounroll
    for (uint32_t i = 0; i < 3u; ++i) {
        const uint32_t j = i * 1024u + t;
        const float k = vj_ld<float>(a.kv + (((uint64_t)g * 15360u + c * 3072u + j) * 32u + tok) * 4u)
                      + vj_ld<float>(a.kv_b + (c * 3072u + j) * 4u);
        sk += k * k;
        if (c < 4u) {
            const float v = vj_ld<float>(a.streams + ((((uint64_t)g * 4u + c) * 3072u + j) * 32u + tok) * 4u);
            sx += v * v;
            dot += v * k * vj_ld<float>(a.gate + (c * 3072u + j) * 4u);
        }
    }
}
VJ_FI float vj_pre_engram_gate_val(float tot_k, float tot_x, float tot_dot) {
    const float ik = vj_rsqrt(tot_k / 3072.f + 1.1920929e-07f);
    const float d = tot_dot * ik * vj_rsqrt(tot_x / 3072.f + 1.1920929e-07f) * vj_rsqrt(3072.f);
    const float r = sqrtf(fmaxf(fabsf(d), 1e-6f));
    return vj_sigm_s(d < 0.f ? -r : r);
}
VJ_FI void vj_pre_engram_write(const VjHy41PreEngramArgs& a, const float gate[4], float inv_v) {
    const uint32_t t = threadIdx.x, m = blockIdx.y, g = m >> 5, tok = m & 31u;
#pragma nounroll
    for (uint32_t i = 0; i < 3u; ++i) {
        const uint32_t j = i * 1024u + t;
        const float s = (vj_ld<float>(a.kv + (((uint64_t)g * 15360u + 4u * 3072u + j) * 32u + tok) * 4u)
                       + vj_ld<float>(a.kv_b + (4u * 3072u + j) * 4u)) * inv_v * vj_ld<float>(a.gamma + j * 4u);
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            const uint64_t at = a.streams + ((((uint64_t)g * 4u + c) * 3072u + j) * 32u + tok) * 4u;
            vj_st<float>(at, vj_ld<float>(at) + s * (gate[c] + vj_ld<float>(a.scale + (c * 3072u + j) * 4u)));
        }
    }
}

// ---------------- 4. sparse index store: grid (N / 4, 1), block 256. One group per pool of 4 tokens.
// ik f32[N][128] (token-major), pool_rope f32[N/4][64], raw fp16[64][256], keys f32[pools][128].
struct VjHy41PreIndexStoreArgs {
    uint64_t ik, k_norm, value, gate, ape, c_norm, pool_rope, raw, keys;
    uint32_t pos, N, real_n, pad;
};
VJ_FI uint32_t vj_pre_key_row(uint32_t pool) {
    const uint32_t pos = pool * 4u;
    return vegajet::hy41::cache_row(pos) / 4u;
}
VJ_FI float vj_pre_idx_dot(const VjHy41PreIndexStoreArgs& a, const float* ik_s) {
    const uint32_t t = threadIdx.x, c = t & 127u;
    const uint64_t w = (t < 128u ? a.value : a.gate) + (uint64_t)c * 128u * 4u;
    float s = 0.f;
#pragma nounroll
    for (uint32_t i = 0; i < 128u; ++i) s += vj_ld<float>(w + i * 4u) * ik_s[i];
    return s;
}
VJ_FI float vj_pre_idx_pool_v(const VjHy41PreIndexStoreArgs& a, const uint16_t raw_s[4][256]) {
    const uint32_t t = threadIdx.x;
    if (t >= 128u) return 0.f;
    float g[4], iv[4], top = -INFINITY, z = 0.f, v = 0.f;
#pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) {
        iv[k] = vj_h2f(raw_s[k][t]);
        g[k] = vj_h2f(raw_s[k][t + 128u]) + vj_ld<float>(a.ape + (k * 128u + t) * 4u);
        top = fmaxf(top, g[k]);
    }
#pragma unroll
    for (uint32_t k = 0; k < 4u; ++k) { const float e = expf(g[k] - top); z += e; v += e * iv[k]; }
    return v / z;
}
VJ_FI void vj_pre_idx_write_key(const VjHy41PreIndexStoreArgs& a, const float* pk_s) {
    const uint32_t t = threadIdx.x;
    if (t >= 128u) return;
    float out = pk_s[t];
    if (t >= 64u) {
        const uint32_t i = (t - 64u) >> 1, b = 64u + 2u * i;
        const uint64_t cs = a.pool_rope + ((uint64_t)blockIdx.x * 64u + 2u * i) * 4u;
        const float c0 = vj_ld<float>(cs), s0 = vj_ld<float>(cs + 4u);
        out = (t & 1u) ? pk_s[b + 1u] * c0 + pk_s[b] * s0 : pk_s[b] * c0 - pk_s[b + 1u] * s0;
    }
    const uint32_t pool = (a.pos >> 2) + blockIdx.x;
    vj_st<float>(a.keys + ((uint64_t)vj_pre_key_row(pool) * 128u + t) * 4u, out);
}

// ---------------- 5. head (last-token BF16 GEMV), argmax, and u32 copy/zero
struct VjHy41PreHeadLastArgs { uint64_t w, cur, logits; uint32_t rows, cols, tok, pad; };
struct VjHy41PreArgmaxArgs { uint64_t logits, best; uint32_t n, first; };
struct VjHy41PreCopyArgs { uint64_t dst, src, words; };

#ifndef VJ_EMU
extern "C" __global__ VJ_WG(1024) void vj_hy41_pre_begin(VjHy41PreBeginArgs a) { vj_pre_begin_body(a); }
extern "C" __global__ VJ_WG(1024) void vj_hy41_pre_ex_tx(VjHy41PreExArgs a) { vj_pre_ex_tx_body(a); }
extern "C" __global__ VJ_WG(1024) void vj_hy41_pre_ex_rx(VjHy41PreExArgs a) {
    __shared__ uint32_t failed;
    const uint32_t c = threadIdx.x;
    const float zeros[3] = {0.f, 0.f, 0.f};
    if (c == 0u) failed = a.status ? vj_ld<uint32_t>(a.status) : 0u;
    __syncthreads();
    if (failed) { vj_pre_ex_rx_store(a, zeros); return; }
    __syncthreads();
    float y[3];
    if (vj_pre_ex_rx_lane(a, y)) failed = 1u;
    __syncthreads();
    if (failed) { if (c == 0u && a.status) vj_st<uint32_t>(a.status, 1u); vj_pre_ex_rx_store(a, zeros); return; }
    vj_pre_ex_rx_store(a, y);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_engram_rows(VjHy41PreEngramArgs a) { vj_pre_engram_rows_body(a); }
extern "C" __global__ VJ_WG(1024) void vj_hy41_pre_engram_apply(VjHy41PreEngramArgs a) {
    __shared__ float part[16][3], tot[3];
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6;
    float gate[4], inv_v = 0.f;
#pragma nounroll
    for (uint32_t c = 0; c < 5u; ++c) {
        float sk, sx, dot;
        vj_pre_engram_stat(a, c, sk, sx, dot);
        sk = vj_wsum_s(sk); sx = vj_wsum_s(sx); dot = vj_wsum_s(dot);
        if (lane == 0u) { part[wave][0] = sk; part[wave][1] = sx; part[wave][2] = dot; }
        __syncthreads();
        if (t < 3u) { float s = 0.f; for (uint32_t w = 0; w < 16u; ++w) s += part[w][t]; tot[t] = s; }
        __syncthreads();
        if (c == 4u) inv_v = vj_rsqrt(tot[0] / 3072.f + 1.1920929e-07f);
        else gate[c] = vj_pre_engram_gate_val(tot[0], tot[1], tot[2]);
        __syncthreads();
    }
    vj_pre_engram_write(a, gate, inv_v);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_index_store(VjHy41PreIndexStoreArgs a) {
    __shared__ float ik_s[128], pk_s[128], part[4];
    __shared__ uint16_t raw_s[4][256];
    const uint32_t t = threadIdx.x, wave = t >> 6, lane = t & 63u;
#pragma nounroll
    for (uint32_t o = 0; o < 4u; ++o) {
        const uint32_t m = blockIdx.x * 4u + o, p = a.pos + m;
        const float x = t < 128u ? vj_ld<float>(a.ik + ((uint64_t)m * 128u + t) * 4u) : 0.f;
        const float ss = vj_wsum_s(x * x);
        if (lane == 0u) part[wave] = ss;
        __syncthreads();
        if (t < 128u) ik_s[t] = x * vj_rsqrt((part[0] + part[1]) / 128.f + 1e-5f) * vj_ld<float>(a.k_norm + t * 4u);
        __syncthreads();
        const uint16_t h = vj_f2h16(vj_pre_idx_dot(a, ik_s));
        raw_s[o][t] = h;
        const uint32_t rn = a.real_n ? a.real_n : a.N;
        if (m < rn && m + 64u >= rn) vj_st<uint16_t>(a.raw + ((uint64_t)(p & 63u) * 256u + t) * 2u, h);
        __syncthreads();
    }
    const float v = vj_pre_idx_pool_v(a, raw_s);
    const float ss = vj_wsum_s(v * v);
    if (lane == 0u) part[wave] = ss;
    __syncthreads();
    if (t < 128u) pk_s[t] = v * vj_rsqrt((part[0] + part[1]) / 128.f + 1e-5f) * vj_ld<float>(a.c_norm + t * 4u);
    __syncthreads();
    vj_pre_idx_write_key(a, pk_s);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_head_last(VjHy41PreHeadLastArgs a) {
    const uint32_t lane = threadIdx.x & 63u, wave = threadIdx.x >> 6;
    const uint32_t g = a.tok >> 5, tok = a.tok & 31u;
    const uint64_t xbase = a.cur + (((uint64_t)g * a.cols) * 32u + tok) * 4u;
    for (uint32_t k = wave; k < 8u; k += 4u) {
        const uint32_t r = blockIdx.x * 8u + k;
        if (r >= a.rows) break;
        const uint64_t row = a.w + (uint64_t)r * a.cols * 2u;
        float s = 0.f;
        for (uint32_t c = lane; c < a.cols; c += 64u)
            s += vj_bf2f16(vj_ld<uint16_t>(row + c * 2u)) * vj_ld<float>(xbase + (uint64_t)c * 128u);
        s = vj_wsum_s(s);
        if (lane == 0u) vj_st<float>(a.logits + (uint64_t)r * 4u, s);
    }
}
extern "C" __global__ VJ_WG(1024) void vj_hy41_pre_argmax(VjHy41PreArgmaxArgs a) {
    __shared__ float v[16];
    __shared__ uint32_t id[16];
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6;
    const uint64_t x = a.logits + (uint64_t)blockIdx.y * a.n * 4u;
    float best = -INFINITY;
    uint32_t at = 0xFFFFFFFFu;
    for (uint32_t i = t; i < a.n; i += 1024u) {
        const float val = vj_ld<float>(x + (uint64_t)i * 4u);
        if (val > best) { best = val; at = i; }
    }
#pragma unroll
    for (uint32_t s = 1; s < 64u; s <<= 1) {
        const float o = __shfl_xor(best, int(s), 64);
        const uint32_t p = __shfl_xor(at, int(s), 64);
        if (o > best || (o == best && p < at)) { best = o; at = p; }
    }
    if (lane == 0u) { v[wave] = best; id[wave] = at; }
    __syncthreads();
    if (t) return;
    for (uint32_t w = 1; w < 16u; ++w) if (v[w] > best || (v[w] == best && id[w] < at)) { best = v[w]; at = id[w]; }
    vj_st<float>(a.best + (uint64_t)blockIdx.y * 8u, best);
    vj_st<uint32_t>(a.best + (uint64_t)blockIdx.y * 8u + 4u, at + a.first);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_copy(VjHy41PreCopyArgs a) {
    const uint64_t i = (uint64_t)blockIdx.x * 256u + threadIdx.x;
    if (i < a.words) vj_st<uint32_t>(a.dst + i * 4u, a.src ? vj_ld<uint32_t>(a.src + i * 4u) : 0u);
}
#endif
