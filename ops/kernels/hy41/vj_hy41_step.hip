// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, one decode step in plain kernels: the correct form of every operation, FP32 activations. Faster kernels of the other lanes
// replace them one by one; these stay as the reference on the card. Also compiled for the CPU (HY41_EMU, tests/test_hy41_step_emu.cpp).
#ifdef HY41_EMU
#include "tests/hy41_emu.hpp"
#define GP(T, v) reinterpret_cast<T*>(v)
using U4 = uint4;
static inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
#else
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_global_ptr.hiph"
#define GP(T, v) VJ_GLOBAL_PTR(T, v)
typedef uint32_t U4 __attribute__((ext_vector_type(4)));
#endif
#include "core/ggml_iq_tables.hpp"
#include "core/hy41_step_abi.hpp"

using namespace vegajet::hy41;
namespace iqt = vegajet::ggml_tables;
#define DEV __device__ __forceinline__
#ifdef VJ_HY_NO_ENTRY        // bodies for ops/kernels/vj_hy41_rk.hip
#define KERNEL(threads) static DEV void
#else
#define KERNEL(threads) extern "C" __global__ __launch_bounds__(threads) void
#endif

DEV float wsum(float v) {
    v += __shfl_xor(v, 1, 64); v += __shfl_xor(v, 2, 64); v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 8, 64); v += __shfl_xor(v, 16, 64); v += __shfl_xor(v, 32, 64);
    return v;
}
DEV float h2f(uint16_t b) { _Float16 h; __builtin_memcpy(&h, &b, 2); return float(h); }
DEV uint16_t f2h(float v) { const _Float16 h = _Float16(v); uint16_t b; __builtin_memcpy(&b, &h, 2); return b; }
DEV float bf2f(uint16_t b) { const uint32_t u = uint32_t(b) << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
DEV uint32_t bits(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }
DEV float unbits(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
DEV float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }
DEV float silu(float x) { return x * sigm(x); }

// ------------------------------------------------------------------ dense products
// Block 256: one row per wave and pass, groups along x take rows_per_group rows, y = token row.
KERNEL(256) vj_hy41_dense(const DenseKA a) {
    const uint32_t lane = threadIdx.x & 63u, wave = threadIdx.x >> 6, m = blockIdx.y;
    const float* x = GP(const float, a.x) + uint64_t(m) * a.x_stride;
    for (uint32_t k = wave; k < a.rows_per_group; k += 4u) {
        const uint32_t r = blockIdx.x * a.rows_per_group + k;
        if (r >= a.rows) break;
        float s = 0.0f;
        if (a.fmt == kQ8_0) {
            const uint8_t* row = GP(const uint8_t, a.w) + uint64_t(r) * q8_stride(a.cols);
            for (uint32_t c = lane * 4u; c < a.cols; c += 256u) {
                const uint32_t q = *GP(const uint32_t, uint64_t(row + c));
                const float d = h2f(*GP(const uint16_t, uint64_t(row + a.cols + c / 32u * 2u)));
                const float t = float(int8_t(q)) * x[c] + float(int8_t(q >> 8)) * x[c + 1u] + float(int8_t(q >> 16)) * x[c + 2u] + float(int8_t(q >> 24)) * x[c + 3u];
                s += d * t;
            }
        } else if (a.fmt == kBF16) {
            const uint16_t* row = GP(const uint16_t, a.w) + uint64_t(r) * a.cols;
            for (uint32_t c = lane; c < a.cols; c += 64u) s += bf2f(row[c]) * x[c];
        } else {
            const float* row = GP(const float, a.w) + uint64_t(r) * a.cols;
            for (uint32_t c = lane; c < a.cols; c += 64u) s += row[c] * x[c];
        }
        s = wsum(s);
        if (lane == 0u) {
            float* y = GP(float, a.y) + uint64_t(m) * a.y_stride + r;
            *y = a.flags & kAddToOut ? *y + s : s;
        }
    }
}
// z = silu(g) * v, n values per token row.
KERNEL(256) vj_hy41_act(const ActKA a) {
    const uint32_t i = blockIdx.x * 256u + threadIdx.x;
    if (i < a.n) GP(float, a.z)[i] = silu(GP(const float, a.g)[i]) * GP(const float, a.v)[i];
}

// ------------------------------------------------------------------ hyper connections and the exchange
// One group of 1024 per token row (grid 1 x M).
KERNEL(1024) vj_hy41_hc_site(const HcSiteKA a) {
    __shared__ float part[16][10], tot[10];
    __shared__ uint32_t failed;
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6, m = blockIdx.y;
    const auto total = [&](uint32_t n) {   // sums part[.][0..n) over the waves into tot
        __syncthreads();
        if (t < n) { float s = 0.0f; for (uint32_t w = 0; w < 16u; ++w) s += part[w][t]; tot[t] = s; }
        __syncthreads();
    };
    if (t == 0u) failed = 0u;
    if (a.ex.status) {                        // an earlier exchange failed: do not wait 0.2 s at every following one
        if (t == 0u) failed = __atomic_load_n(GP(uint32_t, a.ex.status), __ATOMIC_RELAXED);
        __syncthreads();
        if (failed) return;
        __syncthreads();
    }
    float* xs = GP(float, a.streams) + uint64_t(m) * kWide;
    float x[4][3];
#pragma unroll
    for (uint32_t c = 0; c < 4u; ++c)
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) x[c][i] = xs[c * kDim + i * 1024u + t];
    if (a.partial) {
        const float* p = GP(const float, a.partial) + uint64_t(m) * kDim;
        float y[3] = {p[t], p[t + 1024u], p[t + 2048u]};
        const uint32_t me = a.ex.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u, at = m * kCells + t, tag = a.ex.tag;
        if (a.ex.tx[p0]) {
            const uint32_t b[3] = {bits(y[0]), bits(y[1]), bits(y[2])};
            U4 cell; cell.x = b[0]; cell.y = b[1]; cell.z = b[2]; cell.w = cell_check(b[0], b[1], b[2], tag);
            U4 u, v;
#ifdef HY41_EMU
            if (!a.sent) GP(U4, a.ex.tx[p0])[at] = cell, GP(U4, a.ex.tx[p1])[at] = cell;
            for (;;) {
                __syncthreads();
                u = GP(U4, a.ex.rx[p0])[at]; v = GP(U4, a.ex.rx[p1])[at];
                if (u.w == cell_check(u.x, u.y, u.z, tag) && v.w == cell_check(v.x, v.y, v.z, tag)) break;
                failed = 1u; break;
            }
#else
            if (!a.sent) {
                asm volatile("global_store_dwordx4 %1, %0, off glc slc\n\tglobal_store_dwordx4 %2, %0, off glc slc"
                             : : "v"(cell), "v"(a.ex.tx[p0] + at * 16ull), "v"(a.ex.tx[p1] + at * 16ull) : "memory");
            }
            const uint64_t start = __builtin_amdgcn_s_memrealtime();
            const uint64_t ra = a.ex.rx[p0] + at * 16ull, rb = a.ex.rx[p1] + at * 16ull;
            for (;;) {
                asm volatile("global_load_dwordx4 %0, %2, off glc slc\n\tglobal_load_dwordx4 %1, %3, off glc slc\n\ts_waitcnt vmcnt(0)"
                             : "=&v"(u), "=&v"(v) : "v"(ra), "v"(rb) : "memory");
                if (u.w == cell_check(u.x, u.y, u.z, tag) && v.w == cell_check(v.x, v.y, v.z, tag)) break;
                if (__builtin_amdgcn_s_memrealtime() - start > 5000000ull) { failed = 1u; break; }   // 0.2 s at 25 MHz
            }
#endif
            __syncthreads();
            if (failed) { if (t == 0u) *GP(uint32_t, a.ex.status) = 1u; return; }
            const float o0[3] = {unbits(u.x), unbits(u.y), unbits(u.z)}, o1[3] = {unbits(v.x), unbits(v.y), unbits(v.z)};
#pragma unroll
            for (uint32_t i = 0; i < 3u; ++i)      // card order, so all cards get the same bits
                y[i] = me == 0u ? (y[i] + o0[i]) + o1[i] : me == 1u ? (o0[i] + y[i]) + o1[i] : (o0[i] + o1[i]) + y[i];
        }
        float ss = wsum(y[0] * y[0] + y[1] * y[1] + y[2] * y[2]);
        if (lane == 0u) part[wave][0] = ss;
        total(1u);
        const float inv = rsqrtf(tot[0] / float(kDim) + kRmsEps);
        const float* g = GP(const float, a.post_norm);
        const float* post = GP(const float, a.post) + m * 4u;
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) y[i] = y[i] * inv * g[i * 1024u + t];
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            const float w = post[c];
#pragma unroll
            for (uint32_t i = 0; i < 3u; ++i) { x[c][i] += y[i] * w; xs[c * kDim + i * 1024u + t] = x[c][i]; }
        }
        __syncthreads();
    }
    const float* fn = GP(const float, a.fn);
    float ss = 0.0f;
#pragma unroll
    for (uint32_t c = 0; c < 4u; ++c)
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) ss += x[c][i] * x[c][i];
    ss = wsum(ss);
    if (lane == 0u) part[wave][8] = ss;
    for (uint32_t k = 0; k < 8u; ++k) {
        float s = 0.0f;
        if (k < a.mixes) {
#pragma unroll
            for (uint32_t c = 0; c < 4u; ++c)
#pragma unroll
                for (uint32_t i = 0; i < 3u; ++i) s += fn[k * kWide + c * kDim + i * 1024u + t] * x[c][i];
            s = wsum(s);
        }
        if (lane == 0u) part[wave][k] = s;
    }
    total(9u);
    const float* scale = GP(const float, a.scale);
    const float* base = GP(const float, a.base);
    const float inv = rsqrtf(tot[8] / float(kWide) + kRmsEps);
    float pre[4], cur[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (uint32_t c = 0; c < 4u; ++c) {
        pre[c] = sigm(tot[c] * inv * scale[0] + base[c]) + kHcEps;
#pragma unroll
        for (uint32_t i = 0; i < 3u; ++i) cur[i] += x[c][i] * pre[c];
    }
    if (a.mixes == 8u && t < 4u) GP(float, a.post)[m * 4u + t] = sigm(tot[4u + t] * inv * scale[1] + base[4u + t]) * kHcMagnitude + kHcEps;
    ss = wsum(cur[0] * cur[0] + cur[1] * cur[1] + cur[2] * cur[2]);
    __syncthreads();
    if (lane == 0u) part[wave][0] = ss;
    total(1u);
    const float inv2 = rsqrtf(tot[0] / float(kDim) + kRmsEps);
    const float* g = GP(const float, a.next_norm);
    float* out = GP(float, a.out) + uint64_t(m) * kDim;
#pragma unroll
    for (uint32_t i = 0; i < 3u; ++i) out[i * 1024u + t] = cur[i] * inv2 * g[i * 1024u + t];
}

// ------------------------------------------------------------------ router: 16 best of 512, one group of 512 per token row
KERNEL(512) vj_hy41_topk(const TopkKA a) {
    __shared__ float key[kExperts], prob[kExperts], wt[kTopK];
    __shared__ uint32_t id[kTopK];
    const uint32_t t = threadIdx.x, m = blockIdx.y;
    prob[t] = sigm(GP(const float, a.logits)[uint64_t(m) * kExperts + t]);
    key[t] = prob[t] + GP(const float, a.bias)[t];
    if (t < kTopK) id[t] = t, wt[t] = prob[t];      // with NaN logits some ranks stay empty: an id must be an expert even then
    __syncthreads();
    uint32_t rank = 0;
    const float k = key[t];
    for (uint32_t j = 0; j < kExperts; ++j) rank += key[j] > k || (key[j] == k && j < t);
    if (rank < kTopK) id[rank] = t, wt[rank] = prob[t];
    __syncthreads();
    if (t >= kTopK) return;
    float s = 0.0f;
    for (uint32_t j = 0; j < kTopK; ++j) s += wt[j];
    const float w = wt[t] / fmaxf(s, kRouterMinSum) * a.scale;
    GP(uint32_t, a.ids)[m * kTopK + t] = id[t];
    GP(float, a.w)[m * kTopK + t] = w;
    if (a.slots) {
        ExpertSlot* e = GP(ExpertSlot, a.slots) + m * kTopK + t;
        e->gate = a.gate + uint64_t(id[t]) * a.gate_stride;
        e->up = a.up + uint64_t(id[t]) * a.up_stride;
        e->down = a.down + uint64_t(id[t]) * a.down_stride;
        e->inter = kInterShare;
        e->weight = w;
    }
}

// ------------------------------------------------------------------ routed experts, plain decoding of 8 weights per lane
DEV uint32_t byte_at(const uint8_t* p, uint32_t o) { return *GP(const uint8_t, uint64_t(p + o)); }
DEV uint32_t word_at(const uint8_t* p, uint32_t o) { return byte_at(p, o) | byte_at(p, o + 1u) << 8 | byte_at(p, o + 2u) << 16 | byte_at(p, o + 3u) << 24; }
DEV void iq4(uint32_t fmt, const uint8_t* b, uint32_t q4, float* w) {   // weights 4 q4 .. 4 q4 + 3 of a block, as dequantize_row_* of ggml
    const uint32_t ib = q4 >> 3, l = q4 >> 1 & 3u, half = q4 & 1u;
    const float d = h2f(uint16_t(byte_at(b, 0) | byte_at(b, 1) << 8));
    if (fmt == kIQ4_XS) {
        const uint32_t sh = byte_at(b, 2) | byte_at(b, 3) << 8, sl = byte_at(b, 4 + ib / 2);
        const float dl = d * float(int32_t(((sl >> (4 * (ib & 1u))) & 15u) | ((sh >> (2 * ib)) & 3u) << 4) - 32);
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) {
            const uint32_t q = byte_at(b, 8 + 16 * ib + (q4 & 3u) * 4u + j);
            w[j] = dl * float(iqt::kvalues_iq4nl[l < 2u ? q & 15u : q >> 4]);
        }
        return;
    }
    uint32_t grid, signs;
    float db;
    if (fmt == kIQ2_XXS) {
        const uint32_t a1 = word_at(b, 2 + 8 * ib + 4);
        grid = uint32_t(iqt::iq2xxs_grid[byte_at(b, 2 + 8 * ib + l)] >> (32u * half));
        signs = iqt::ksigns_iq2xs[(a1 >> (7 * l)) & 127u];
        db = d * (0.5f + float(a1 >> 28)) * 0.25f;
    } else if (fmt == kIQ2_S) {
        const uint32_t sc = byte_at(b, 74 + ib);
        grid = uint32_t(iqt::iq2s_grid[byte_at(b, 2 + 4 * ib + l) | ((byte_at(b, 66 + ib) << (8 - 2 * l)) & 0x300u)] >> (32u * half));
        signs = byte_at(b, 34 + 4 * ib + l);
        db = d * (0.5f + float(l < 2u ? sc & 15u : sc >> 4)) * 0.25f;
    } else if (fmt == kIQ3_XXS) {
        const uint32_t aux = word_at(b, 66 + 4 * ib);
        grid = iqt::iq3xxs_grid[byte_at(b, 2 + 8 * ib + 2 * l + half)];
        signs = iqt::ksigns_iq2xs[(aux >> (7 * l)) & 127u];
        db = d * (0.5f + float(aux >> 28)) * 0.5f;
    } else {   // IQ3_S: d, qs[64], qh[8], signs[32], scales[4]
        const uint32_t qh = byte_at(b, 66 + ib), sc = byte_at(b, 106 + ib / 2);
        grid = iqt::iq3s_grid[byte_at(b, 2 + 8 * ib + 2 * l + half) | ((qh << (8u - 2 * l - half)) & 256u)];
        signs = byte_at(b, 74 + 4 * ib + l);
        db = d * float(1u + 2u * ((sc >> (4 * (ib & 1u))) & 15u));
    }
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const float v = db * float((grid >> (8 * j)) & 255u);
        w[j] = signs >> (4u * half + j) & 1u ? -v : v;
    }
}
DEV float iq_row(uint32_t fmt, const uint8_t* row, const float* x, uint32_t blocks, uint32_t lane) {
    float s = 0.0f;
    for (uint32_t k = 0; k < blocks; ++k) {
        float w[4];
        iq4(fmt, row + k * block_bytes(fmt), lane, w);
#pragma unroll
        for (uint32_t j = 0; j < 4u; ++j) s = fmaf(w[j], x[k * 256u + lane * 4u + j], s);
    }
    return wsum(s);
}
// Grid (128, M * 16): four rows of one expert per group.
KERNEL(256) vj_hy41_expert_up(const ExpertUpKA a) {
    const uint32_t lane = threadIdx.x & 63u, r = blockIdx.x * 4u + (threadIdx.x >> 6), slot = blockIdx.y, m = slot / kTopK;
    const uint32_t e = GP(const uint32_t, a.ids)[slot];
    const float* u = GP(const float, a.u) + uint64_t(m) * kLatent;
    const float g = iq_row(a.gate_fmt, GP(const uint8_t, a.gate) + uint64_t(e) * a.gate_stride + r * row_bytes(a.gate_fmt, kLatent), u, 6u, lane);
    const float v = iq_row(a.up_fmt, GP(const uint8_t, a.up) + uint64_t(e) * a.up_stride + r * row_bytes(a.up_fmt, kLatent), u, 6u, lane);
    if (lane == 0u) GP(float, a.a)[slot * 512u + r] = silu(fminf(g, a.clamp)) * fminf(fmaxf(v, -a.clamp), a.clamp);
}
// Grid (384, M): four output rows per group, each the weighted sum over the 16 experts.
KERNEL(256) vj_hy41_expert_down(const ExpertDownKA a) {
    const uint32_t lane = threadIdx.x & 63u, r = blockIdx.x * 4u + (threadIdx.x >> 6), m = blockIdx.y;
    float s = 0.0f;
    for (uint32_t j = 0; j < kTopK; ++j) {
        const uint32_t slot = m * kTopK + j, e = GP(const uint32_t, a.ids)[slot];
        const float w = GP(const float, a.w)[slot];
        s += w * iq_row(a.down_fmt, GP(const uint8_t, a.down) + uint64_t(e) * a.down_stride + r * row_bytes(a.down_fmt, kInterShare),
                        GP(const float, a.a) + uint64_t(slot) * kInterShare, 2u, lane);
    }
    if (lane == 0u) GP(float, a.out)[uint64_t(m) * kLatent + r] = s;
}

// ------------------------------------------------------------------ attention
DEV uint64_t cell_at(uint32_t pos, uint32_t d, uint32_t sparse) { return sparse ? sparse_at(pos, d) : uint64_t(pos % kWindowRing) * kKvRow + d; }
// qr = rms(qa) * norm; kv: key rope, latent norm, cache row. One group of 1024 per token row.
KERNEL(1024) vj_hy41_query_norm(const QueryNormKA a) {
    __shared__ float part[16][2], tot[2];
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6, m = blockIdx.y;
    const float q = GP(const float, a.qa)[uint64_t(m) * kQRank + t];
    const float* kv = GP(const float, a.kv) + uint64_t(m) * kKvRow;
    const float l = t < kKvRank ? kv[t] : 0.0f;
    const float s0 = wsum(q * q), s1 = wsum(l * l);
    if (lane == 0u) part[wave][0] = s0, part[wave][1] = s1;
    __syncthreads();
    if (t < 2u) { float s = 0.0f; for (uint32_t w = 0; w < 16u; ++w) s += part[w][t]; tot[t] = s; }
    __syncthreads();
    GP(float, a.qr)[uint64_t(m) * kQRank + t] = q * rsqrtf(tot[0] / float(kQRank) + kRmsEps) * GP(const float, a.qa_norm)[t];
    if (!a.cache) return; // striped: only the pool owner appends, but every card needs qr
    uint16_t* cache = GP(uint16_t, a.cache);
    const uint32_t pos = a.pos + m;
    if (t < kKvRank) cache[cell_at(pos, t, a.sparse)] = f2h(l * rsqrtf(tot[1] / float(kKvRank) + kRmsEps) * GP(const float, a.kv_norm)[t]);
    else if (t < kKvRank + kRot / 2u) {      // interleaved pairs
        const uint32_t i = t - kKvRank;
        const float* cs = GP(const float, a.rope) + m * kRot + 2u * i;
        const float x = kv[kKvRank + 2u * i], y = kv[kKvRank + 2u * i + 1u];
        cache[cell_at(pos, kKvRank + 2u * i, a.sparse)] = f2h(x * cs[0] - y * cs[1]);
        cache[cell_at(pos, kKvRank + 2u * i + 1u, a.sparse)] = f2h(y * cs[0] + x * cs[1]);
    }
}
// qh[h] = [k_b[h] . q[h][0..192) | rope(q[h][192..256))]. Grid (nh, M), 576 threads used of 1024: thread = output value.
KERNEL(1024) vj_hy41_absorb(const AbsorbKA a) {
    __shared__ float qs[kHeadDim];
    const uint32_t t = threadIdx.x, h = blockIdx.x, m = blockIdx.y;
    if (t < kHeadDim) qs[t] = GP(const float, a.q)[(uint64_t(m) * a.nh + h) * kHeadDim + t];
    __syncthreads();
    float* out = GP(float, a.qh) + (uint64_t(m) * a.nh + h) * kKvRow;
    if (t < kKvRank) {
        const uint8_t* row = GP(const uint8_t, a.k_b) + (uint64_t(h) * kKvRank + t) * q8_stride(kNope);
        float s = 0.0f;
        for (uint32_t b = 0; b < kNope / 32u; ++b) {
            const float d = h2f(*GP(const uint16_t, uint64_t(row + kNope + 2u * b)));
            float v = 0.0f;
            for (uint32_t i = 0; i < 32u; i += 4u) {
                const uint32_t q = *GP(const uint32_t, uint64_t(row + b * 32u + i));
                v += float(int8_t(q)) * qs[b * 32u + i] + float(int8_t(q >> 8)) * qs[b * 32u + i + 1u] + float(int8_t(q >> 16)) * qs[b * 32u + i + 2u] + float(int8_t(q >> 24)) * qs[b * 32u + i + 3u];
            }
            s += d * v;
        }
        out[t] = s;
    } else if (t < kKvRank + kRot / 2u) {
        const uint32_t i = t - kKvRank;
        const float* cs = GP(const float, a.rope) + m * kRot + 2u * i;
        const float x = qs[kNope + 2u * i], y = qs[kNope + 2u * i + 1u];
        out[kKvRank + 2u * i] = x * cs[0] - y * cs[1];
        out[kKvRank + 2u * i + 1u] = y * cs[0] + x * cs[1];
    }
}
// Scores, softmax with the sink, weighted latents of one head. Grid (nh, M), block 256. Cells: the last 512 (window) or all of 0..pos
// (sparse, pos < 2048), beyond that the pools in sel.
DEV uint32_t seen(const AttendKA& a, uint32_t first, uint32_t i) { return a.sel ? GP(const uint32_t, a.sel)[i / kPool] * kPool + i % kPool : first + i; }   // a position with the same cell
KERNEL(256) vj_hy41_attend(const AttendKA a) {
    __shared__ float sc[kTopPositions], wm[4];
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6, h = blockIdx.x, m = blockIdx.y, pos = a.pos + m;
    const uint32_t first = a.sparse || pos + 1u < kWindow ? 0u : pos + 1u - kWindow, n = a.sel ? (kTopPools - 1u) * kPool + pos % kPool + 1u : pos + 1u - first;
    const float* q = GP(const float, a.qh) + (uint64_t(m) * a.nh + h) * kKvRow;
    const uint16_t* c = GP(const uint16_t, a.cache);
    if (n > kTopPositions) return;            // the host refuses this before
    float best = GP(const float, a.sinks)[h];
    for (uint32_t i = wave; i < n; i += 4u) {
        const uint16_t* row = c + cell_at(seen(a, first, i), 0u, a.sparse);
        const uint32_t step = a.sparse ? kPool : 1u;
        float s = 0.0f;
#pragma nounroll
        for (uint32_t k = 0; k < 9u; ++k) s = fmaf(q[k * 64u + lane], h2f(row[(k * 64u + lane) * step]), s);
        s = wsum(s) * (1.0f / 16.0f);
        if (lane == 0u) sc[i] = s;
        best = fmaxf(best, s);
    }
    if (lane == 0u) wm[wave] = best;
    __syncthreads();
    const float top = fmaxf(fmaxf(wm[0], wm[1]), fmaxf(wm[2], wm[3]));
    __syncthreads();
    float z = 0.0f;
    for (uint32_t i = t; i < n; i += 256u) { const float e = expf(sc[i] - top); sc[i] = e; z += e; }
    z = wsum(z);
    __syncthreads();
    if (lane == 0u) wm[wave] = z;
    __syncthreads();
    const float inv = 1.0f / (wm[0] + wm[1] + wm[2] + wm[3] + expf(GP(const float, a.sinks)[h] - top));
    float v0 = 0.0f, v1 = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        const uint16_t* row = c + cell_at(seen(a, first, i), 0u, a.sparse);
        const uint32_t step = a.sparse ? kPool : 1u;
        const float p = sc[i];
        v0 = fmaf(p, h2f(row[t * step]), v0);
        v1 = fmaf(p, h2f(row[(t + 256u) * step]), v1);
    }
    float* out = GP(float, a.lat) + (uint64_t(m) * a.nh + h) * kKvRank;
    out[t] = v0 * inv;
    out[t + 256u] = v1 * inv;
}
// o[c] = (v_b row c . lat[c / 256]) * sigmoid(gate[c]). Grid (nh * 64, M), four rows per group.
KERNEL(256) vj_hy41_values(const ValuesKA a) {
    const uint32_t lane = threadIdx.x & 63u, c = blockIdx.x * 4u + (threadIdx.x >> 6), h = c / kHeadDim, m = blockIdx.y;
    const float* z = GP(const float, a.lat) + (uint64_t(m) * a.nh + h) * kKvRank;
    const uint8_t* row = GP(const uint8_t, a.v_b) + uint64_t(c) * q8_stride(kKvRank);
    float s = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < 2u; ++k) {
        const uint32_t i = k * 256u + lane * 4u, q = *GP(const uint32_t, uint64_t(row + i));
        const float d = h2f(*GP(const uint16_t, uint64_t(row + kKvRank + i / 32u * 2u)));
        s += d * (float(int8_t(q)) * z[i] + float(int8_t(q >> 8)) * z[i + 1u] + float(int8_t(q >> 16)) * z[i + 2u] + float(int8_t(q >> 24)) * z[i + 3u]);
    }
    s = wsum(s);
    const uint64_t at = uint64_t(m) * a.nh * kHeadDim + c;
    if (lane == 0u) GP(float, a.o)[at] = s * sigm(GP(const float, a.gate)[at]);
}

// ------------------------------------------------------------------ index of the sparse layers: raw row and, on the last member, the pool key
// ik = rms(k . x) * norm; iv, ig = value, gate . ik; raw ring row fp16 [iv | ig]; pool = softmax over 4 members per channel.
KERNEL(256) vj_hy41_index_store(const IndexStoreKA a) {
    __shared__ float ik[kIdxDim], pk[kIdxDim], part[4];
    const uint32_t t = threadIdx.x, wave = t >> 6, lane = t & 63u, pos = a.pos;
    const float x = t < kIdxDim ? GP(const float, a.ik)[t] : 0.0f;
    float ss = wsum(x * x);
    if (lane == 0u) part[wave] = ss;
    __syncthreads();
    if (t < kIdxDim) ik[t] = x * rsqrtf((part[0] + part[1]) / float(kIdxDim) + kRmsEps) * GP(const float, a.k_norm)[t];
    __syncthreads();
    const uint32_t c = t % kIdxDim;
    const float* w = GP(const float, t < kIdxDim ? a.value : a.gate) + c * kIdxDim;
    float s = 0.0f;
    for (uint32_t i = 0; i < kIdxDim; ++i) s += w[i] * ik[i];
    GP(uint16_t, a.raw)[uint64_t(pos % kRawRing) * 256u + t] = f2h(s);
    if (a.reset_sync && t < a.pad) GP(uint32_t, a.reset_sync)[t] = 0;
    if (!a.keys || pos % kPool != kPool - 1u) return;
    // The other three members come from the ring, this one from the value just rounded.
    float v = 0.0f;
    const uint16_t* raw = GP(const uint16_t, a.raw);
    const float* ape = GP(const float, a.ape);
    __syncthreads();
    if (t < kIdxDim) {
        float g[4], iv[4], top = -INFINITY, z = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) {
            const uint16_t* r = raw + uint64_t((pos - 3u + k) % kRawRing) * 256u;
            iv[k] = h2f(r[t]);
            g[k] = h2f(r[t + kIdxDim]) + ape[k * kIdxDim + t];
            top = fmaxf(top, g[k]);
        }
#pragma unroll
        for (uint32_t k = 0; k < 4u; ++k) { const float e = expf(g[k] - top); z += e; v += e * iv[k]; }
        v /= z;
    }
    ss = wsum(v * v);
    if (lane == 0u) part[wave] = ss;
    __syncthreads();
    if (t < kIdxDim) pk[t] = v * rsqrtf((part[0] + part[1]) / float(kIdxDim) + kRmsEps) * GP(const float, a.c_norm)[t];
    __syncthreads();
    float out = t < kIdxDim ? pk[t] : 0.f;
    if (t < kIdxDim && t >= kIdxDim - kRot) {               // the last 64 turn by the position of the first member
        const uint32_t i = (t - (kIdxDim - kRot)) / 2u, b = kIdxDim - kRot + 2u * i;
        const float* cs = GP(const float, a.pool_rope) + 2u * i;
        out = t & 1u ? pk[b + 1u] * cs[0] + pk[b] * cs[1] : pk[b] * cs[0] - pk[b + 1u] * cs[1];
    }
    const uint64_t tile = key_row(pos / kPool);
    if (t < kIdxDim) GP(float, a.keys)[tile * kIdxDim + t] = out;
    if (!a.screen) return;
    // Same screen as index_append, from the exact plain key. All waves cross every barrier.
    float peak = fabsf(out);
    for (uint32_t i = 32; i; i >>= 1) peak = fmaxf(peak, __shfl_xor(peak, i, 64));
    if (!lane) part[wave] = peak;
    __syncthreads();
    peak = fmaxf(part[0], part[1]);
    const float scale = peak > 0 ? peak / 127.f : 1.f, q = rintf(out / scale), d = out - q * scale;
    const float e = wsum(d*d), n = wsum(q*q);
    __syncthreads();
    if (!lane && wave < 2) { part[wave] = e; part[2+wave] = n; }
    const uint64_t base = a.screen + tile * kScreenBytes;
    if (t < kIdxDim) GP(int8_t, base)[t] = int8_t(q);
    __syncthreads();
    if (!t) {
        GP(float, base)[32] = scale;
        GP(float, base)[33] = sqrtf(part[0]+part[1])*1.00001f + 1e-6f*peak;
        GP(float, base)[34] = sqrtf(part[2]+part[3])*scale*1.00001f;
        GP(float, base)[35] = 0;
    }
}

KERNEL(512) vj_hy41_index_query(const IndexQueryKA a) {
    const uint32_t i = threadIdx.x & 31u;
    float* v = GP(float, a.iq) + (threadIdx.x >> 5) * kIdxDim + (kIdxDim - kRot) + 2u * i;
    const float* cs = GP(const float, a.rope) + 2u * i;
    const float x = v[0], y = v[1];
    v[0] = x * cs[0] - y * cs[1];
    v[1] = y * cs[0] + x * cs[1];
}
KERNEL(256) vj_hy41_index_score(const IndexScoreKA a) {
    const uint32_t lane = threadIdx.x & 63u;
    const float* iq = GP(const float, a.iq);
    for (uint32_t k = threadIdx.x >> 6; k < 256u; k += 4u) {
        const uint32_t b = blockIdx.x * 256u + k;
        if (b >= a.n) return;
        const float* key = GP(const float, a.keys) + uint64_t(key_row(b)) * kIdxDim;
        const float k0 = key[lane], k1 = key[lane + 64u];
        float s = 0.0f;
        for (uint32_t j = 0; j < kIdxHeads; ++j) s += GP(const float, a.w)[j] * fmaxf(wsum(iq[j * kIdxDim + lane] * k0 + iq[j * kIdxDim + lane + 64u] * k1), 0.0f);
        if (lane == 0u) GP(float, a.score)[b] = s * 0.022097086912079608f;   // 1 / sqrt(2048)
    }
}
// The 511 best, ties to the lower pool: bisection over the bits of the scores, then one pass in order.
DEV uint32_t order_bits(float f) { const uint32_t u = bits(f == 0.0f ? 0.0f : f); return u >> 31 ? ~u : u | 0x80000000u; }   // -0 and +0 are equal
KERNEL(1024) vj_hy41_index_pick(const IndexPickKA a) {
    __shared__ uint32_t cnt[16], word[32];
    __shared__ uint8_t flag[1024];
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6, want = kTopPools - 1u;
    const float* score = GP(const float, a.score);
    const auto count = [&](uint32_t least) {        // scores with bits >= least, least > 0
        uint32_t c = 0;
#pragma nounroll
        for (uint32_t i = t; i < a.n; i += 1024u) c += order_bits(score[i]) >= least;
#pragma unroll
        for (uint32_t s = 1; s < 64u; s <<= 1) c += __shfl_xor(c, int(s), 64);
        if (lane == 0u) cnt[wave] = c;
        __syncthreads();
        c = 0;
#pragma nounroll
        for (uint32_t w = 0; w < 16u; ++w) c += cnt[w];
        __syncthreads();
        return c;
    };
    uint32_t cut = 0;                               // largest value with at least 511 scores at or above it
#pragma nounroll
    for (uint32_t bit = 0x80000000u; bit; bit >>= 1) if (count(cut | bit) >= want) cut |= bit;
    const uint32_t more = cut == 0xFFFFFFFFu ? 0u : count(cut + 1u);
    uint32_t out = 0, ties = want - more;           // ties still to take
#pragma nounroll
    for (uint32_t base = 0; base < a.n; base += 1024u) {
        const uint32_t i = base + t, o = i < a.n ? order_bits(score[i]) : 0u;
        // equal scores: rank among the equal ones of this batch
        flag[t] = i < a.n && o == cut;
        __syncthreads();
        if (t < 32u) {
            uint32_t w = 0;
#pragma nounroll
            for (uint32_t k = 0; k < 32u; ++k) w |= uint32_t(flag[t * 32u + k]) << k;
            word[t] = w;
        }
        __syncthreads();
        uint32_t before = 0, all = 0;
#pragma nounroll
        for (uint32_t k = 0; k < 32u; ++k) { const uint32_t c = __builtin_popcount(word[k]); all += c; before += k < t / 32u ? c : k == t / 32u ? __builtin_popcount(word[k] & ((1u << (t & 31u)) - 1u)) : 0u; }
        __syncthreads();
        const bool in = i < a.n && (o > cut || (o == cut && before < ties));
        ties = ties > all ? ties - all : 0u;
        flag[t] = in;
        __syncthreads();
        if (t < 32u) {
            uint32_t w = 0;
#pragma nounroll
            for (uint32_t k = 0; k < 32u; ++k) w |= uint32_t(flag[t * 32u + k]) << k;
            word[t] = w;
        }
        __syncthreads();
        before = 0, all = 0;
#pragma nounroll
        for (uint32_t k = 0; k < 32u; ++k) { const uint32_t c = __builtin_popcount(word[k]); all += c; before += k < t / 32u ? c : k == t / 32u ? __builtin_popcount(word[k] & ((1u << (t & 31u)) - 1u)) : 0u; }
        if (in && out + before < want) GP(uint32_t, a.sel)[out + before] = key_row(i);
        out += all;
        __syncthreads();
    }
    if (t == 0u) GP(uint32_t, a.sel)[want] = key_row(a.own);
}

// ------------------------------------------------------------------ Engram (layers 1, 11, 21, 31), before the attention site
KERNEL(256) vj_hy41_engram_rows(const EngramKA a) {   // grid (6, M): rn = rms(row) * norm, 96 values a row
    const uint32_t i = blockIdx.x * 256u + threadIdx.x, m = blockIdx.y, r = i / 96u, c = i % 96u;
    const float* row = GP(const float, a.rows) + uint64_t(m) * 1536u + r * 96u;
    float s = 0.0f;
    for (uint32_t k = 0; k < 96u; ++k) s += row[k] * row[k];
    GP(float, a.rn)[uint64_t(m) * 1536u + i] = row[c] * rsqrtf(s / 96.0f + kEngramEps) * GP(const float, a.norm)[i];
}
KERNEL(1024) vj_hy41_engram_apply(const EngramKA a) {  // one group per token row, after kv = engram_kv . rn
    __shared__ float part[16][5], tot[5];
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6, m = blockIdx.y;
    const float* kv = GP(const float, a.kv) + uint64_t(m) * 15360u;
    const float* kb = GP(const float, a.kv_b);
    float* x = GP(float, a.streams) + uint64_t(m) * kWide;
    const float* gw = GP(const float, a.gate);
    float gate[4], inv_v = 0.0f;
#pragma nounroll
    for (uint32_t c = 0; c < 5u; ++c) {      // four keys, then the value (its norm only)
        float sk = 0.0f, sx = 0.0f, dot = 0.0f;
#pragma nounroll
        for (uint32_t i = 0; i < 3u; ++i) {
            const uint32_t j = i * 1024u + t;
            const float k = kv[c * kDim + j] + kb[c * kDim + j];
            sk += k * k;
            if (c < 4u) { const float v = x[c * kDim + j]; sx += v * v; dot += v * k * gw[c * kDim + j]; }
        }
        sk = wsum(sk), sx = wsum(sx), dot = wsum(dot);
        if (lane == 0u) part[wave][0] = sk, part[wave][1] = sx, part[wave][2] = dot;
        __syncthreads();
        if (t < 3u) { float s = 0.0f; for (uint32_t w = 0; w < 16u; ++w) s += part[w][t]; tot[t] = s; }
        __syncthreads();
        const float ik = rsqrtf(tot[0] / float(kDim) + kEngramEps);
        if (c == 4u) inv_v = ik;
        else {
            const float d = tot[2] * ik * rsqrtf(tot[1] / float(kDim) + kEngramEps) * rsqrtf(float(kDim));
            const float r = sqrtf(fmaxf(fabsf(d), 1e-6f));
            gate[c] = sigm(d < 0.0f ? -r : r);
        }
        __syncthreads();
    }
    const float* gamma = GP(const float, a.gamma);
    const float* sc = GP(const float, a.scale);
#pragma nounroll
    for (uint32_t i = 0; i < 3u; ++i) {
        const uint32_t j = i * 1024u + t;
        const float s = (kv[4u * kDim + j] + kb[4u * kDim + j]) * inv_v * gamma[j];
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) x[c * kDim + j] += s * (gate[c] + sc[c * kDim + j]);
    }
}

// ------------------------------------------------------------------ start and end of a step
KERNEL(1024) vj_hy41_begin(const BeginKA a) {          // grid (12, M): the embedding on all four streams
    const uint32_t i = blockIdx.x * 1024u + threadIdx.x;
    GP(float, a.streams)[uint64_t(blockIdx.y) * kWide + i] = GP(const float, a.embedding)[uint64_t(blockIdx.y) * kDim + i % kDim];
}
KERNEL(1024) vj_hy41_argmax(const ArgmaxKA a) {        // one group per token row: best of this card's share, ties to the lower id
    __shared__ float v[16];
    __shared__ uint32_t id[16];
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6;
    const float* x = GP(const float, a.logits) + uint64_t(blockIdx.y) * a.n;
    float best = -INFINITY;
    uint32_t at = 0xFFFFFFFFu;
    for (uint32_t i = t; i < a.n; i += 1024u) if (x[i] > best) best = x[i], at = i;
#pragma unroll
    for (uint32_t s = 1; s < 64u; s <<= 1) {
        const float o = __shfl_xor(best, int(s), 64);
        const uint32_t p = __shfl_xor(at, int(s), 64);
        if (o > best || (o == best && p < at)) best = o, at = p;
    }
    if (lane == 0u) v[wave] = best, id[wave] = at;
    __syncthreads();
    if (t) return;
    for (uint32_t w = 1; w < 16u; ++w) if (v[w] > best || (v[w] == best && id[w] < at)) best = v[w], at = id[w];
    GP(float, a.best)[blockIdx.y * 2u] = best;
    GP(uint32_t, a.best)[blockIdx.y * 2u + 1u] = at + a.first;
}
KERNEL(256) vj_hy41_copy(const CopyKA a) {             // u32 words, for uploads, read-back and fills (src 0)
    const uint64_t i = uint64_t(blockIdx.x) * 256u + threadIdx.x;
    if (i < a.words) GP(uint32_t, a.dst)[i] = a.src ? GP(const uint32_t, a.src)[i] : 0u;
}
