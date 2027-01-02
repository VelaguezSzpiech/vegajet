// SPDX-License-Identifier: AGPL-3.0-only
// Switch @core2 (core/hy41_lin_step.hpp): vj_hy41_lin_query (attention core, index_store, gate rows) with the same arguments, groups, operations and
// order of operations, so the same bits. What differs:
//   16 instead of 18 KiB of local memory (the rotary part of the keys goes from memory to registers): four groups a unit instead of three. With 512
//   positions in the window there are 184 groups and there were places for 180: four gate rows began when the core was done and the card waited for them.
//   A group with several blocks asks for the next block while it adds up the values of this one; the query and the first block come in one trip.
//   The window reads two dimensions a load instead of one. The last group of a chunk asks for the first partial sums together with their weights.
//   index_store asks for its input, the norm and the weights without waiting for each other, two batches of weights on their way.
// No group waits for another one. Compile with -ffp-contract=off.
#define VJ_HY_LIN
#define VJ_HY_QUERY
#define VJ_HY_NO_ENTRY
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "core/hy41_lin.hpp"
#include "ops/kernels/hy41/vj_hy41_beside.hip"
namespace {
#define AHEAD_BAR() __builtin_amdgcn_sched_barrier(0)
#ifdef HY41_EMU
inline float late_zero() { return 0.f; }
#else
__device__ __forceinline__ float late_zero() { float v; asm volatile("v_mov_b32_e32 %0, 0" : "=v"(v)); return v; }      // stays where it stands: no register while the first trip is under way
#endif
__device__ __forceinline__ uint32_t flip1(uint32_t v) { return simd::bits(flip<1>(simd::flt(v))); }
// base in scalar registers, off in one vector register, imm in the instruction
template <class T> __device__ __forceinline__ T at(uint64_t base, uint32_t off, uint32_t imm) { T v; __builtin_memcpy(&v, gp<const uint8_t>(base) + off + imm, sizeof v); return v; }

// One block of 16 positions as one wave needs it: the 512 value dimensions of its own four positions, the rotary part of all sixteen.
struct Block { uint32_t v[16], rot[8]; };
template <bool Sparse> __device__ __forceinline__ void ask(Block& b, const BesideKA& a, uint32_t k, uint32_t wave, uint32_t lane) {
    if constexpr (Sparse) {
        uint32_t row[4];
        UN for (uint32_t w = 0; w < 4u; ++w) {
            const uint32_t start = k * kBesideBlock + w * 4u;
            uint32_t p = start / 4u;
            if (start >= a.n) p = 0u;
            else if (a.sel) p = reinterpret_cast<q8s::C<uint32_t>>(a.sel)[p];
            row[w] = p * (kKvRow * kPool * 2u);
        }
        const uint64_t own = a.cache + (wave == 0u ? row[0] : wave == 1u ? row[1] : wave == 2u ? row[2] : row[3]);
        UN for (uint32_t d = 0; d < 8u; ++d) { const Four f = at<Four>(own, lane * 8u, d * 512u); b.v[2u * d] = f.x; b.v[2u * d + 1u] = f.y; }
        UN for (uint32_t w = 0; w < 4u; ++w) { const Four f = at<Four>(a.cache + row[w] + 4096u, lane * 8u, 0u); b.rot[2u * w] = f.x; b.rot[2u * w + 1u] = f.y; }
    } else {
    const auto row = [&](uint32_t i) { const uint32_t p = k * kBesideBlock + i; return (p < a.n ? a.first + p : a.first) % kWindowRing * uint32_t(kCacheRowBytes); };
    UN for (uint32_t r = 0; r < 4u; ++r) {                       // two dimensions a lane and load
        const uint64_t own = a.cache + row(wave * 4u + r);
        UN for (uint32_t i = 0; i < 4u; ++i) b.v[r * 4u + i] = at<uint32_t>(own, lane * 4u, i * 256u);
    }
    const uint32_t odd = lane & 1u, pair = kKvRank * 2u + (lane >> 1) * 4u;      // even lanes read positions 0 to 7 for the pair of lanes, odd ones 8 to 15
    AHEAD_BAR();
    UN for (uint32_t r = 0; r < 8u; ++r) {                       // the address of a load dies with it: no registers for eight at once
        uint32_t lo = row(r), hi = row(8u + r);
#ifndef HY41_EMU
        asm("" : "+s"(lo), "+s"(hi));                            // both in scalar registers: else the compiler works the choice out a lane and keeps parts of it
#endif
        b.rot[r] = at<uint32_t>(a.cache, (odd ? hi : lo) + pair, 0u);
        AHEAD_BAR();
    }
    }
}
template <bool Sparse> __device__ __forceinline__ void put(const Block& b, uint32_t wave, uint32_t lane, Four* four) {
    Four* const own = four + wave * kKvRank;
    if constexpr (Sparse) UN for (uint32_t d = 0; d < 8u; ++d) own[d * 64u + lane] = Four{b.v[2u * d], b.v[2u * d + 1u]};
    else UN for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t x = b.v[i], y = b.v[4u + i], z = b.v[8u + i], w = b.v[12u + i];
        own[(i * 64u + lane) * 2u] = Four{(x & 0xffffu) | y << 16, (z & 0xffffu) | w << 16};
        own[(i * 64u + lane) * 2u + 1u] = Four{x >> 16 | (y & 0xffff0000u), z >> 16 | (w & 0xffff0000u)};
    }
}

template <bool Sparse> __device__ __forceinline__ void core_ahead(const BesideKA& a, uint32_t g, Four* four) {
    const uint32_t c = q8s::uniform(g % a.chunks), row = q8s::uniform(g / a.chunks), lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), h = c * kBesideHeads + wave;
    const bool mine = h < a.nh;
    const uint32_t from = row * a.sub, to = from + a.sub < a.blocks ? from + a.sub : a.blocks;
    float qv[9], p[25];
    Block b;
    ask<Sparse>(b, a, from, wave, lane);
    const uint64_t qb = a.qh + uint64_t(mine ? h : 0u) * kLinRow * 4u;      // a wave without a head reads head 0 and does nothing with it
    UN for (uint32_t i = 0; i < 25u; ++i) p[i] = beside_at(qb + (i & 16u) * 256u, lane, (i & 15u) * 64u);
    AHEAD_BAR();
    put<Sparse>(b, wave, lane, four);
    AHEAD_BAR();
    UN for (uint32_t d = 0; d < 8u; ++d) qv[d] = p[d] + p[8u + d] + p[16u + d];
    qv[8] = p[24];
    AHEAD_BAR();
    float s[8], m = -__builtin_inff(), z = 0.f;
    UN for (uint32_t d = 0; d < 8u; ++d) s[d] = late_zero();
    uint32_t rot[8];
    UN for (uint32_t i = 0; i < 8u; ++i) rot[i] = b.rot[i];
#pragma nounroll
    for (uint32_t k = from;;) {
        __syncthreads();                                         // the values of this block are there
        float r[16], w16[16], keep = 1.f;
        if (mine) {
            UN for (uint32_t i = 0; i < 16u; ++i) r[i] = 0.f;
            UN for (uint32_t d = 0; d < 8u; ++d) {
                const float q = qv[d];
                UN for (uint32_t w = 0; w < 4u; ++w) {
                    const Four f = four[w * kKvRank + d * 64u + lane];
                    r[w * 4u] = fmaf(q, h2f(f.x), r[w * 4u]);
                    r[w * 4u + 1u] = fmaf(q, h2f(f.x >> 16), r[w * 4u + 1u]);
                    r[w * 4u + 2u] = fmaf(q, h2f(f.y), r[w * 4u + 2u]);
                    r[w * 4u + 3u] = fmaf(q, h2f(f.y >> 16), r[w * 4u + 3u]);
                }
                AHEAD_BAR();
            }
            const float q = qv[8];
            if constexpr (Sparse) UN for (uint32_t i = 0; i < 16u; ++i) r[i] = fmaf(q, h2f(rot[i >> 1] >> (16u * (i & 1u))), r[i]);
            else {
                const uint32_t odd = lane & 1u;
                UN for (uint32_t j = 0; j < 8u; ++j) {
                    const uint32_t x = rot[j], y = flip1(x);     // a dimension pair of position j here, of position j + 8 in the other lane
                    r[j] = fmaf(q, h2f(odd ? y >> 16 : x), r[j]);
                    r[8u + j] = fmaf(q, h2f(odd ? x >> 16 : y), r[8u + j]);
                }
            }
            AHEAD_BAR();
            float x = gather16(r, lane) * 0.0625f;
            x = k * kBesideBlock + (lane & 15u) < a.n ? x : -__builtin_inff();
            const float top = wmax(x), mn = fmaxf(m, top);
            float e = simd::expf1(x - mn);
            float zn = e + flip<8>(e); zn += flip<4>(zn); zn += flip<2>(zn); zn += flip<1>(zn);
            keep = simd::expf1(m - mn);
            z = z * keep + zn;
            m = mn;
            UN for (uint32_t i = 0; i < 16u; ++i) w16[i] = lane_of(e, i);
        }
        const auto values = [&] {
            if (mine) UN for (uint32_t d = 0; d < 8u; ++d) {
                float v = s[d] * keep;
                UN for (uint32_t w = 0; w < 4u; ++w) {
                    const Four f = four[w * kKvRank + d * 64u + lane];
                    v = fmaf(w16[w * 4u], h2f(f.x), v);
                    v = fmaf(w16[w * 4u + 1u], h2f(f.x >> 16), v);
                    v = fmaf(w16[w * 4u + 2u], h2f(f.y), v);
                    v = fmaf(w16[w * 4u + 3u], h2f(f.y >> 16), v);
                }
                s[d] = v;
                AHEAD_BAR();
            }
        };
        AHEAD_BAR();
        if (k + 1u >= to) { values(); break; }
        Block next;
        ask<Sparse>(next, a, k + 1u, wave, lane);                // on its way while the values of this block are added up
        AHEAD_BAR();
        values();
        ++k;
        __syncthreads();                                         // nobody reads the block before any more
        put<Sparse>(next, wave, lane, four);
        AHEAD_BAR();
        UN for (uint32_t i = 0; i < 8u; ++i) rot[i] = next.rot[i];
    }
    const auto lat = gp<float>(a.lat) + uint64_t(h) * kKvRank + lane;
    if (a.rows == 1u) {
        if (!mine) return;
        const float sink = q8s::cp(a.sinks)[h], t = fmaxf(m, sink), e = simd::expf1(m - t), f = e / (z * e + simd::expf1(sink - t));
        UN for (uint32_t d = 0; d < 8u; ++d) lat[d * 64u] = s[d] * f;
        return;
    }
    const auto part = gp<float>(a.tmp) + uint64_t(h * a.rows) * kBesideStride;
    if (mine) {
        const auto o = part + row * kBesideStride;
        UN for (uint32_t d = 0; d < 8u; ++d) o[d * 64u + lane] = s[d];
        if (lane < 2u) o[512u + lane] = lane ? z : m;
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    __syncthreads();
    uint32_t* word = reinterpret_cast<uint32_t*>(four);
    const auto done = gp<uint32_t>(a.done) + c;
    if (threadIdx.x == 0u) word[0] = __atomic_fetch_add(done, 1u, __ATOMIC_RELAXED);
    __syncthreads();
    if (q8s::first_lane(word[0]) != a.rows - 1u) return;      // the same word for every wave: all leave or all stay
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (threadIdx.x == 0u) *done = 0u;
    if (!mine) return;
    const uint64_t from_va = a.tmp + uint64_t(h * a.rows) * (kBesideStride * 4u);
    const float sink = q8s::cp(a.sinks)[h];
    const auto four_rows = [&](uint32_t r, auto&& weight) {      // four rows on their way at a time, added in the order of the rows
        float v[kBesideAhead][8];
        UN for (uint32_t i = 0; i < kBesideAhead; ++i) UN for (uint32_t d = 0; d < 8u; ++d) v[i][d] = beside_at(from_va + uint64_t(r + (i & ~1u)) * (kBesideStride * 4u), lane, (i & 1u) * kBesideStride + d * 64u);
        const float f = weight();
        AHEAD_BAR();
        UN for (uint32_t i = 0; i < kBesideAhead; ++i) {
            const float w = lane_of(f, r + i);
            UN for (uint32_t d = 0; d < 8u; ++d) s[d] = fmaf(w, v[i][d], s[d]);
        }
        return f;
    };
    const auto weights = [&] {
        const uint32_t of = (lane < a.rows ? lane : 0u) * (kBesideStride * 4u);
        float mt = at<float>(from_va, of, 2048u), zt = at<float>(from_va, of, 2052u);
        AHEAD_BAR();
        mt = lane < a.rows ? mt : -__builtin_inff(); zt = lane < a.rows ? zt : 0.f;
        const float t = fmaxf(sink, wmax(mt)), e = simd::expf1(mt - t);
        return e * (1.f / (wsum(zt * e) + simd::expf1(sink - t)));
    };
    UN for (uint32_t d = 0; d < 8u; ++d) s[d] = 0.f;
    uint32_t r = 0;
    float f;
    if (a.rows >= kBesideAhead) f = four_rows(0u, weights), r = kBesideAhead;      // the first partial sums are on their way with the weights
    else f = weights();
#pragma nounroll
    for (; r + kBesideAhead <= a.rows; r += kBesideAhead) four_rows(r, [&] { return f; });
#pragma nounroll
    for (; r < a.rows; ++r) {
        const float w = lane_of(f, r);
        UN for (uint32_t d = 0; d < 8u; ++d) s[d] = fmaf(w, beside_at(from_va + uint64_t(r) * (kBesideStride * 4u), lane, d * 64u), s[d]);
    }
    UN for (uint32_t d = 0; d < 8u; ++d) lat[d * 64u] = s[d];
}

// store_role of vj_hy41_beside.hip, one row: same operations and order. What it reads is asked for before the results it waits for.
__device__ __forceinline__ void store_ahead(const BesideKA& a, float* lds) {
    float* const ik = lds; float* const pk = lds + 128; float* const part = lds + 256;
    const uint32_t t = threadIdx.x, wave = q8s::uniform(t >> 6), lane = t & 63u, c = t % kIdxDim;
    const bool front = wave < 2u, close = a.keys && a.pos % kPool == kPool - 1u;
    const uint64_t w = a.tr + (front ? 0u : uint64_t(kIdxDim) * kIdxDim * 4u) + (wave & 1u) * 256u;
    float v[2][16], x = at<float>(a.ik, c * 4u, 0u);
    const float kn = at<float>(a.k_norm, c * 4u, 0u);      // the back waves read them too and do nothing with them
    const auto batch = [&](float (&o)[16], uint32_t n) {         // rows n * 16 .. + 15 of the transposed weights
        const uint64_t base = w + uint64_t(n) * (16u * kIdxDim * 4u);
        UN for (uint32_t j = 0; j < 16u; ++j) o[j] = at<float>(base + (j & 8u) * (kIdxDim * 4u), lane * 4u, (j & 7u) * (kIdxDim * 4u));
    };
    batch(v[0], 0u); batch(v[1], 1u);
    AHEAD_BAR();
    x = front ? x : 0.f;
    float ss = wsum(x * x);
    if (lane == 0u) part[wave] = ss;
    __syncthreads();
    if (front) ik[t] = x * rsqrt1((part[0] + part[1]) / float(kIdxDim) + kRmsEps) * kn;
    __syncthreads();
    const float own[2] = {ik[lane], ik[64u + lane]};
    float s = 0.0f;
    UN for (uint32_t n = 0; n < 8u; n += 2u) {
        const float o = n < 4u ? own[0] : own[1];
        const uint32_t i = (n & 3u) * 16u;
        UN for (uint32_t j = 0; j < 16u; ++j) s += v[0][j] * lane_of(o, i + j);
        AHEAD_BAR();
        if (n + 2u < 8u) batch(v[0], n + 2u);
        AHEAD_BAR();
        UN for (uint32_t j = 0; j < 16u; ++j) s += v[1][j] * lane_of(o, i + 16u + j);
        AHEAD_BAR();
        if (n + 2u < 8u) batch(v[1], n + 3u);
        AHEAD_BAR();
    }
    gp<uint16_t>(a.raw)[uint64_t(a.pos % kRawRing) * 256u + t] = f2h(s);
    if (!close) return;
    uint32_t rv[3], rg[3];
    float ap[4];
    const bool turn = front && c >= kIdxDim - kRot;
    UN for (uint32_t k = 0; k < 3u; ++k) {
        const uint64_t r = a.raw + uint64_t((a.pos - 3u + k) % kRawRing) * 512u;
        rv[k] = at<uint16_t>(r, c * 2u, 0u); rg[k] = at<uint16_t>(r, c * 2u, 256u);
    }
    UN for (uint32_t k = 0; k < 4u; ++k) ap[k] = at<float>(a.ape, c * 4u, k * kIdxDim * 4u);
    const float cn = at<float>(a.c_norm, c * 4u, 0u);
    const uint32_t pair = (c % kRot & ~1u) * 4u;
    const float cs0 = at<float>(a.pool_rope, pair, 0u), cs1 = at<float>(a.pool_rope, pair, 4u);
    AHEAD_BAR();
    lds[264 + t] = h2f(f2h(s));                                  // this member, as the ring will give it back
    __syncthreads();
    float u = 0.0f;
    if (front) {
        float gx[4], iv[4], top = -__builtin_inff(), zz = 0.0f;
        UN for (uint32_t k = 0; k < 4u; ++k) {
            iv[k] = k < 3u ? h2f(rv[k]) : lds[264 + t];
            gx[k] = (k < 3u ? h2f(rg[k]) : lds[264 + t + kIdxDim]) + ap[k];
            top = fmaxf(top, gx[k]);
        }
        UN for (uint32_t k = 0; k < 4u; ++k) { const float e = expf(gx[k] - top); zz += e; u += e * iv[k]; }
        u /= zz;
    }
    ss = wsum(u * u);
    __syncthreads();
    if (lane == 0u) part[wave] = ss;
    __syncthreads();
    if (front) pk[t] = u * rsqrt1((part[0] + part[1]) / float(kIdxDim) + kRmsEps) * cn;
    __syncthreads();
    float out = front ? pk[t] : 0.f;
    if (turn) {
        const uint32_t b = kIdxDim - kRot + ((t - (kIdxDim - kRot)) & ~1u);
        out = t & 1u ? pk[b + 1u] * cs0 + pk[b] * cs1 : pk[b] * cs0 - pk[b + 1u] * cs1;
    }
    const uint64_t tile = key_row(a.pos / kPool);
    if (front) gp<float>(a.keys)[tile * kIdxDim + t] = out;
    if (!a.screen) return;
    float peak = wmax(fabsf(out));
    if (!lane) part[wave] = peak;
    __syncthreads();
    peak = fmaxf(part[0], part[1]);
    const float scale = peak > 0 ? peak / 127.f : 1.f, q = round1(out / scale), d = out - q * scale;
    const float e = wsum(d * d), n = wsum(q * q);
    __syncthreads();
    if (!lane && wave < 2u) { part[wave] = e; part[2u + wave] = n; }
    const uint64_t base = a.screen + tile * kScreenBytes;
    if (front) gp<int8_t>(base)[t] = int8_t(q);
    __syncthreads();
    if (!t) {
        gp<float>(base)[32] = scale;
        gp<float>(base)[33] = sqrtf(part[0] + part[1]) * 1.00001f + 1e-6f * peak;
        gp<float>(base)[34] = sqrtf(part[2] + part[3]) * scale * 1.00001f;
        gp<float>(base)[35] = 0;
    }
}
}  // namespace
// One module a layer type: together they are larger than the instruction cache allows.
#ifdef VJ_CORE_SPARSE
#define VJ_CORE_NAME vj_hy41_core2_spr
#else
#define VJ_CORE_NAME vj_hy41_core2_win
#endif
extern "C" __global__ __launch_bounds__(256, 1) __attribute__((amdgpu_num_vgpr(64))) void VJ_CORE_NAME(BesideKA a) {
    __shared__ Four lds[4u * kKvRank];                           // 16 KiB: four groups a unit, four waves a SIMD, 64 registers each
    const uint32_t g = q8s::uniform(blockIdx.x);
#ifdef VJ_CORE_SPARSE
    if (!a.sparse) return;
    if (g < a.core) core_ahead<true>(a, g, lds);
    else if (g < a.core + a.store) store_ahead(a, reinterpret_cast<float*>(lds));
#else
    if (a.sparse || a.store) return;
    if (g < a.core) core_ahead<false>(a, g, lds);
#endif
    else if (g - a.core - a.store < a.gate_tiles) gate_role(a, g - a.core - a.store, reinterpret_cast<float*>(lds));
}
