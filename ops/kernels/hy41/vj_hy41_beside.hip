// SPDX-License-Identifier: AGPL-3.0-only
// Attention core, index_store and the rows of attn_gate in one launch (core/hy41_beside.hpp). Compile with -ffp-contract=off.
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "core/hy41_beside.hpp"
#ifndef HY41_EMU
#include "ops/kernels/vj_ds41_lane_dpp.hiph"
#endif
namespace {
using namespace vegajet::hy41;
using simd::gp;
#define UN _Pragma("unroll")
#ifdef HY41_EMU
template <unsigned X> inline float flip(float v) { return __shfl_xor(v, X, 64); }
inline float lane_of(float v, uint32_t i) { uint64_t u = 0; memcpy(&u, &v, 4); const uint64_t* b = ::emu::wave_exchange(u); float r; memcpy(&r, &b[i], 4); return r; }
inline float rsqrt1(float x) { return 1.0f / sqrtf(x); }
inline float round1(float x) { return rintf(x); }
#else
// value of lane (own ^ X); 15 and 7 are the row mirror and the half row mirror
template <unsigned X> __device__ __forceinline__ float flip(float v) {
    if constexpr (X == 15u) return vjlane::dpp<0x140>(v);
    else if constexpr (X == 7u) return vjlane::dpp<0x141>(v);
    else return vjlane::xr<X>(v);
}
__device__ __forceinline__ float lane_of(float v, uint32_t i) { return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), i)); }
__device__ __forceinline__ float rsqrt1(float x) { return rsqrtf(x); }
__device__ __forceinline__ float round1(float x) { return rintf(x); }
#endif
__device__ __forceinline__ float h2f(uint32_t b) { return simd::half(b & 0xffffu); }
__device__ __forceinline__ uint16_t f2h(float v) { const _Float16 h = _Float16(v); uint16_t b; __builtin_memcpy(&b, &h, 2); return b; }
__device__ __forceinline__ float wsum(float v) { v += flip<1>(v); v += flip<2>(v); v += flip<4>(v); v += flip<8>(v); v += flip<16>(v); return v + flip<32>(v); }
__device__ __forceinline__ float wmax(float v) {
    v = fmaxf(v, flip<1>(v)); v = fmaxf(v, flip<2>(v)); v = fmaxf(v, flip<4>(v)); v = fmaxf(v, flip<8>(v)); v = fmaxf(v, flip<16>(v)); return fmaxf(v, flip<32>(v));
}
// 16 values per lane -> lane l holds the sum over the wave of value l & 15.
template <unsigned X, uint32_t N> __device__ __forceinline__ void halve(float (&r)[16], bool upper) {
    UN for (uint32_t i = 0; i < N / 2u; ++i) {
        const float x = r[i], y = r[i + N / 2u];
        r[i] = (upper ? y : x) + flip<X>(upper ? x : y);
    }
}
__device__ __forceinline__ float gather16(float (&r)[16], uint32_t lane) {
    halve<15u, 16u>(r, lane & 8u); halve<7u, 8u>(r, lane & 4u); halve<2u, 4u>(r, lane & 2u); halve<1u, 2u>(r, lane & 1u);
    const float v = r[0] + flip<16>(r[0]);
    return v + flip<32>(v);
}
#ifdef HY41_EMU
using Four = uint2;                    // one dimension of four positions, FP16
#else
typedef uint32_t Four __attribute__((ext_vector_type(2)));
#endif

#ifdef VJ_HY_QUERY                             // core/hy41_lin.hpp, @query: the same operations in the same order, fewer trips to memory one after the other
constexpr uint32_t kBesideAhead = 4u;
// base in scalar registers, the lane in one vector register, `at` (floats, below 1024) in the instruction
__device__ __forceinline__ float beside_at(uint64_t base, uint32_t lane, uint32_t at) { float v; __builtin_memcpy(&v, gp<const uint8_t>(base) + (lane << 2) + at * 4u, 4); return v; }
#endif
__device__ __forceinline__ void core_role(const BesideKA& a, uint32_t g, Four* four) {
    const uint32_t c = g % a.chunks, row = g / a.chunks, lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), h = c * kBesideHeads + wave;
    const bool mine = h < a.nh;
    const uint32_t from = row * a.sub, to = from + a.sub < a.blocks ? from + a.sub : a.blocks;
#ifdef VJ_HY_LIN
    const auto qh = gp<const float>(a.qh) + uint64_t(h) * kLinRow + lane;
#else
    const auto qh = gp<const float>(a.qh) + uint64_t(h) * kKvRow + lane;
#endif
#ifdef VJ_HY_QUERY
    // The whole query in one trip, once for all blocks: beside the gate rows every trip to card memory takes 2 to 3 us.
    // The barriers keep the compiler from spreading the loads over nine trips.
    float qv[9];
    UN for (uint32_t d = 0; d < 9u; ++d) qv[d] = 0.f;
    if (mine) {
        const uint64_t qb = a.qh + uint64_t(h) * kLinRow * 4u;
        float p[25];
        UN for (uint32_t i = 0; i < 25u; ++i) p[i] = beside_at(qb + (i & 16u) * 256u, lane, (i & 15u) * 64u);
        __builtin_amdgcn_sched_barrier(0);
        UN for (uint32_t d = 0; d < 8u; ++d) qv[d] = p[d] + p[8u + d] + p[16u + d];
        qv[8] = p[24];
        __builtin_amdgcn_sched_barrier(0);
    }
#endif
    float s[8], m = -__builtin_inff(), z = 0.f;
    UN for (uint32_t d = 0; d < 8u; ++d) s[d] = 0.f;
#pragma nounroll
    for (uint32_t k = from; k < to; ++k) {
        const uint32_t start = k * kBesideBlock + wave * 4u;
        if (k != from) __syncthreads();
        if (a.sparse) {
            uint32_t p = start / 4u;
            if (start >= a.n) p = 0u;
            else if (a.sel) p = q8s::uniform(gp<const uint32_t>(a.sel)[p]);
            const uint64_t base = a.cache + uint64_t(p) * (kKvRow * kPool * 2u);
            UN for (uint32_t d = 0; d < 9u; ++d) four[wave * kKvRow + d * 64u + lane] = gp<const Four>(base)[d * 64u + lane];
        } else {
            uint64_t at[4];
            UN for (uint32_t r = 0; r < 4u; ++r) at[r] = a.cache + uint64_t((start + r < a.n ? a.first + start + r : a.first) % kWindowRing) * kCacheRowBytes;
            UN for (uint32_t d = 0; d < 9u; ++d) {
                const uint32_t i = d * 64u + lane;
                const uint32_t h0 = gp<const uint16_t>(at[0])[i], h1 = gp<const uint16_t>(at[1])[i], h2 = gp<const uint16_t>(at[2])[i], h3 = gp<const uint16_t>(at[3])[i];
                four[wave * kKvRow + i] = Four{h0 | h1 << 16, h2 | h3 << 16};
            }
        }
        __syncthreads();
        if (!mine) continue;
        float r[16];
        UN for (uint32_t i = 0; i < 16u; ++i) r[i] = 0.f;
        UN for (uint32_t d = 0; d < 9u; ++d) {
#ifdef VJ_HY_QUERY
            const float q = qv[d];
#elif defined(VJ_HY_LIN)                       // core/hy41_lin.hpp: the query is the sum of three partial products
            const float q = d < 8u ? qh[d * 64u] + qh[512u + d * 64u] + qh[1024u + d * 64u] : qh[1024u + d * 64u];
#else
            const float q = qh[d * 64u];
#endif
            UN for (uint32_t w = 0; w < 4u; ++w) {
                const Four f = four[w * kKvRow + d * 64u + lane];
                r[w * 4u] = fmaf(q, h2f(f.x), r[w * 4u]);
                r[w * 4u + 1u] = fmaf(q, h2f(f.x >> 16), r[w * 4u + 1u]);
                r[w * 4u + 2u] = fmaf(q, h2f(f.y), r[w * 4u + 2u]);
                r[w * 4u + 3u] = fmaf(q, h2f(f.y >> 16), r[w * 4u + 3u]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        const uint32_t i16 = lane & 15u;
        float x = gather16(r, lane) * 0.0625f;
        x = k * kBesideBlock + i16 < a.n ? x : -__builtin_inff();
        const float top = wmax(x), mn = fmaxf(m, top);
        float e = simd::expf1(x - mn);
        float zn = e + flip<8>(e); zn += flip<4>(zn); zn += flip<2>(zn); zn += flip<1>(zn);
        const float keep = simd::expf1(m - mn);
        z = z * keep + zn;
        m = mn;
        float w16[16];
        UN for (uint32_t i = 0; i < 16u; ++i) w16[i] = lane_of(e, i);
        UN for (uint32_t d = 0; d < 8u; ++d) {
            float v = s[d] * keep;
            UN for (uint32_t w = 0; w < 4u; ++w) {
                const Four f = four[w * kKvRow + d * 64u + lane];
                v = fmaf(w16[w * 4u], h2f(f.x), v);
                v = fmaf(w16[w * 4u + 1u], h2f(f.x >> 16), v);
                v = fmaf(w16[w * 4u + 2u], h2f(f.y), v);
                v = fmaf(w16[w * 4u + 3u], h2f(f.y >> 16), v);
            }
            s[d] = v;
            __builtin_amdgcn_sched_barrier(0);
        }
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
    const float sink = q8s::cp(a.sinks)[h];
    float mt = -__builtin_inff(), zt = 0.f;
    if (lane < a.rows) { mt = part[lane * kBesideStride + 512u]; zt = part[lane * kBesideStride + 513u]; }
    const float t = fmaxf(sink, wmax(mt)), e = simd::expf1(mt - t);
    float f = e * (1.f / (wsum(zt * e) + simd::expf1(sink - t)));
    UN for (uint32_t d = 0; d < 8u; ++d) s[d] = 0.f;
#ifdef VJ_HY_QUERY
    // The launch ends with this sum: kBesideAhead rows are on their way at a time, added in the order of the rows.
    const uint64_t from_va = a.tmp + uint64_t(h * a.rows) * (kBesideStride * 4u);
    uint32_t r = 0;
#pragma nounroll
    for (; r + kBesideAhead <= a.rows; r += kBesideAhead) {
        float v[kBesideAhead][8];
        UN for (uint32_t i = 0; i < kBesideAhead; ++i) UN for (uint32_t d = 0; d < 8u; ++d) v[i][d] = beside_at(from_va + uint64_t(r + (i & ~1u)) * (kBesideStride * 4u), lane, (i & 1u) * kBesideStride + d * 64u);
        __builtin_amdgcn_sched_barrier(0);
        UN for (uint32_t i = 0; i < kBesideAhead; ++i) {
            const float w = lane_of(f, r + i);
            UN for (uint32_t d = 0; d < 8u; ++d) s[d] = fmaf(w, v[i][d], s[d]);
        }
    }
#pragma nounroll
    for (; r < a.rows; ++r) {
        const float w = lane_of(f, r);
        UN for (uint32_t d = 0; d < 8u; ++d) s[d] = fmaf(w, beside_at(from_va + uint64_t(r) * (kBesideStride * 4u), lane, d * 64u), s[d]);
    }
#else
#pragma nounroll
    for (uint32_t r = 0; r < a.rows; ++r) {
        const float w = lane_of(f, r);
        const auto p = part + r * kBesideStride + lane;
        UN for (uint32_t d = 0; d < 8u; ++d) s[d] = fmaf(w, p[d * 64u], s[d]);
    }
#endif
    UN for (uint32_t d = 0; d < 8u; ++d) lat[d * 64u] = s[d];
}

// expf here, not simd::expf1: on the card that is the native exponential, and the CPU emulator cannot show the difference.
// vj_hy41_index_store with value|gate transposed: a lane walks down whole lines, the order of the operations is the same.
// Several rows in one launch (core/hy41_rm.hpp): every row leaves its member in the raw ring; if one of them ends a pool, the group that comes last
// closes it, whatever its own row is. Nobody waits. close(pos) returns false for all lanes of the groups that are done, or moves pos and pool_rope.
struct StoreAlone { static constexpr bool own = true; __device__ __forceinline__ bool operator()(uint32_t& pos, uint64_t&, uint32_t*) const { return pos % kPool == kPool - 1u; } };
template <class Close = StoreAlone> __device__ __forceinline__ void store_role(const BesideKA& a, float* lds, const Close& close = {}) {
    float* const ik = lds; float* const pk = lds + 128; float* const part = lds + 256;
    const uint32_t t = threadIdx.x, wave = t >> 6, lane = t & 63u;
    uint32_t pos = a.pos;
    uint64_t pool_rope = a.pool_rope;
    const float x = t < kIdxDim ? gp<const float>(a.ik)[t] : 0.0f;
    float ss = wsum(x * x);
    if (lane == 0u) part[wave] = ss;
    __syncthreads();
    if (t < kIdxDim) ik[t] = x * rsqrt1((part[0] + part[1]) / float(kIdxDim) + kRmsEps) * gp<const float>(a.k_norm)[t];
    __syncthreads();
    const uint32_t c = t % kIdxDim;
    const auto w = gp<const float>(a.tr) + (t < kIdxDim ? 0u : kIdxDim * kIdxDim) + c;
    float s = 0.0f;
    UN for (uint32_t half = 0; half < 2u; ++half) {
        const float own = ik[half * 64u + lane];
#pragma nounroll
        for (uint32_t i = 0; i < 64u; i += 16u) {
            float v[16];
            UN for (uint32_t j = 0; j < 16u; ++j) v[j] = w[(half * 64u + i + j) * kIdxDim];
            __builtin_amdgcn_sched_barrier(0);
            UN for (uint32_t j = 0; j < 16u; ++j) s += v[j] * lane_of(own, i + j);
        }
    }
    gp<uint16_t>(a.raw)[uint64_t(pos % kRawRing) * 256u + t] = f2h(s);
    if (!a.keys || !close(pos, pool_rope, reinterpret_cast<uint32_t*>(part))) return;
    if (Close::own) lds[264 + t] = h2f(f2h(s));                                  // this member, as the ring will give it back
    __syncthreads();
    float v = 0.0f;
    if (t < kIdxDim) {
        float gx[4], iv[4], top = -__builtin_inff(), zz = 0.0f;
        UN for (uint32_t k = 0; k < 4u; ++k) {
            const auto r = gp<const uint16_t>(a.raw) + uint64_t((pos - 3u + k) % kRawRing) * 256u;
            iv[k] = k < 3u || !Close::own ? h2f(r[t]) : lds[264 + t];
            gx[k] = (k < 3u || !Close::own ? h2f(r[t + kIdxDim]) : lds[264 + t + kIdxDim]) + gp<const float>(a.ape)[k * kIdxDim + t];
            top = fmaxf(top, gx[k]);
        }
        UN for (uint32_t k = 0; k < 4u; ++k) { const float e = expf(gx[k] - top); zz += e; v += e * iv[k]; }
        v /= zz;
    }
    ss = wsum(v * v);
    __syncthreads();
    if (lane == 0u) part[wave] = ss;
    __syncthreads();
    if (t < kIdxDim) pk[t] = v * rsqrt1((part[0] + part[1]) / float(kIdxDim) + kRmsEps) * gp<const float>(a.c_norm)[t];
    __syncthreads();
    float out = t < kIdxDim ? pk[t] : 0.f;
    if (t < kIdxDim && t >= kIdxDim - kRot) {
        const uint32_t i = (t - (kIdxDim - kRot)) / 2u, b = kIdxDim - kRot + 2u * i;
        const auto cs = gp<const float>(pool_rope) + 2u * i;
        out = t & 1u ? pk[b + 1u] * cs[0] + pk[b] * cs[1] : pk[b] * cs[0] - pk[b + 1u] * cs[1];
    }
    const uint64_t tile = key_row(pos / kPool);
    if (t < kIdxDim) gp<float>(a.keys)[tile * kIdxDim + t] = out;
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
    if (t < kIdxDim) gp<int8_t>(base)[t] = int8_t(q);
    __syncthreads();
    if (!t) {
        gp<float>(base)[32] = scale;
        gp<float>(base)[33] = sqrtf(part[0] + part[1]) * 1.00001f + 1e-6f * peak;
        gp<float>(base)[34] = sqrtf(part[2] + part[3]) * scale * 1.00001f;
        gp<float>(base)[35] = 0;
    }
}

__device__ __forceinline__ void gate_role(const BesideKA& a, uint32_t t, float* part) {      // q8s_in_impl<4> for one matrix
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), first = wave * 12u;
    const float v = q8s::rows64(a.gate_w + (uint64_t(t) * 48u + first) * kQ8sRec, a.x + uint64_t(first * 64u) * 4u, 12u);
    part[wave * 64u + lane] = v;
    __syncthreads();
    if (wave != 0u) return;
    gp<float>(a.gate_y)[t * 64u + lane] = part[lane] + part[64u + lane] + part[128u + lane] + part[192u + lane];
}
}  // namespace

#ifndef VJ_HY_NO_ENTRY
#ifdef VJ_HY_QUERY
#define VJ_HY_CORE vj_hy41_lin_query
#elif defined(VJ_HY_LIN)
#define VJ_HY_CORE vj_hy41_lin_beside
#else
#define VJ_HY_CORE vj_hy41_beside
#endif
#ifdef VJ_HY_QUERY                             // 18 KiB of local memory: three groups a unit, three waves a SIMD, so 84 registers a wave cost no place
#define VJ_HY_CORE_VGPR 84
#else
#define VJ_HY_CORE_VGPR 64
#endif
extern "C" __global__ __launch_bounds__(256, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_CORE_VGPR))) void VJ_HY_CORE(BesideKA a) {
    __shared__ Four lds[4u * kKvRow];
    const uint32_t g = q8s::uniform(blockIdx.x);
    if (g < a.core) core_role(a, g, lds);
    else if (g < a.core + a.store) store_role(a, reinterpret_cast<float*>(lds));
    else if (g - a.core - a.store < a.gate_tiles) gate_role(a, g - a.core - a.store, reinterpret_cast<float*>(lds));
}
#ifndef VJ_HY_LIN
extern "C" __global__ __launch_bounds__(256, 1) void vj_hy41_beside_transpose(TransposeKA a) {
#pragma nounroll
    for (uint32_t k = threadIdx.x; k < 2u * kIdxDim * kIdxDim; k += 256u) {
        const uint32_t m = k / (kIdxDim * kIdxDim), e = k % (kIdxDim * kIdxDim), i = e / kIdxDim, c = e % kIdxDim;
        gp<float>(a.dst)[k] = gp<const float>(m ? a.gate : a.value)[c * kIdxDim + i];
    }
}
#endif
#endif
