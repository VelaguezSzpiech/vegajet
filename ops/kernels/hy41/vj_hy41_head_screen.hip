// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash: best token by an int8 screen and exact BF16 rows (gfx906). Bounds and layout: vj_hy41_head_abi.hpp.
//   vj_hy41_head_screen  one group per tile of 64 rows: A + E|x| of every row, and the threshold T
//   vj_hy41_head_pick    a.groups groups of one wave share the rows: those at or above T are computed exactly
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "ops/kernels/hy41/vj_hy41_head_abi.hpp"
#ifdef HY41_EMU
struct float4 { float x, y, z, w; };
#endif
#ifndef VJ_HEAD_WAVES
#define VJ_HEAD_WAVES 4
#endif
using namespace vegajet::hy41;
namespace {
constexpr uint32_t W = VJ_HEAD_WAVES, N = kHeadRecs / W;  // records per wave
static_assert(W * N == kHeadRecs && N >= 4u && N % 2u == 0u);
#ifdef HY41_EMU
inline uint64_t some(bool b) { uint64_t m = 0; const uint64_t* e = ::emu::wave_exchange(b); for (int i = 0; i < 64; ++i) m |= e[i] << i; return m; }
#else
__device__ __forceinline__ uint64_t some(bool b) { return __builtin_amdgcn_ballot_w64(b); }
#endif
struct Q { uint4 q[4]; };
__device__ __forceinline__ uint4 step_at(uint64_t w, uint32_t p) {
    uint4 v;
    __builtin_memcpy(&v, simd::gp<const uint8_t>(w) + ((threadIdx.x & 63u) << 4) + p * 1024u, 16);
    return v;
}
__device__ __forceinline__ Q rec_at(uint64_t w) {
    Q r;
#pragma unroll
    for (uint32_t p = 0u; p < 4u; ++p) r.q[p] = step_at(w, p);
    return r;
}
// 64 columns without a scale; next(p) refills step p as soon as it is used (see q8s::record)
template <class F>
__device__ __forceinline__ float rec64(const Q& r, q8s::X32& x, q8s::C<float> xp, bool more, float d, F next) {
    const uint4 q0 = r.q[0], q1 = r.q[1], q2 = r.q[2], q3 = r.q[3];
    d = q8s::dot16(q0, x.a, d);
    __builtin_amdgcn_sched_barrier(0);
    q8s::X32 y = q8s::load_x32(xp + 32);
    next(0u);
    __builtin_amdgcn_sched_barrier(0);
    d = q8s::dot16(q1, x.b, d);
    __builtin_amdgcn_sched_barrier(0);
    next(1u);
    __builtin_amdgcn_sched_barrier(0);
    d = q8s::dot16(q2, y.a, d);
    __builtin_amdgcn_sched_barrier(0);
    x = q8s::load_x32(more ? xp + 64 : xp);
    next(2u);
    __builtin_amdgcn_sched_barrier(0);
    d = q8s::dot16(q3, y.b, d);
    __builtin_amdgcn_sched_barrier(0);
    next(3u);
    __builtin_amdgcn_sched_barrier(0);
    return d;
}
__device__ __forceinline__ float sum64(float v) {  // the same value in every lane, order of head_logit
#pragma unroll
    for (int d = 1; d < 64; d *= 2) v += __shfl_xor(v, d, 64);
    return v;
}
}  // namespace

#if !defined(VJ_PICK_ONLY) && !defined(VJ_HY_NO_ENTRY)
extern "C" __global__ __launch_bounds__(W * 64, 1) __attribute__((amdgpu_num_vgpr(48))) void vj_hy41_head_screen(HeadArgs a) {
    if (a.abi != kHeadAbi) return;
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), t = blockIdx.x;
    const uint64_t tile = a.q + static_cast<uint64_t>(t) * kHeadTile;
    uint64_t w = tile + wave * (N * kHeadRec);
    q8s::C<float> xp = q8s::cp(a.x + wave * (N * 256u));
    q8s::X32 xs = q8s::load_x32(xp);
    __builtin_amdgcn_sched_barrier(0);
    Q p = rec_at(w), q = rec_at(w + kHeadRec);
    __builtin_amdgcn_sched_barrier(0);
    float v = 0.f;
#pragma nounroll
    for (uint32_t n = N; n > 2u; n -= 2u) {
        v = rec64(p, xs, xp, true, v, [&](uint32_t k) { p.q[k] = step_at(w + 2u * kHeadRec, k); });
        v = rec64(q, xs, xp + 64, true, v, [&](uint32_t k) { q.q[k] = step_at(w + 3u * kHeadRec, k); });
        w += 2u * kHeadRec;
        xp += 128;
    }
    v = rec64(p, xs, xp, true, v, [](uint32_t) {});
    v = rec64(q, xs, xp + 64, false, v, [](uint32_t) {});
    __shared__ float part[W * 64];
    part[wave * 64u + lane] = v;
    __syncthreads();
    if (wave != 0u) return;
    const auto se = simd::gp<const float>(tile + kHeadRecs * kHeadRec);
    const float s = se[lane], e = se[64u + lane];
    v = part[lane];
#pragma unroll
    for (uint32_t j = 1u; j < W; ++j) v += part[j * 64u + lane];
    float n = 0.f;  // |x|: every group for itself, 12 KiB from the cache
#pragma unroll 4
    for (uint32_t j = 0u; j < kHeadCols; j += 256u) {
        float4 c;
        __builtin_memcpy(&c, simd::gp<const float>(a.x) + j + lane * 4u, 16);
        n = fmaf(c.x, c.x, n), n = fmaf(c.y, c.y, n), n = fmaf(c.z, c.z, n), n = fmaf(c.w, c.w, n);
    }
    n = sqrtf(sum64(n)) * kHeadNormUp;
    const bool real = e >= 0.f;  // padding rows have e = -inf
    const bool safe = n >= 1.e-10f && n <= 1.e10f;
    v = safe ? v*s : 0.f;
    n = safe ? n*e : INFINITY;
    simd::gp<float>(a.hi)[t * 64u + lane] = real ? v + n : -INFINITY;
    float lo = real ? v - n : -INFINITY;
#pragma unroll
    for (int d = 1; d < 64; d *= 2) lo = fmaxf(lo, __shfl_xor(lo, d, 64));
    if (lane == 0u) simd::gp<float>(a.thr)[t] = lo;
}
#endif

#ifndef VJ_SCREEN_ONLY
#ifdef VJ_HY_NO_ENTRY        // body for ops/kernels/vj_hy41_rk.hip
static __device__ __forceinline__ void vj_hy41_head_pick(HeadArgs a) {
#else
extern "C" __global__ __launch_bounds__(64, 1) void vj_hy41_head_pick(HeadArgs a) {
#endif
    if (a.abi != kHeadAbi) return;
    const uint32_t lane = threadIdx.x & 63u;
    float thr = -INFINITY;
    for (uint32_t t = lane; t < head_tiles(a.rows); t += 64)
        thr = fmaxf(thr, simd::gp<const float>(a.thr)[t]);
    // The kth bucket maximum certifies k distinct rows, even with repeated logits.
    if (a.k == 1) {
        for (int d = 1; d < 64; d *= 2) thr = fmaxf(thr, __shfl_xor(thr,d,64));
    } else {
        for (unsigned span = 2; span <= 64; span *= 2)
            for (unsigned d = span/2; d; d /= 2) {
                float y = __shfl_xor(thr,d,64);
                thr = bool(lane & span) == bool(lane & d) ? fmaxf(thr,y) : fminf(thr,y);
            }
        thr = __shfl_xor(thr, lane ^ (a.k-1),64);
    }
    const auto hi = simd::gp<float>(a.hi);
    const auto x = simd::gp<const float>(a.x);
    // Tiles g, g + groups, ...: neighbours in the vocabulary go to different groups. !(hi < thr) keeps a NaN.
    for (uint32_t t = blockIdx.x; t < head_tiles(a.rows); t += a.groups) {
        const uint32_t mine = t * 64u + lane;
        uint64_t m = some(mine < a.rows && !(hi[mine] < thr));
        if (!(m & (1ull << lane))) hi[mine] = -INFINITY;
        while (m) {
            const uint32_t r = t * 64u + static_cast<uint32_t>(__builtin_ctzll(m));
            m &= m - 1u;
            const auto w = simd::gp<const uint16_t>(a.w) + r*kHeadCols;
            float out = 0;
#pragma nounroll
            for (unsigned b = 0; b < kHeadCols; b += 1024) {
                float v = 0;
#pragma unroll
                for (unsigned p = 0; p < 256; p += 128) {
                    unsigned c = b + (lane>>4)*256 + (lane&15)*8 + p;
                    uint32_t d[4]; float f[8];
                    __builtin_memcpy(d, w+c, 16);
                    __builtin_memcpy(f, x+c, 32);
#pragma unroll
                    for (unsigned i = 0; i < 4; ++i) {
                        v = fmaf(simd::flt(d[i]<<16), f[2*i], v);
                        v = fmaf(simd::flt(d[i]&0xffff0000u), f[2*i+1], v);
                    }
                }
                v = simd::sum16(v);
                out += __shfl_xor(v,48,64);
                out += __shfl_xor(v,32,64);
                out += __shfl_xor(v,16,64);
                out += v;
            }
            if (lane == 63) hi[r] = out;
        }
    }
}
#endif
