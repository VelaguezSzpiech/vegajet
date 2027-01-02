// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash: 6-bit 128-col exact screened output matrix v2 (gfx906).
//   vj_hy41_head_screen6  8 waves (512 threads) per 64-row tile, 3 blocks of 128 cols per wave.
//                         Unpacks unsigned 6-bit pairs via v_bfi_b32 directly into IEEE FP16 (1.0 + u/64.0)
//                         and accumulates with v_dot2_f32_f16 against FP16 RTZ activations held in 3 VGPRs/lane
//                         (zero s_load in inner loop, 1.56 VALU/weight, exact |x - xh| * |w_hat| bound).
//   vj_hy41_head_pick6    60 WGs x 256 threads (4 waves/WG = 1 WG/CU): 3-wave collaborative exact h1-order seed
//                         once per WG, skips seed row during replay, coalesced hi scan over strided tiles,
//                         4-wave LDS survivor queue with overflow fallback.
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "ops/kernels/hy41/vj_hy41_head_abi6.hpp"
#ifdef HY41_EMU
struct float4 { float x, y, z, w; };
#endif
using namespace vegajet::hy41;

namespace {
constexpr uint32_t W6 = 8u, B6 = kHead6Blocks / W6;  // 8 waves, 3 blocks of 128 cols per wave
static_assert(W6 * B6 == kHead6Blocks && B6 == 3u);

#ifdef HY41_EMU
inline uint64_t some6(bool b) {
    uint64_t m = 0;
    const uint64_t* e = ::emu::wave_exchange(b);
    for (int i = 0; i < 64; ++i) m |= e[i] << i;
    return m;
}
inline uint32_t readlane6(uint32_t v, uint32_t k) {
    return static_cast<uint32_t>(::emu::wave_exchange(v)[k & 63u]);
}
inline uint32_t bfi6(uint32_t mask, uint32_t a, uint32_t b) {
    return (mask & a) | (~mask & b);
}
inline float dot2_s(uint32_t sx2, uint32_t vw2, float d) {
    return float(double(simd::half(vw2 & 0xffffu)) * double(simd::half(sx2 & 0xffffu)) +
                 double(simd::half(vw2 >> 16)) * double(simd::half(sx2 >> 16)) + double(d));
}
#else
__device__ __forceinline__ uint64_t some6(bool b) { return __builtin_amdgcn_ballot_w64(b); }
__device__ __forceinline__ uint32_t readlane6(uint32_t v, uint32_t k) { return __builtin_amdgcn_readlane(v, k); }
__device__ __forceinline__ uint32_t bfi6(uint32_t mask, uint32_t a, uint32_t b) {
    uint32_t out;
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(out) : "s"(mask), "v"(a), "v"(b));
    return out;
}
__device__ __forceinline__ float dot2_s(uint32_t sx2, uint32_t vw2, float d) {
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(d) : "s"(sx2), "v"(vw2));
    return d;
}
#endif

struct H6 { uint4 q[3]; };
__device__ __forceinline__ uint4 load6_step(uint64_t w, uint32_t s) {
    uint4 v;
    __builtin_memcpy(&v, simd::gp<const uint8_t>(w) + ((threadIdx.x & 63u) << 4) + s * 1024u, 16);
    return v;
}
__device__ __forceinline__ H6 load6_half(uint64_t w) {
    H6 r;
    r.q[0] = load6_step(w, 0u);
    r.q[1] = load6_step(w, 1u);
    r.q[2] = load6_step(w, 2u);
    return r;
}

#ifdef HY41_EMU
struct XhVec { uint32_t v[64]; };
inline XhVec xh_broadcast(uint32_t reg) {
    XhVec out;
    const uint64_t* e = ::emu::wave_exchange(reg);
    for (int i = 0; i < 64; ++i) out.v[i] = static_cast<uint32_t>(e[i]);
    return out;
}
inline uint32_t xh_at(const XhVec& xh, uint32_t k) { return xh.v[k & 63u]; }
#else
using XhVec = uint32_t;
__device__ __forceinline__ XhVec xh_broadcast(uint32_t reg) { return reg; }
__device__ __forceinline__ uint32_t xh_at(uint32_t reg, uint32_t k) { return __builtin_amdgcn_readlane(reg, k); }
#endif

template <uint32_t BaseLane>
__device__ __forceinline__ float dot16_fp16(uint32_t w0, uint32_t w1, uint32_t w2, const XhVec& xh_reg,
                                            uint32_t s_m6, uint32_t s_m4, uint32_t s_m2, uint32_t v_bias, float d) {
    // Pairs 0..5 (weights 0..11)
    d = dot2_s(xh_at(xh_reg, BaseLane + 0u), bfi6(s_m6, w0, v_bias), d);
    d = dot2_s(xh_at(xh_reg, BaseLane + 1u), bfi6(s_m6, w0 >> 6, v_bias), d);
    d = dot2_s(xh_at(xh_reg, BaseLane + 2u), bfi6(s_m6, w1, v_bias), d);
    d = dot2_s(xh_at(xh_reg, BaseLane + 3u), bfi6(s_m6, w1 >> 6, v_bias), d);
    d = dot2_s(xh_at(xh_reg, BaseLane + 4u), bfi6(s_m6, w2, v_bias), d);
    d = dot2_s(xh_at(xh_reg, BaseLane + 5u), bfi6(s_m6, w2 >> 6, v_bias), d);
    // Pair 6 (weights 12, 13): low 4 bits in w0[3:0]/[19:16], high 2 bits in w2[1:0]/[17:16]
    const uint32_t h6 = bfi6(s_m2, w2 << 8, bfi6(s_m4, w0 << 4, v_bias));
    d = dot2_s(xh_at(xh_reg, BaseLane + 6u), h6, d);
    // Pair 7 (weights 14, 15): low 4 bits in w1[3:0]/[19:16], high 2 bits in w2[3:2]/[19:18]
    const uint32_t h7 = bfi6(s_m2, w2 << 6, bfi6(s_m4, w1 << 4, v_bias));
    d = dot2_s(xh_at(xh_reg, BaseLane + 7u), h7, d);
    return d;
}

template <uint32_t HalfIdx, class F>
__device__ __forceinline__ float half64_fp16(const H6& r, const XhVec& xh_reg,
                                             uint32_t s_m6, uint32_t s_m4, uint32_t s_m2, uint32_t v_bias,
                                             float d, F next) {
    constexpr uint32_t L0 = HalfIdx * 32u;
    const uint4 q0 = r.q[0], q1 = r.q[1], q2 = r.q[2];
    d = dot16_fp16<L0 + 0u>(q0.x, q0.y, q0.z, xh_reg, s_m6, s_m4, s_m2, v_bias, d);
    d = dot16_fp16<L0 + 8u>(q0.w, q1.x, q1.y, xh_reg, s_m6, s_m4, s_m2, v_bias, d);
    next(0u);
    d = dot16_fp16<L0 + 16u>(q1.z, q1.w, q2.x, xh_reg, s_m6, s_m4, s_m2, v_bias, d);
    next(1u);
    d = dot16_fp16<L0 + 24u>(q2.y, q2.z, q2.w, xh_reg, s_m6, s_m4, s_m2, v_bias, d);
    next(2u);
    return d;
}

__device__ __forceinline__ float sum64_6(float v) {
#pragma unroll
    for (int d = 1; d < 64; d *= 2) v += __shfl_xor(v, d, 64);
    return v;
}
__device__ __forceinline__ float max64_6(float v) {
#pragma unroll
    for (int d = 1; d < 64; d *= 2) v = fmaxf(v, __shfl_xor(v, d, 64));
    return v;
}

// Compute one 1024-column chunk of exact BF16 row dot (bit-exact to h1 / q8_row1_nb12).
__device__ __forceinline__ float exact_bf16_chunk(uint64_t wbase, uint64_t xbase, uint32_t r, uint32_t b, uint32_t lane) {
    const auto w = simd::gp<const uint16_t>(wbase) + uint64_t(r) * kHeadCols;
    const auto x = simd::gp<const float>(xbase);
    float v = 0.f;
#pragma nounroll
    for (unsigned p = 0; p < 256u; p += 128u) {
        const unsigned c = b + (lane >> 4) * 256u + (lane & 15u) * 8u + p;
        uint32_t d[4];
        float f[8];
        __builtin_memcpy(d, w + c, 16);
        __builtin_memcpy(f, x + c, 32);
#pragma unroll
        for (unsigned i = 0; i < 4u; ++i) {
            v = fmaf(simd::flt(d[i] << 16), f[2u * i], v);
            v = fmaf(simd::flt(d[i] & 0xffff0000u), f[2u * i + 1u], v);
        }
    }
    return simd::sum16(v);
}

__device__ __forceinline__ float exact_bf16_row(uint64_t wbase, uint64_t xbase, uint32_t r, uint32_t lane) {
    float out = 0.f;
#pragma nounroll
    for (unsigned b = 0; b < kHeadCols; b += 1024u) {
        const float v = exact_bf16_chunk(wbase, xbase, r, b, lane);
        out += __shfl_xor(v, 48, 64);
        out += __shfl_xor(v, 32, 64);
        out += __shfl_xor(v, 16, 64);
        out += v;
    }
    return __shfl_xor(out, lane ^ 63u, 64);
}
}  // namespace

#ifndef VJ_PICK_ONLY
extern "C" __global__ __launch_bounds__(W6 * 64, 1) __attribute__((amdgpu_num_vgpr(40))) void vj_hy41_head_screen6(Head6Args a) {
    if (a.abi != kHead6Abi) return;
    const uint32_t lane = threadIdx.x & 63u, wave = q8s::uniform(threadIdx.x >> 6), t = blockIdx.x;
    const uint64_t tile = a.q + static_cast<uint64_t>(t) * kHead6Tile;
    const uint32_t blk0 = wave * B6;
    uint64_t w = tile + static_cast<uint64_t>(blk0) * kHead6BlkBytes;

    // Issue initial weight prefetches + 3 FP16 block scales before converting x so HBM2 loads overlap x setup.
    const auto sc_base = simd::gp<const uint16_t>(tile + kHead6ScalesOff);
    const uint16_t sc0 = sc_base[(blk0 + 0u) * 64u + lane];
    const uint16_t sc1 = sc_base[(blk0 + 1u) * 64u + lane];
    const uint16_t sc2 = sc_base[(blk0 + 2u) * 64u + lane];
    H6 p = load6_half(w);
    H6 q = load6_half(w + kHead6Half);

    // All 8 waves load their 384 activations (6 floats/lane) in parallel, convert to FP16 RTZ, and accumulate norms.
    const auto xptr = simd::gp<const float>(a.x) + blk0 * kHead6Block + lane * 2u;
    uint32_t xh[3];
    float sum_xh[3];
    float nx2 = 0.f, ex2 = 0.f, xmax = 0.f;
#pragma unroll
    for (uint32_t bi = 0u; bi < 3u; ++bi) {
        const float x0 = xptr[bi * kHead6Block + 0u];
        const float x1 = xptr[bi * kHead6Block + 1u];
        const uint32_t pk = simd::pkrtz(x0, x1);
        xh[bi] = pk;
        const float h0 = simd::half(pk & 0xffffu);
        const float h1 = simd::half(pk >> 16);
        sum_xh[bi] = sum64_6(h0 + h1) * 1.484375f;  // (1.0 + 31/64) * sum(xh)
        nx2 = fmaf(x0, x0, fmaf(x1, x1, nx2));
        const float d0 = x0 - h0, d1 = x1 - h1;
        ex2 = fmaf(d0, d0, fmaf(d1, d1, ex2));
        xmax = fmaxf(xmax, fmaxf(fabsf(x0), fabsf(x1)));
    }
    nx2 = sum64_6(nx2);
    ex2 = sum64_6(ex2);
    xmax = max64_6(xmax);

    const uint32_t s_m6 = q8s::uniform(0x03f003f0u);
    const uint32_t s_m4 = q8s::uniform(0x00f000f0u);
    const uint32_t s_m2 = q8s::uniform(0x03000300u);
    uint32_t v_bias = 0x3c003c00u;
#ifndef HY41_EMU
    asm("" : "+v"(v_bias));  // pin bias in a VGPR so v_bfi_b32 has only 1 SGPR operand
#endif

    float v = 0.f;
    // Block 0 -> prefetch block 1
    {
        const XhVec xb0 = xh_broadcast(xh[0]);
        float d = half64_fp16<0u>(p, xb0, s_m6, s_m4, s_m2, v_bias, 0.f,
                                  [&](uint32_t s) { p.q[s] = load6_step(w + 2u * kHead6Half, s); });
        d = half64_fp16<1u>(q, xb0, s_m6, s_m4, s_m2, v_bias, d,
                            [&](uint32_t s) { q.q[s] = load6_step(w + 3u * kHead6Half, s); });
        v = fmaf(d - sum_xh[0], simd::half(sc0), v);
        w += 2u * kHead6Half;
    }
    // Block 1 -> prefetch block 2
    {
        const XhVec xb1 = xh_broadcast(xh[1]);
        float d = half64_fp16<0u>(p, xb1, s_m6, s_m4, s_m2, v_bias, 0.f,
                                  [&](uint32_t s) { p.q[s] = load6_step(w + 2u * kHead6Half, s); });
        d = half64_fp16<1u>(q, xb1, s_m6, s_m4, s_m2, v_bias, d,
                            [&](uint32_t s) { q.q[s] = load6_step(w + 3u * kHead6Half, s); });
        v = fmaf(d - sum_xh[1], simd::half(sc1), v);
        w += 2u * kHead6Half;
    }
    // Block 2 -> final block
    {
        const XhVec xb2 = xh_broadcast(xh[2]);
        float d = half64_fp16<0u>(p, xb2, s_m6, s_m4, s_m2, v_bias, 0.f, [](uint32_t) {});
        d = half64_fp16<1u>(q, xb2, s_m6, s_m4, s_m2, v_bias, d, [](uint32_t) {});
        v = fmaf(d - sum_xh[2], simd::half(sc2), v);
    }

    __shared__ float part[W6 * 64];
    __shared__ float sh_nx2[W6], sh_ex2[W6], sh_xmax[W6];
    part[wave * 64u + lane] = v;
    if (lane == 0u) { sh_nx2[wave] = nx2; sh_ex2[wave] = ex2; sh_xmax[wave] = xmax; }
    __syncthreads();
    if (wave != 0u) return;

    const float ew = simd::gp<const float>(tile + kHead6ErrOff)[lane];
    const float nw = simd::gp<const float>(tile + kHead6NormOff)[lane];
    v = part[lane];
#pragma unroll
    for (uint32_t j = 1u; j < W6; ++j) v += part[j * 64u + lane];

    float tot_nx2 = 0.f, tot_ex2 = 0.f, tot_xmax = 0.f;
#pragma unroll
    for (uint32_t j = 0u; j < W6; ++j) {
        tot_nx2 += sh_nx2[j];
        tot_ex2 += sh_ex2[j];
        tot_xmax = fmaxf(tot_xmax, sh_xmax[j]);
    }
    const float n = sqrtf(tot_nx2) * kHeadNormUp;
    const float ex = sqrtf(tot_ex2) * kHeadNormUp;

    const bool real = ew >= 0.f;
    const bool safe = (tot_xmax <= 65000.f) && (n >= 1.e-10f && n <= 1.e10f) && isfinite(ex);
    const float approx = (real && safe) ? v : -INFINITY;
    const float rad = safe ? fmaf(ex, nw, n * ew) : INFINITY;
    const uint32_t row = t * 64u + lane;
    simd::gp<float>(a.hi)[row] = real ? (safe ? v + rad : INFINITY) : -INFINITY;

    float lo = real ? (safe ? v - rad : -INFINITY) : -INFINITY;
    float bv = approx;
    uint32_t br = real ? row : 0xffffffffu;
#pragma unroll
    for (int d = 1; d < 64; d *= 2) {
        lo = fmaxf(lo, __shfl_xor(lo, d, 64));
        const float ov = __shfl_xor(bv, d, 64);
        const uint32_t orow = __shfl_xor(br, d, 64);
        if (ov > bv || (ov == bv && orow < br)) { bv = ov; br = orow; }
    }
    if (lane == 0u) {
        const uint32_t tiles = head_tiles(a.rows);
        auto out_f = simd::gp<float>(a.thr);
        auto out_u = simd::gp<uint32_t>(a.thr);
        out_f[t] = lo;
        out_f[tiles + t] = bv;
        out_u[2u * tiles + t] = br;
    }
}
#endif

#ifndef VJ_SCREEN_ONLY
extern "C" __global__ __launch_bounds__(256, 1) __attribute__((amdgpu_num_vgpr(48))) void vj_hy41_head_pick6(Head6Args a) {
    if (a.abi != kHead6Abi) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t lane = tid & 63u;
    const uint32_t wave = tid >> 6;
    const uint32_t tiles = head_tiles(a.rows);
    const auto thr_f = simd::gp<const float>(a.thr);
    const auto thr_u = simd::gp<const uint32_t>(a.thr);

    __shared__ float sh_thr[4];
    __shared__ float sh_bv[4];
    __shared__ uint32_t sh_br[4];
    __shared__ float sh_cb[12];
    __shared__ uint32_t sh_srows[8];
    __shared__ float sh_svals[8];
    __shared__ uint32_t surv[256];
    __shared__ uint32_t sn;

    surv[tid] = 0xffffffffu;
    if (tid == 0u) sn = 0u;

    float thr = -INFINITY;
    uint32_t seed_row = 0xffffffffu;
    float seed_val = -INFINITY;

    if (a.k == 1u) {
        // All 256 threads scan thr[] in parallel (<=3 iterations/thread).
        float bv = -INFINITY;
        uint32_t br = 0xffffffffu;
        for (uint32_t t = tid; t < tiles; t += 256u) {
            thr = fmaxf(thr, thr_f[t]);
            const float sv = thr_f[tiles + t];
            const uint32_t sr = thr_u[2u * tiles + t];
            if (sv > bv || (sv == bv && sr < br)) { bv = sv; br = sr; }
        }
#pragma unroll
        for (int d = 1; d < 64; d *= 2) {
            thr = fmaxf(thr, __shfl_xor(thr, d, 64));
            const float ov = __shfl_xor(bv, d, 64);
            const uint32_t orow = __shfl_xor(br, d, 64);
            if (ov > bv || (ov == bv && orow < br)) { bv = ov; br = orow; }
        }
        if (lane == 0u) { sh_thr[wave] = thr; sh_bv[wave] = bv; sh_br[wave] = br; }
        __syncthreads();
        thr = sh_thr[0]; bv = sh_bv[0]; br = sh_br[0];
#pragma unroll
        for (uint32_t w = 1u; w < 4u; ++w) {
            thr = fmaxf(thr, sh_thr[w]);
            if (sh_bv[w] > bv || (sh_bv[w] == bv && sh_br[w] < br)) { bv = sh_bv[w]; br = sh_br[w]; }
        }
        // 3-wave collaborative exact BF16 seed evaluation in exact h1 12-block summation order.
        if (br < a.rows) {
            if (wave < 3u) {
                const float v = exact_bf16_chunk(a.w, a.x, br, wave * 1024u, lane);
                if ((lane & 15u) == 15u) sh_cb[wave * 4u + (lane >> 4)] = v;
            }
            __syncthreads();
            float exact = 0.f;
#pragma unroll
            for (uint32_t i = 0u; i < 12u; ++i) exact += sh_cb[i];
            if (isfinite(exact)) {
                thr = fmaxf(thr, exact);
                seed_row = br;
                seed_val = exact;
            }
        }
    } else {
        // k > 1: wave 0 computes kth bucket lower bound and (for k<=8) top k distinct tile winners.
        if (wave == 0u) {
            float bv = -INFINITY;
            uint32_t br = 0xffffffffu;
            for (uint32_t t = lane; t < tiles; t += 64u) {
                thr = fmaxf(thr, thr_f[t]);
                const float sv = thr_f[tiles + t];
                const uint32_t sr = thr_u[2u * tiles + t];
                if (sv > bv || (sv == bv && sr < br)) { bv = sv; br = sr; }
            }
            for (unsigned span = 2u; span <= 64u; span *= 2u) {
                for (unsigned d = span / 2u; d; d /= 2u) {
                    const float y = __shfl_xor(thr, d, 64);
                    thr = bool(lane & span) == bool(lane & d) ? fmaxf(thr, y) : fminf(thr, y);
                }
            }
            if (lane == a.k - 1u) sh_thr[0] = thr;
            if (a.k <= 8u) {
                for (unsigned span = 2u; span <= 64u; span *= 2u) {
                    for (unsigned d = span / 2u; d; d /= 2u) {
                        const float yv = __shfl_xor(bv, d, 64);
                        const uint32_t yr = __shfl_xor(br, d, 64);
                        const bool take_max = bool(lane & span) == bool(lane & d);
                        const bool better = (yv > bv) || (yv == bv && yr < br);
                        if (take_max ? better : !better) { bv = yv; br = yr; }
                    }
                }
                if (lane < a.k) sh_srows[lane] = br;
            }
        }
        __syncthreads();
        thr = sh_thr[0];
        if (a.k <= 8u) {
            for (uint32_t i = wave; i < a.k; i += 4u) {
                const uint32_t ri = sh_srows[i];
                const float ex = (ri < a.rows) ? exact_bf16_row(a.w, a.x, ri, lane) : NAN;
                if (lane == 0u) sh_svals[i] = ex;
            }
            __syncthreads();
            float seed_k = INFINITY;
            bool all_ok = true;
            for (uint32_t i = 0u; i < a.k; ++i) {
                if (!isfinite(sh_svals[i])) { all_ok = false; break; }
                seed_k = fminf(seed_k, sh_svals[i]);
            }
            if (all_ok && isfinite(seed_k)) thr = fmaxf(thr, seed_k);
        }
    }

    const auto hi = simd::gp<float>(a.hi);
    // Coalesced tile scan across strided tiles t = blockIdx.x + (wave + 4*j) * groups.
    for (uint32_t t = blockIdx.x + wave * a.groups; t < tiles; t += 4u * a.groups) {
        const uint32_t mine = t * 64u + lane;
        bool keep = false;
        if (mine < a.rows) {
            const float h = hi[mine];
            if (h < thr) {
                hi[mine] = -INFINITY;
            } else if (a.k == 1u && mine == seed_row) {
                hi[mine] = seed_val;
            } else {
                keep = true;
            }
        }
        uint64_t m = some6(keep);
        if (!m) continue;
        const uint32_t cnt = static_cast<uint32_t>(__builtin_popcountll(m));
        uint32_t base = 0u;
        if (lane == 0u) base = atomicAdd(&sn, cnt);
        base = static_cast<uint32_t>(readlane6(base, 0u));
        if (base + cnt <= 256u) {
            if (keep) {
                const uint64_t below = (lane == 0u) ? 0ull : (m & ((1ull << lane) - 1ull));
                surv[base + static_cast<uint32_t>(__builtin_popcountll(below))] = mine;
            }
        } else {
            // Queue overflow fallback (e.g., high-k thousands of survivors): replay directly in this wave.
            while (m) {
                const uint32_t sl = static_cast<uint32_t>(__builtin_ctzll(m));
                m &= m - 1u;
                const uint32_t r = t * 64u + sl;
                const float out = exact_bf16_row(a.w, a.x, r, lane);
                if (lane == 63u) hi[r] = out;
            }
        }
    }
    __syncthreads();
    const uint32_t total = (sn < 256u) ? sn : 256u;
    for (uint32_t i = wave; i < total; i += 4u) {
        const uint32_t r = surv[i];
        if (r < a.rows) {
            const float out = exact_bf16_row(a.w, a.x, r, lane);
            if (lane == 63u) hi[r] = out;
        }
    }
}
#endif
