// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_WOA_CSA_V2=1: weight-once 2D-tiled W4 verify wo_a.
//
// One 256-thread work-group owns 8 output rows (4 waves x 2 rows). Each lane
// streams the same K-block index for both rows across every token, so each
// 16-byte W4 weight block and its FP16 scale is read from HBM2 once per output
// row for all M tokens. The pre-quantized Q8 activation blocks (packed once by
// the existing v3 prep packet) are staged into a conflict-free LDS layout and
// reused by all 4 waves / 8 rows (8x fewer activation reads than per-row
// staging). The two object instantiations are compiled independently:
//   * M<=4  (VJ_WOA_V2_MAXM=4): 1-token activation tile = 2,560 B + 8,192 B
//     per-wave weight-code tile = 10,752 B LDS (<= 12 KiB).
//   * M<=12 (VJ_WOA_V2_MAXM=12): 2-token activation tile = 5,120 B + 8,192 B
//     weight tile = 13,312 B LDS (strictly below 16.1 KiB).
// Both hold a 2 x M accumulator tile at <= 40 VGPR / 0 spills.
//
// CPU replay: compile with -DVJ_WOA_V2_CPU_EMU and include the emu shim before
// this file; calling the kernel entry executes the exact same LDS staging,
// dot/FMA order and 64-lane reduction tree as the gfx906 device body.
#define VJ_VERIFY_HELPERS_ONLY
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"

#ifndef VJ_WOA_V2_MAXM
#define VJ_WOA_V2_MAXM 12
#endif
#if VJ_WOA_V2_MAXM != 4 && VJ_WOA_V2_MAXM != 12
#error "VJ_WOA_V2_MAXM must be 4 or 12"
#endif
#ifndef VJ_WOA_V2_NS
#define VJ_WOA_V2_NS woav2
#endif

namespace vjverify::v3::VJ_WOA_V2_NS {
using namespace vjverify;

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kWaves = 4u;
constexpr uint32_t kRowsPerWave = 2u;
constexpr uint32_t kRowsPerWG = kWaves * kRowsPerWave;
constexpr uint32_t kChunkBlocks = 64u;
constexpr uint32_t kChunkCols = kChunkBlocks * 32u;  // 2048
constexpr uint32_t kMaxM = VJ_WOA_V2_MAXM;
constexpr uint32_t kMaxGroup = (kMaxM == 4u) ? 1u : 2u;
constexpr uint32_t kTokenGroups = (kMaxM + kMaxGroup - 1u) / kMaxGroup;
constexpr uint32_t kWRows = kWaves * kRowsPerWave;
constexpr uint32_t kLdsBytes = (3u * kMaxGroup * kChunkBlocks * 16u) +
                                (2u * kWRows * kChunkBlocks * 8u) + (kWRows * kChunkBlocks * 2u);
static_assert(kMaxM == 4u ? kLdsBytes == 12288u : kLdsBytes == 15360u, "wo_a v2 LDS accounting");
static_assert(kLdsBytes <= 12288u || (kMaxM == 12u && kLdsBytes < 16099u), "wo_a v2 LDS cliffs");

struct Stage {
    // Activation uint4 rows: qlo[g], qhi[g], meta[g] = {f32 scale bits, i32 sum, 0, 0}.
    alignas(16) uint4 act[3u * kMaxGroup * kChunkBlocks];
    // Weight nibble block split into conflict-free uint2 low/high lanes (2 x kWRows rows).
    alignas(16) uint2 wcode[2u * kWRows * kChunkBlocks];
    alignas(16) uint16_t wsc[kWRows * kChunkBlocks];  // raw FP16 weight scales
};
static_assert(sizeof(Stage) == kLdsBytes, "wo_a v2 stage layout");

#if defined(VJ_WOA_V2_CPU_EMU)
#define VJ_W2_DEV inline
#define VJ_W2_SCHED ((void)0)
using Srd = const uint8_t*;
inline Srd make_srd_v2(uint64_t va) { return reinterpret_cast<const uint8_t*>(uintptr_t(va)); }
inline uint4 ld128_cached(Srd r, uint32_t off) {
    uint4 v;
    __builtin_memcpy(&v, r + off, 16);
    return v;
}
inline uint4 ld128_stream(Srd r, uint32_t off) { return ld128_cached(r, off); }
inline uint32_t ld32_cached(Srd r, uint32_t off) {
    uint32_t v;
    __builtin_memcpy(&v, r + off, 4);
    return v;
}
inline uint32_t ld16_stream(Srd r, uint32_t off) {
    uint16_t v;
    __builtin_memcpy(&v, r + off, 2);
    return v;
}
inline float bits_f32(uint32_t u) { return __builtin_bit_cast(float, u); }
inline uint32_t f32_bits(float f) { return __builtin_bit_cast(uint32_t, f); }
inline int32_t sdot4_emu(uint32_t a, uint32_t b, int32_t c) {
    int32_t d = c;
    for (uint32_t i = 0u; i < 4u; ++i)
        d += int32_t(static_cast<int8_t>((a >> (8u * i)) & 0xffu)) *
             int32_t(static_cast<int8_t>((b >> (8u * i)) & 0xffu));
    return d;
}
inline int32_t dot_lo(uint2 w, uint4 x) {
    const uint32_t x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
    int32_t d = sdot4_emu(x0 & 0x0f0f0f0fu, x.x, 0);
    d = sdot4_emu((x0 >> 4) & 0x0f0f0f0fu, x.y, d);
    d = sdot4_emu(x1 & 0x0f0f0f0fu, x.z, d);
    d = sdot4_emu((x1 >> 4) & 0x0f0f0f0fu, x.w, d);
    return d;
}
inline int32_t dot_hi(uint2 w, uint4 x, int32_t d) {
    const uint32_t x2 = w.x ^ 0x88888888u, x3 = w.y ^ 0x88888888u;
    d = sdot4_emu(x2 & 0x0f0f0f0fu, x.x, d);
    d = sdot4_emu((x2 >> 4) & 0x0f0f0f0fu, x.y, d);
    d = sdot4_emu(x3 & 0x0f0f0f0fu, x.z, d);
    d = sdot4_emu((x3 >> 4) & 0x0f0f0f0fu, x.w, d);
    return d;
}
inline void store_f32(uint64_t va, uint64_t idx, float v) {
    reinterpret_cast<float*>(uintptr_t(va))[idx] = v;
}
inline void store_u16(uint64_t va, uint64_t idx, uint16_t v) {
    reinterpret_cast<uint16_t*>(uintptr_t(va))[idx] = v;
}
inline float wave_reduce(float z) {
    z += __shfl_xor(z, 32, 64);
    z += __shfl_xor(z, 16, 64);
    z += __shfl_xor(z, 8, 64);
    z += __shfl_xor(z, 4, 64);
    z += __shfl_xor(z, 2, 64);
    z += __shfl_xor(z, 1, 64);
    return z;
}
#else
#define VJ_W2_DEV __device__ __forceinline__
#define VJ_W2_SCHED do { __builtin_amdgcn_sched_barrier(0); asm volatile("" ::: "memory"); } while (0)
using namespace vjverify::dev;
using Srd = __amdgpu_buffer_rsrc_t;
VJ_W2_DEV Srd make_srd_v2(uint64_t va) { return make_srd(va); }
VJ_W2_DEV uint4 ld128_cached(Srd r, uint32_t off) { return ld_b128<0>(r, off); }
VJ_W2_DEV uint4 ld128_stream(Srd r, uint32_t off) { return ld_b128<3>(r, off); }
VJ_W2_DEV uint32_t ld32_cached(Srd r, uint32_t off) { return ld_b32<0>(r, off); }
VJ_W2_DEV uint32_t ld16_stream(Srd r, uint32_t off) { return ld_b16<3>(r, off); }
VJ_W2_DEV float bits_f32(uint32_t u) { return __builtin_bit_cast(float, u); }
VJ_W2_DEV uint32_t f32_bits(float f) { return __builtin_bit_cast(uint32_t, f); }
VJ_W2_DEV int32_t dot_lo(uint2 w, uint4 x) {
    const uint32_t x0 = w.x ^ 0x88888888u, x1 = w.y ^ 0x88888888u;
    int32_t d = sdot4(x0 & 0x0f0f0f0fu, x.x, 0);
    d = sdot4((x0 >> 4) & 0x0f0f0f0fu, x.y, d);
    d = sdot4(x1 & 0x0f0f0f0fu, x.z, d);
    d = sdot4((x1 >> 4) & 0x0f0f0f0fu, x.w, d);
    return d;
}
VJ_W2_DEV int32_t dot_hi(uint2 w, uint4 x, int32_t d) {
    const uint32_t x2 = w.x ^ 0x88888888u, x3 = w.y ^ 0x88888888u;
    d = sdot4(x2 & 0x0f0f0f0fu, x.x, d);
    d = sdot4((x2 >> 4) & 0x0f0f0f0fu, x.y, d);
    d = sdot4(x3 & 0x0f0f0f0fu, x.z, d);
    d = sdot4((x3 >> 4) & 0x0f0f0f0fu, x.w, d);
    return d;
}
VJ_W2_DEV void store_f32(uint64_t va, uint64_t idx, float v) { gptr<float>(va)[idx] = v; }
VJ_W2_DEV void store_u16(uint64_t va, uint64_t idx, uint16_t v) { gptr<uint16_t>(va)[idx] = v; }
VJ_W2_DEV float wave_reduce(float z) {
    z += __shfl_xor(z, 32, 64);
    return sum32(z);
}
#endif

VJ_W2_DEV bool valid(const WoAArgs& a) {
    const auto& g = a.base;
    return a.scratch && g.o && g.weights && g.out && g.m >= 2u && g.m <= kMaxM &&
           g.rows && g.dg && !(g.dg & 31u);
}

VJ_W2_DEV void compute(const WoAArgs& a) {
    const auto& g = a.base;
    if (!valid(a) || blockDim.x != kThreads) return;
    const uint32_t tid = threadIdx.x, lane = tid & 63u;
#if defined(VJ_WOA_V2_CPU_EMU)
    const uint32_t wave = tid >> 6u;
#else
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6u);
#endif
    const uint32_t group = blockIdx.y;
    const uint32_t wg_row0 = blockIdx.x * kRowsPerWG;
    if (wg_row0 >= g.rows) return;
    const uint32_t row0 = wg_row0 + wave * kRowsPerWave;
    const uint32_t M = g.m;
    const uint32_t nb = g.dg >> 5u;
    const Srd wsrc = make_srd_v2(g.weights);
    const Srd ssrc = make_srd_v2(g.weights + uint64_t(gridDim.y) * g.rows * (g.dg >> 1u));
    const Srd xsrc = make_srd_v2(a.scratch);

    __shared__ Stage stage;
    float acc[kRowsPerWave][kMaxM] = {};

#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < g.dg; k0 += kChunkCols) {
        const uint32_t kbase = k0 >> 5u;
        const uint32_t nchunk = (nb - kbase < kChunkBlocks) ? (nb - kbase) : kChunkBlocks;
        const bool bin = lane < nchunk;
        const uint32_t gb = bin ? kbase + lane : kbase;
#pragma unroll
        for (uint32_t r = 0u; r < kRowsPerWave; ++r) {
            const uint32_t row = row0 + r;
            const uint32_t wrow = wave * kRowsPerWave + r;
            if (row < g.rows && bin) {
                const uint32_t wb = (group * g.rows + row) * nb + gb;
                const uint4 wv = ld128_stream(wsrc, wb * 16u);
                uint2 lo, hi;
                lo.x = wv.x; lo.y = wv.y;
                hi.x = wv.z; hi.y = wv.w;
                stage.wcode[wrow * kChunkBlocks + lane] = lo;
                stage.wcode[(kWRows + wrow) * kChunkBlocks + lane] = hi;
                stage.wsc[wrow * kChunkBlocks + lane] =
                    static_cast<uint16_t>(ld16_stream(ssrc, wb * 2u) & 0xffffu);
            } else {
                uint2 z2;
                z2.x = 0u; z2.y = 0u;
                stage.wcode[wrow * kChunkBlocks + lane] = z2;
                stage.wcode[(kWRows + wrow) * kChunkBlocks + lane] = z2;
                stage.wsc[wrow * kChunkBlocks + lane] = 0u;
            }
            VJ_W2_SCHED;
        }

#pragma unroll
        for (uint32_t tg = 0u; tg < kTokenGroups; ++tg) {
            const uint32_t tbase = tg * kMaxGroup;
            if (tbase < M) {
                if (wave < kMaxGroup && tbase + wave < M && lane < nchunk) {
                    const uint32_t token = tbase + wave;
                    const uint32_t qb = (group * M + token) * nb + kbase + lane;
                    const uint32_t qoff = qb * static_cast<uint32_t>(sizeof(Q8Block));
                    uint4 v = ld128_cached(xsrc, qoff);
                    stage.act[wave * kChunkBlocks + lane] = v;
                    VJ_W2_SCHED;
                    v = ld128_cached(xsrc, qoff + 16u);
                    stage.act[(kMaxGroup + wave) * kChunkBlocks + lane] = v;
                    VJ_W2_SCHED;
                    const uint32_t xsb = ld32_cached(xsrc, qoff + 32u);
                    const uint32_t xsum = ld32_cached(xsrc, qoff + 36u);
                    stage.act[(2u * kMaxGroup + wave) * kChunkBlocks + lane] =
                        uint4{xsb, xsum, 0u, 0u};
                }
                __syncthreads();
#pragma unroll
                for (uint32_t tl = 0u; tl < kMaxGroup; ++tl) {
                    const uint32_t t = tbase + tl;
                    if (t < M && bin) {
#pragma unroll
                        for (uint32_t r = 0u; r < kRowsPerWave; ++r) {
                            const uint32_t wrow = wave * kRowsPerWave + r;
                            const uint2 wl = stage.wcode[wrow * kChunkBlocks + lane];
                            uint4 xh = stage.act[tl * kChunkBlocks + lane];
                            int32_t d = dot_lo(wl, xh);
                            VJ_W2_SCHED;
                            xh = stage.act[(kMaxGroup + tl) * kChunkBlocks + lane];
                            const uint2 wh = stage.wcode[(kWRows + wrow) * kChunkBlocks + lane];
                            d = dot_hi(wh, xh, d);
                            VJ_W2_SCHED;
                            const uint4 md = stage.act[(2u * kMaxGroup + tl) * kChunkBlocks + lane];
                            const float xs = bits_f32(md.x);
                            const int32_t sum = static_cast<int32_t>(md.y);
                            const float ws = f16_to_f32(stage.wsc[wrow * kChunkBlocks + lane]);
                            acc[r][t] = fmaf(float(d - sum), ws * xs, acc[r][t]);
                            VJ_W2_SCHED;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0u; r < kRowsPerWave; ++r) {
        const uint32_t row = row0 + r;
        if (row >= g.rows) continue;
#pragma unroll
        for (uint32_t t = 0u; t < kMaxM; ++t) {
            if (t >= M) continue;
            const float z = wave_reduce(acc[r][t]);
            if (lane == 0u) {
                const uint64_t i = uint64_t(t) * g.out_stride + group * g.rows + row;
                if (g.flags & 2u) {
                    store_f32(g.out, i, z);
                } else {
                    uint32_t u = f32_bits(z);
                    u = (u & 0x7fffffffu) > 0x7f800000u ? u | 0x00400000u : u + 0x7fffu + ((u >> 16u) & 1u);
                    store_u16(g.out, i, static_cast<uint16_t>(u >> 16u));
                }
            }
        }
    }
#ifndef VJ_WOA_V2_CPU_EMU
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
}
}  // namespace vjverify::v3::VJ_WOA_V2_NS

#if VJ_WOA_V2_MAXM == 4
#define VJ_WOA_V2_ENTRY vj_woa_w4_verify_v2_m4
#else
#define VJ_WOA_V2_ENTRY vj_woa_w4_verify_v2_m12
#endif
#define VJ_WOA_V2_VGPR 40

extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(VJ_WOA_V2_VGPR)))
void VJ_WOA_V2_ENTRY(const vjverify::v3::WoAArgs a) { vjverify::v3::VJ_WOA_V2_NS::compute(a); }
