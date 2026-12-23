// SPDX-License-Identifier: AGPL-3.0-only
// DSpark narrow-row arithmetic follows the corresponding vj_universal_vm operations.
// AQL dispatch boundaries replace inter-WG VM barriers; only the batched HC post owns BAR0 state.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "vj_dspark_straight_abi.hpp"
#include "vj_dspark_straight_math.hpp"

namespace {
using namespace vjdsparkstraight;
#define DEV __device__ __forceinline__
template<class T> using GP = T __attribute__((address_space(1)))*;
template<class T> DEV GP<T> ptr(uint64_t a) { return reinterpret_cast<GP<T>>(a); }
using U3 = uint32_t __attribute__((ext_vector_type(3)));
using U4 = uint32_t __attribute__((ext_vector_type(4)));
using F4 = float __attribute__((ext_vector_type(4)));
using F2 = float __attribute__((ext_vector_type(2)));

DEV float half(uint16_t h) { return __half2float(__ushort_as_half(h)); }
DEV int dot4(uint32_t w, uint32_t x, int s = 0) { return __builtin_amdgcn_sdot4(w, x, s, false); }
DEV int dot8(uint32_t w, uint32_t x, int s = 0) { return __builtin_amdgcn_sdot8(w, x, s, false); }
DEV int dot8x4(U4 w, U4 x) { return dot8(w[3], x[3], dot8(w[2], x[2], dot8(w[1], x[1], dot8(w[0], x[0])))); }
DEV int dot4x4(U4 w, U4 x, int s = 0) { return dot4(w[3], x[3], dot4(w[2], x[2], dot4(w[1], x[1], dot4(w[0], x[0], s)))); }
DEV int w4a8_word(uint32_t w, uint32_t lo, uint32_t hi, int acc) {
    const uint32_t u = w ^ 0x88888888u;
    acc = dot4(u & 0x0f0f0f0fu, __builtin_amdgcn_perm(hi, lo, 0x06040200), acc);
    acc = dot4((u >> 4) & 0x0f0f0f0fu, __builtin_amdgcn_perm(hi, lo, 0x07050301), acc);
    return dot4(0xf8f8f8f8u, hi, dot4(0xf8f8f8f8u, lo, acc));
}
DEV float madd(F4 w, F4 x, float a) {
    return fmaf(w[3], x[3], fmaf(w[2], x[2], fmaf(w[1], x[1], fmaf(w[0], x[0], a))));
}
template<unsigned Width> DEV float sum(float v) {
    #pragma unroll
    for (unsigned s = Width / 2; s; s >>= 1) v += __shfl_xor(v, s, Width);
    return v;
}
DEV float maxabs32(float v) {
    v = fabsf(v);
    #pragma unroll
    for (unsigned s = 16; s; s >>= 1) v = fmaxf(v, __shfl_xor(v, s, 32));
    return v;
}

template<bool Sub4, bool RmsQ8 = false>
DEV void quant(float v, uint32_t b, uint32_t lane, uint64_t q, uint64_t scales) {
    const float mx = maxabs32(v);
    constexpr float R = Sub4 ? 7.f : 127.f;
    const float inv = mx > 0.f ? R / mx : 0.f;
    const float sc = Sub4 || RmsQ8 ? mx * (1.f / R) : mx / R;
    const float a = Sub4 || RmsQ8 || isfinite(inv) ? v * inv : (v / mx) * R;
    const int c = max(Sub4 ? -8 : -127, min(int(R), __float2int_rn(a)));
    if constexpr (Sub4) {
        const uint32_t odd = __shfl_down(uint32_t(c) & 15u, 1, 32);
        const float total = sum<32>(float(c));
        if (!(lane & 1u)) ptr<uint8_t>(q)[16u * b + lane / 2] = (uint32_t(c) & 15u) | (odd << 4);
        if (!lane) { ptr<float>(scales)[2u*b] = sc; ptr<float>(scales)[2u*b+1] = sc * total; }
    } else {
        ptr<int8_t>(q)[32u*b + lane] = static_cast<int8_t>(c);
        if (!lane) ptr<float>(scales)[b] = sc;
    }
}

// Activation-staged dense W4A8 / Q8-halfwave (Width 32, Chunk 32, Span 1024).
// One shared helper serves both formats so the fused qkv kernel has one LDS
// image instead of a separate allocation per inlined format branch.
template<unsigned Max = kMaxRows>
DEV void dense_staged_w32(const DenseArgs& a, unsigned block, DenseFormat Format) {
    const bool w4a8 = Format == W4A8;
    const bool q8h = Format == Q8Halfwave;
    constexpr unsigned Span = 1024;
    const unsigned tid = threadIdx.x, lane = tid & 31u, group = tid >> 5;
    const unsigned r = block * 8 + group;
    const bool active = r < a.rows;
    const unsigned rr = active ? r : 0u;
    const unsigned nb = a.cols / 32;
    const auto weights = ptr<const uint8_t>(a.w) + uint64_t(rr) * (w4a8 ? a.cols / 2 : a.cols);
    const auto scales = ptr<const uint16_t>(a.ws) + uint64_t(rr) * nb;
    __shared__ U4 sx[Max][64];
    __shared__ float sxs[Max][32];
    float acc[Max] = {};
#pragma unroll 1
    for (unsigned base = 0; base < a.cols; base += Span) {
        const unsigned chunk_cols = (a.cols - base < Span) ? (a.cols - base) : Span;
        const unsigned code_u4 = chunk_cols / 16u;
        const unsigned sc_n = chunk_cols / 32u;
        const unsigned mlim = a.m < Max ? a.m : Max;
        for (unsigned m = 0; m < mlim; ++m) {
            const auto& rw = a.row[m].x ? a.row[m] : a.row[0];
            const uint64_t code_base = rw.x + base;
            for (unsigned i = tid; i < code_u4; i += 256u)
                sx[m][i] = ptr<const U4>(code_base)[i];
            const unsigned sc_off = base / 32u;
            for (unsigned i = tid; i < sc_n; i += 256u)
                sxs[m][i] = ptr<const float>(rw.xs)[sc_off + i];
        }
        __syncthreads();
        const unsigned c = base + lane * 32u;
        if (c < a.cols) {
            const float d = half(scales[c / 32u]);
            const auto wp = reinterpret_cast<GP<const U4>>(weights + (w4a8 ? c / 2u : c));
            const U4 w = __builtin_nontemporal_load(wp);
            U4 wh{};
            if (q8h) wh = __builtin_nontemporal_load(wp + 1);
#pragma unroll
            for (unsigned m = 0; m < Max; ++m) if (m < a.m) {
                const U4 x = sx[m][2u * lane];
                const U4 xh = sx[m][2u * lane + 1u];
                const float s = sxs[m][lane];
                int p = 0;
                if (w4a8) {
                    p = w4a8_word(w[0], x[0], x[1], 0);
                    p = w4a8_word(w[1], x[2], x[3], p);
                    p = w4a8_word(w[2], xh[0], xh[1], p);
                    p = w4a8_word(w[3], xh[2], xh[3], p);
                } else {
                    p = dot4x4(w, x);
                    if (q8h) p = dot4x4(wh, xh, p);
                }
                acc[m] = fmaf(float(p), d * s, acc[m]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned m = 0; m < Max; ++m) if (m < a.m) {
        const float v = sum<32>(acc[m]);
        if (active && !lane) ptr<float>(a.row[m].y)[rr] = v;
    }
}

// Activation-staged dense Q8/W4A8 family (Width 32, M<=6). The output rows
// owned by the 8 warps of one WG all consume the SAME activation rows; staging
// one K chunk (<= 1 KiB per input row) cooperatively in LDS turns the 8x
// per-warp global re-reads into one coalesced copy per chunk. Arithmetic order,
// weight loads and the 32-lane reduction tree are identical to dense().
template<DenseFormat Format, unsigned Max = kMaxRows>
DEV void dense_staged(const DenseArgs& a, unsigned block) {
    constexpr unsigned Width = 32;
    constexpr unsigned Chunk = Format == Q8Ffn ? 16 : 32;
    constexpr unsigned Span = Width * Chunk;
    constexpr bool W4A4F = Format == W4A4;
    constexpr unsigned Mult = W4A4F ? 2u : 1u;
    const unsigned tid = threadIdx.x, lane = tid & 31u, group = tid >> 5;
    const unsigned r = block * 8 + group;
    const bool active = r < a.rows;
    const unsigned rr = active ? r : 0u;
    const unsigned nb = a.cols / 32;
    const auto weights = ptr<const uint8_t>(a.w) + uint64_t(rr) * (Format == W4A4 || Format == W4A8 ? a.cols / 2 : a.cols);
    const auto scales = ptr<const uint16_t>(a.ws) + uint64_t(rr) * nb;
    __shared__ U4 sx[Max][64];
    __shared__ float sxs[Max][64];
    float acc[Max] = {};
#pragma unroll 1
    for (unsigned base = 0; base < a.cols; base += Span) {
        const unsigned chunk_cols = (a.cols - base < Span) ? (a.cols - base) : Span;
        const unsigned nblk = chunk_cols / 32u;
        const unsigned code_u4 = W4A4F ? (chunk_cols / 32u) : (chunk_cols / 16u);
        const unsigned sc_n = nblk * Mult;
        const unsigned mlim = a.m < Max ? a.m : Max;
        for (unsigned m = 0; m < mlim; ++m) {
            const auto& rw = a.row[m].x ? a.row[m] : a.row[0];
            const uint64_t code_base = rw.x + (W4A4F ? base / 2u : base);
            for (unsigned i = tid; i < code_u4; i += 256u)
                sx[m][i] = ptr<const U4>(code_base)[i];
            const uint64_t xs_base = rw.xs;
            const unsigned sc_off = (base / 32u) * Mult;
            for (unsigned i = tid; i < sc_n; i += 256u)
                sxs[m][i] = ptr<const float>(xs_base)[sc_off + i];
        }
        __syncthreads();
        const unsigned c = base + lane * Chunk;
        if (c < a.cols) {
            const float d = half(scales[c / 32u]);
            const auto wp = reinterpret_cast<GP<const U4>>(weights + ((Format == W4A4 || Format == W4A8) ? c / 2u : c));
            const U4 w = __builtin_nontemporal_load(wp);
            U4 wh{};
            if constexpr (Format == Q8Halfwave) wh = __builtin_nontemporal_load(wp + 1);
#pragma unroll
            for (unsigned m = 0; m < Max; ++m) if (m < a.m) {
                U4 x; U4 xh{};
                if constexpr (W4A4F) x = sx[m][lane];
                else if constexpr (Format == W4A8 || Format == Q8Halfwave) { x = sx[m][2u * lane]; xh = sx[m][2u * lane + 1u]; }
                else x = sx[m][lane];
                const float s = sxs[m][(lane * Chunk / 32u) * Mult];
                int p = 0;
                if constexpr (Format == W4A4) p = dot8x4(w, x);
                else if constexpr (Format == W4A8) {
                    p = w4a8_word(w[0], x[0], x[1], 0);
                    p = w4a8_word(w[1], x[2], x[3], p);
                    p = w4a8_word(w[2], xh[0], xh[1], p);
                    p = w4a8_word(w[3], xh[2], xh[3], p);
                } else {
                    p = dot4x4(w, x);
                    if constexpr (Format == Q8Halfwave) p = dot4x4(wh, xh, p);
                }
                acc[m] = fmaf(float(p), d * s, acc[m]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned m = 0; m < Max; ++m) if (m < a.m) {
        const float v = sum<32>(acc[m]);
        if (active && !lane) ptr<float>(a.row[m].y)[rr] = v;
    }
}

// Weight load is outside the unrolled draft-row loop. The tile changes only M,
// never the reference K lanes, block order, fma grouping or reduction tree.
template<DenseFormat Format, unsigned Max = kMaxRows>
DEV void dense(DenseArgs a, unsigned block = blockIdx.x) {
    if constexpr (Format == W4A8 || Format == Q8Halfwave) {
        dense_staged_w32<Max>(a, block, Format);
        return;
    }
    if constexpr (Format == W4A4 || Format == Q8Ffn) {
        dense_staged<Format, Max>(a, block);
        return;
    }
    constexpr unsigned Width = Format == Q8Workgroup ? 256 : Format == Q8Wave64 ? 64 : 32;
    constexpr unsigned Chunk = Format == Q8Workgroup || Format == Q8Ffn ? 16 : Format == Q8Wave64 ? 4 : 32;
    constexpr bool W4 = Format == W4A4 || Format == W4A8;
    const unsigned tid = threadIdx.x, lane = tid % Width, group = tid / Width;
    const unsigned r = block * (256 / Width) + group;
    if (r >= a.rows) return;
    const unsigned nb = a.cols / 32;
    const auto weights = ptr<const uint8_t>(a.w) + uint64_t(r) * (W4 ? a.cols / 2 : a.cols);
    const auto scales = ptr<const uint16_t>(a.ws) + uint64_t(r) * nb;
    float acc[Max] = {};
    #pragma unroll 1
    for (unsigned c = lane * Chunk; c < a.cols; c += Width * Chunk) {
        const float d = half(scales[c / 32]);
        if constexpr (Format == Q8Wave64) {
            // One coalesced dword per lane. No overlapping uint4 requests or
            // dynamic component selection. Preserve the four-column dot ABI.
            const uint32_t w = __builtin_nontemporal_load(reinterpret_cast<GP<const uint32_t>>(weights + c));
            #pragma unroll
            for (unsigned m = 0; m < Max; ++m) if (m < a.m) {
                const auto x = ptr<const uint32_t>(a.row[m].x)[c / 4];
                const auto s = ptr<const float>(a.row[m].xs)[c / 32];
                acc[m] = fmaf(float(dot4(w, x)), d * s, acc[m]);
            }
        } else {
            const auto wp = reinterpret_cast<GP<const U4>>(weights + (W4 ? c / 2 : c));
            const U4 w = __builtin_nontemporal_load(wp);
            U4 wh{};
            if constexpr (Format == Q8Halfwave) wh = __builtin_nontemporal_load(wp + 1);
            #pragma unroll
            for (unsigned m = 0; m < Max; ++m) if (m < a.m) {
                const U4 x = ptr<const U4>(a.row[m].x)[W4 && Format == W4A4 ? c / 32 : c / 16];
                const float s = ptr<const float>(a.row[m].xs)[(c / 32) * (Format == W4A4 ? 2 : 1)];
                int p = 0;
                if constexpr (Format == W4A4) p = dot8x4(w, x);
                else if constexpr (Format == W4A8) {
                    const U4 xh = ptr<const U4>(a.row[m].x)[c / 16 + 1];
                    p = w4a8_word(w[0], x[0], x[1], 0);
                    p = w4a8_word(w[1], x[2], x[3], p);
                    p = w4a8_word(w[2], xh[0], xh[1], p);
                    p = w4a8_word(w[3], xh[2], xh[3], p);
                } else {
                    p = dot4x4(w, x);
                    if constexpr (Format == Q8Halfwave) p = dot4x4(wh, ptr<const U4>(a.row[m].x)[c / 16 + 1], p);
                }
                acc[m] = fmaf(float(p), d * s, acc[m]);
            }
        }
    }
    __shared__ float part[Max][4];
    #pragma unroll
    for (unsigned m = 0; m < Max; ++m) if (m < a.m) {
        const float v = sum<Width >= 64 ? 64 : 32>(acc[m]);
        if constexpr (Width == 256) {
            if (!(tid & 63u)) part[m][tid >> 6] = v;
        } else if (!lane) ptr<float>(a.row[m].y)[r] = v;
    }
    if constexpr (Width == 256) {
        __syncthreads();
        if (!tid) {
            #pragma unroll
            for (unsigned m = 0; m < Max; ++m) if (m < a.m)
                ptr<float>(a.row[m].y)[r] = part[m][0] + part[m][1] + part[m][2] + part[m][3];
        }
    }
}

// One half-wave per output row. Q3's stagger is part of the numeric ABI:
// the VM walks K chunks starting at (r & 15) % steps, not always zero.
template<bool Q3>
DEV float expert_dot(uint64_t w, uint64_t ws, uint64_t x, uint64_t xs, uint32_t cols, uint32_t r) {
    const unsigned lane = threadIdx.x & 31u, nb = cols / 32;
    float acc = 0.f;
    const auto xp = ptr<const U4>(x);
    if constexpr (Q3) {
        // Q3 blocks are 12 bytes and rows are tight. A 16-byte typed
        // load would overread and would claim alignment the pack lacks.
        const auto rsrc = __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(w),
                                                           0, 0x7fffffffu, 0x00027000);
        const unsigned row_bytes = r * (12u * nb);
        const auto sp = ptr<const uint32_t>(ws) + r * (nb / 2);
        const auto sc = ptr<const F2>(xs);
        const unsigned steps = (nb + 31) / 32;
        unsigned chunk = (r & 15u) % steps;
        #pragma unroll 1
        for (unsigned j = 0; j < steps; ++j) {
            const unsigned b = chunk * 32 + lane;
            if (++chunk == steps) chunk = 0;
            if (b < nb) {
                // glc|slc matches the nontemporal weight loads. Read exactly
                // this block, including at the end of an unpadded Q3 row.
                const U3 qw = __builtin_bit_cast(U3, __builtin_amdgcn_raw_buffer_load_b96(
                    rsrc, row_bytes + 12u * b, 0u, 3u));
                const uint32_t dm = sp[b/2];
                const F2 sx = sc[b];
                const U4 xq = xp[b];
                const int v = q3_block_dot(qw[0], qw[1], qw[2], xq[0], xq[1], xq[2], xq[3],
                                           [](uint32_t w, uint32_t x, int s) { return dot8(w, x, s); });
                acc = fmaf(half(dm), sx[0] * float(v) - half(dm >> 16) * sx[1], acc);
            }
        }
    } else {
        const auto wp = ptr<const U4>(w) + r * nb;
        const auto sp = ptr<const uint16_t>(ws) + r * nb;
        #pragma unroll 1
        for (unsigned b = lane; b < nb; b += 32)
            acc = fmaf(float(dot8x4(__builtin_nontemporal_load(wp+b), xp[b])), half(sp[b]) * ptr<const float>(xs)[2u*b], acc);
    }
    return sum<32>(acc);
}

DEV void invalid_ids(uint64_t ids, uint32_t k, uint32_t experts, uint64_t status) {
    if (blockIdx.x || threadIdx.x) return;
    for (unsigned j = 0; j < k; ++j) {
        const unsigned id = ptr<const uint32_t>(ids)[j];
        if (id >= experts && id != ~0u) {
            // Exactly one writer in this dispatch. The queue orders both phases.
            *ptr<uint32_t>(status) |= 1u;
            return;
        }
    }
}
} // namespace

#ifndef VJ_DSPARK_V4_HELPERS
#define DENSE_ENTRY(name, format) \
extern "C" __global__ __launch_bounds__(256, 4) void name(DenseArgs a) { dense<format>(a); }
DENSE_ENTRY(vj_dspark_tile_w4a4, W4A4)
DENSE_ENTRY(vj_dspark_tile_w4a8, W4A8)
extern "C" __global__ __launch_bounds__(256, 4) void vj_dspark_tile_q8_wave(DenseArgs a) {
    // Hoist all six row predicates out of the K loop on full tiles.
    if (a.m == kMaxRows) {
        a.m = kMaxRows;
        dense<Q8Wave64>(a);
    } else dense<Q8Wave64>(a);
}
DENSE_ENTRY(vj_dspark_tile_q8_halfwave, Q8Halfwave)
DENSE_ENTRY(vj_dspark_tile_q8_wg, Q8Workgroup)
#undef DENSE_ENTRY
extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_tile_w4a8_m3(DenseArgs a) { dense<W4A8, 3>(a); }
extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_tile_q8_halfwave_m3(DenseArgs a) { dense<Q8Halfwave, 3>(a); }
extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_tile_q8_ffn(DenseArgs a) { dense<Q8Ffn>(a); }

#endif
DEV void draft_norm(NormGrid::Item a) {
    const unsigned tid = threadIdx.x, lane = tid & 63u;
    const auto r = a.row;
    auto x = ptr<const float>(r.x);
    float ss = 0.f;
    for (unsigned i = lane; i < a.cols; i += 64) ss = fmaf(x[i], x[i], ss);
    const float inv = rsqrtf(sum<64>(ss) / a.cols + a.eps);
    const auto w = ptr<const float>(r.norm);
    for (unsigned b = tid / 32; b < a.cols / 32; b += 8) {
        const unsigned sub = tid & 31u, i = b * 32 + sub;
        const float v = x[i] * inv * (w ? w[i] : 1.f);
        if (r.y) ptr<float>(r.y)[i] = v;
        if (a.mode == 1) quant<false, true>(v, b, sub, r.q, r.scale);
        if (a.mode == 2) quant<false>(v, b, sub, r.q, r.scale);
        if (a.mode == 3) quant<true>(v, b, sub, r.q, r.scale);
    }
}

#ifndef VJ_DSPARK_V4_HELPERS
extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_tile_norm(NormArgs a) { draft_norm({a.row[blockIdx.x], a.cols, a.mode, a.eps, 0}); }

// Concatenate independent grids, not their K reductions: the last layer
// retains all five KV rows even when the query grid is shorter.
struct DensePair { DenseArgs q, kv; };
extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_qkv_norm(NormGrid a) { draft_norm(a.item[blockIdx.x]); }
extern "C" __global__ __launch_bounds__(256, 5)
void vj_dspark_qkv_dense(DensePair a) {
    unsigned width = a.q.format==Q8Workgroup ? 1 : a.q.format==Q8Wave64 ? 4 : 8;
    unsigned split = (a.q.rows+width-1)/width;
    const auto& d = blockIdx.x < split ? a.q : a.kv;
    unsigned block = blockIdx.x < split ? blockIdx.x : blockIdx.x-split;
    if (d.format==Q8Halfwave || d.format==W4A8) dense_staged_w32<5>(d,block,static_cast<DenseFormat>(d.format));
    else if (d.format==Q8Workgroup) dense<Q8Workgroup,5>(d,block);
    else if (d.format==Q8Wave64) dense<Q8Wave64,5>(d,block);
}

extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_tile_quant(QuantArgs a) {
    const unsigned wg = blockIdx.x, tid = threadIdx.x;
    const auto r = a.row[wg / a.groups_per_row];
    const unsigned b = (wg % a.groups_per_row) * 8 + tid / 32;
    if (b >= a.cols / 32) return;
    const float v = ptr<const float>(r.x)[b * 32 + (tid & 31u)];
    if (a.sub4) quant<true>(v, b, tid & 31u, r.q, r.scale);
    else quant<false>(v, b, tid & 31u, r.q, r.scale);
}

#endif
DEV void draft_f32(F32Args a) {
    const unsigned wg = blockIdx.x, tid = threadIdx.x, lane = tid & 63u;
    if (wg >= a.gemv_groups) {
        const unsigned b = (wg - a.gemv_groups) * 8 + tid / 32;
        if (b >= a.cols / 32) return;
        const float v = ptr<const float>(a.x)[b * 32 + (tid & 31u)];
        if (a.q4) quant<true>(v, b, tid & 31u, a.q4, a.sc4);
        if (a.q8) quant<false>(v, b, tid & 31u, a.q8, a.sc8);
        return;
    }
    auto out = ptr<float>(a.y);
    if (a.format == Serial) {
        // Same serial chain with coalesced weight staging as the VM slow mode.
        __shared__ float tile[8][257];
        const unsigned r = wg * 8 + tid;
        float acc = 0.f;
        for (unsigned c = 0; c < a.cols; c += 256) {
            const unsigned n = min(256u, a.cols - c);
            if (tid < n)
                for (unsigned j = 0; j < 8 && wg * 8 + j < a.rows; ++j)
                    tile[j][tid] = ptr<const float>(a.w)[uint64_t(wg * 8 + j) * a.cols + c + tid];
            __syncthreads();
            if (tid < 8 && r < a.rows)
                for (unsigned j = 0; j < n; ++j) acc = fmaf(tile[tid][j], ptr<const float>(a.x)[c+j], acc);
            __syncthreads();
        }
        if (tid < 8 && r < a.rows) out[r] = acc;
    } else if (a.format == Workgroup) {
        __shared__ float part[4];
        float acc = 0.f;
        for (unsigned c = tid; c < a.cols/4; c += 256)
            acc = madd(ptr<const F4>(a.w)[uint64_t(wg) * (a.cols/4) + c], ptr<const F4>(a.x)[c], acc);
        acc = sum<64>(acc);
        if (!lane) part[tid/64] = acc;
        __syncthreads();
        if (!tid) out[wg] = part[0] + part[1] + part[2] + part[3];
    } else {
        const unsigned r = wg * 4 + tid/64;
        if (r >= a.rows) return;
        float acc = 0.f;
        if (a.format == BF16) {
            for (unsigned c = lane; c < a.cols/8; c += 64) {
                const U4 u = ptr<const U4>(a.w)[uint64_t(r) * (a.cols/8) + c];
                F4 v{};
                v[0] = __uint_as_float(u[0] << 16); v[1] = __uint_as_float(u[0] & 0xffff0000u);
                v[2] = __uint_as_float(u[1] << 16); v[3] = __uint_as_float(u[1] & 0xffff0000u);
                acc = madd(v, ptr<const F4>(a.x)[2*c], acc);
                v[0] = __uint_as_float(u[2] << 16); v[1] = __uint_as_float(u[2] & 0xffff0000u);
                v[2] = __uint_as_float(u[3] << 16); v[3] = __uint_as_float(u[3] & 0xffff0000u);
                acc = madd(v, ptr<const F4>(a.x)[2*c+1], acc);
            }
        } else {
            for (unsigned c = lane; c < a.cols/2; c += 64) {
                const F2 w = ptr<const F2>(a.w)[uint64_t(r) * (a.cols/2) + c], x = ptr<const F2>(a.x)[c];
                acc = fmaf(w[1], x[1], fmaf(w[0], x[0], acc));
            }
        }
        acc = sum<64>(acc);
        if (!lane) out[r] = acc;
    }
}

#ifndef VJ_DSPARK_V4_HELPERS
extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_f32(F32Args a) { draft_f32(a); }

extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_moe_gu(GateUpArgs a) {
    const unsigned tid = threadIdx.x, lane = tid & 31u;
    const unsigned blocks = a.inter / 32;
    const unsigned slot = blockIdx.x / blocks, b = blockIdx.x % blocks;
    const bool shared = slot == a.top_k;
    const unsigned id = shared ? 0 : ptr<const uint32_t>(a.ids)[slot];
    invalid_ids(a.ids, a.top_k, a.experts, a.status);
    __shared__ float v[2][32];
    #pragma unroll 1
    for (unsigned u = 0; u < 2; ++u) {
        uint64_t w = u ? a.shared_up : a.shared_gate;
        uint64_t ws = u ? a.shared_up_s : a.shared_gate_s;
        if (!shared) {
            const ExpertPlane e = u ? a.up : a.gate;
            w = e.w + id*e.expert_w_stride;
            ws = e.ws + id*e.expert_s_stride;
        }
        #pragma unroll 1
        for (unsigned c = tid / 32; c < 32; c += 8) {
            const unsigned r = b * 32 + c;
            float z = 0.f;
            if (shared) z = expert_dot<false>(w, ws, a.x, a.xs, a.dim, r);
            else if (id < a.experts) z = expert_dot<true>(w, ws, a.x, a.xs, a.dim, r);
            if (!lane) v[u][c] = z;
        }
    }
    __syncthreads();
    if (tid < 32) {
        float g = v[0][tid], u = v[1][tid];
        if (a.limit > 0.f) { g = fminf(g, a.limit); u = fmaxf(-a.limit, fminf(u, a.limit)); }
        quant<true>((g / (1.f + __expf(-g))) * u, shared ? b : slot * blocks + b, lane,
                    shared ? a.sq : a.eq, shared ? a.ss : a.es);
    }
}

extern "C" __global__ __launch_bounds__(256, 6)
void vj_dspark_moe_down(DownArgs a) {
    const unsigned tid = threadIdx.x, r = blockIdx.x * 8 + tid / 32;
    if (r >= a.dim) return;
    float acc = 0.f;
    #pragma unroll 1
    for (unsigned j = 0; j < a.top_k; ++j) {
        const unsigned id = ptr<const uint32_t>(a.ids)[j];
        float v = 0.f;
        if (id < a.experts)
            v = expert_dot<true>(a.down.w + id*a.down.expert_w_stride, a.down.ws + id*a.down.expert_s_stride,
                                 a.eq + j*(a.inter/2), a.es + j*(a.inter/4), a.inter, r);
        acc = fmaf(ptr<const float>(a.weights)[j], v, acc);
    }
    const float shared = expert_dot<false>(a.shared_down, a.shared_down_s, a.sq, a.ss, a.inter, r);
    if (!(tid & 31u)) ptr<float>(a.y)[r] = acc + shared;
}

#include "vj_dspark_batch.hiph"
#include "vj_dspark_boundary.hiph"
#endif
