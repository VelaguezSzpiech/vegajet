// SPDX-License-Identifier: AGPL-3.0-only
// DS4.1 GSQ-RCO IQ1_M routed-expert M=1 kernels (gfx906):
//   * Fused Gate + Up + Clamped SwiGLU (vj_ds41_iq1m_gu_m1_<type>)
//   * Fused Down + Weighted Combine    (vj_ds41_iq1m_down_m1_<type>)
//
// Compile with -DVJ_IQ_TYPE=<19|29|16|17|22> (IQ1_S=19, IQ1_M=29, IQ2_XXS=16, IQ2_XS=17, IQ2_S=22)
// and -DVJ_IQ_OP=<0|1> (0 = GU+SwiGLU, 1 = Down+Combine) so every code object carries exactly one
// decoder, fits <= 40 VGPRs, <= 10,240 B LDS (6 WGs/CU = 24 waves/CU), 0 spills, 0 flat loads,
// 0 v_mul_lo_u32 inside inner loops, and tiny .text (< 6 KiB).
//
// Bit-exact weight decode against ggml (verified against upstream ggml-quants.c):
//   * IQ1_S / IQ1_M: grid[j] in {-1, 0, +1}, delta = +-0.125f via precomputed sum8.
//   * IQ2_XXS / IQ2_XS / IQ2_S: +-grid[j] in {-43, -25, -8, +8, +25, +43}.
// Supports BOTH agreed TP3 shard layouts (3/3/3 resident inter=768 and alternating 4/2/3 & 3/2/4
// cold inter in {512, 768, 1024}) mixed in one launch via IqSlotDesc[n_slots].
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "core/ggml_iq_tables.hpp"
#include "ops/kernels/vj_ds41_iq1m_abi.hpp"

#ifndef VJ_IQ_TYPE
#define VJ_IQ_TYPE 19
#endif

#ifndef VJ_IQ_OP
#define VJ_IQ_OP 0
#endif

using namespace vegajet::ds41_iq1m_abi;
namespace iqt = vegajet::ggml_tables;

namespace {

// Block byte sizes (exact GGML layout, 256 weights per superblock).
#if VJ_IQ_TYPE == 19
constexpr uint32_t kBlkBytes = 50u;   // IQ1_S
#elif VJ_IQ_TYPE == 29
constexpr uint32_t kBlkBytes = 56u;   // IQ1_M
#elif VJ_IQ_TYPE == 16
constexpr uint32_t kBlkBytes = 66u;   // IQ2_XXS
#elif VJ_IQ_TYPE == 17
constexpr uint32_t kBlkBytes = 74u;   // IQ2_XS
#elif VJ_IQ_TYPE == 22
constexpr uint32_t kBlkBytes = 82u;   // IQ2_S
#else
#error "Unsupported VJ_IQ_TYPE"
#endif

template <typename T>
__device__ __forceinline__ T __attribute__((address_space(1)))* as_global(uint64_t p) {
    return reinterpret_cast<T __attribute__((address_space(1)))*>(p);
}

using GBytePtr = const uint8_t __attribute__((address_space(1)))*;

__device__ __forceinline__ float ld_f16(GBytePtr __restrict__ p) {
    const uint16_t h = static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
    return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

__device__ __forceinline__ uint16_t ld_u16(GBytePtr __restrict__ p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t ld_u32(GBytePtr __restrict__ p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) | (static_cast<uint32_t>(p[3]) << 24);
}

// 4-bit nibble -> 4-byte sign mask (0xFF where bit is 1, 0x00 where bit is 0).
__device__ __forceinline__ uint32_t byte_mask4(uint32_t n) {
    return ((n & 1u) ? 0x000000FFu : 0u) | ((n & 2u) ? 0x0000FF00u : 0u) |
           ((n & 4u) ? 0x00FF0000u : 0u) | ((n & 8u) ? 0xFF000000u : 0u);
}

// Exact two's-complement negation of selected non-zero bytes in {8, 25, 43} (no carry crosses bytes).
__device__ __forceinline__ uint32_t apply_signs(uint32_t g4, uint32_t sm) {
    return (g4 ^ sm) + (sm & 0x01010101u);
}

// ggml ksigns_iq2xs[e]: 7 stored sign bits + even-parity bit 7.
__device__ __forceinline__ uint32_t ksigns7(uint32_t e) {
    return e | ((static_cast<uint32_t>(__popc(e)) & 1u) << 7);
}

// Half-wave (32-lane) XOR butterfly reduction.
__device__ __forceinline__ float sum32(float v) {
    v += __shfl_xor(v, 16);
    v += __shfl_xor(v, 8);
    v += __shfl_xor(v, 4);
    v += __shfl_xor(v, 2);
    v += __shfl_xor(v, 1);
    return v;
}

__device__ __forceinline__ float clamped_swiglu(float g, float u, float c) {
    if (c > 0.0f) {
        g = fminf(c, g); // 1214: the gate is limited from above only
        u = fminf(c, fmaxf(-c, u));
    }
    const float sig = 1.0f / (1.0f + __expf(-g));
    return (g * sig) * u;
}

// LDS lookup tables per IQ type (all fit <= 5,120 B for GU and <= 8,192 B for Down,
// keeping total LDS <= 10,240 B < 10,922 B -> full 6 WGs/CU = 24 waves/CU!).
#if VJ_IQ_TYPE == 19 || VJ_IQ_TYPE == 29
struct IqLutLds {
    uint16_t grid_u16[2048]; // 4,096 B: 8 x 2-bit (grid[j]+1) in {0,1,2}
    uint32_t u8_to_i8x4[256];// 1,024 B: 4 x 2-bit -> 4 signed int8 in {-1,0,+1}
};
__device__ __forceinline__ void load_lut(IqLutLds& lut, uint32_t tid) {
    for (uint32_t i = tid; i < 2048u; i += 256u) {
        lut.grid_u16[i] = iqt::iq1s_grid_u16[i];
    }
    // Thread tid builds u8_to_i8x4[tid] arithmetically (0 memory traffic!).
    const uint32_t c0 = (tid & 3u) - 1u;
    const uint32_t c1 = ((tid >> 2) & 3u) - 1u;
    const uint32_t c2 = ((tid >> 4) & 3u) - 1u;
    const uint32_t c3 = ((tid >> 6) & 3u) - 1u;
    lut.u8_to_i8x4[tid] = (c0 & 0xFFu) | ((c1 & 0xFFu) << 8) | ((c2 & 0xFFu) << 16) | ((c3 & 0xFFu) << 24);
}
#elif VJ_IQ_TYPE == 16
struct IqLutLds {
    uint64_t grid[256]; // 2,048 B
};
__device__ __forceinline__ void load_lut(IqLutLds& lut, uint32_t tid) {
    lut.grid[tid] = iqt::iq2xxs_grid[tid];
}
#elif VJ_IQ_TYPE == 17
struct IqLutLds {
    uint64_t grid[512]; // 4,096 B
};
__device__ __forceinline__ void load_lut(IqLutLds& lut, uint32_t tid) {
    lut.grid[tid] = iqt::iq2xs_grid[tid];
    lut.grid[tid + 256u] = iqt::iq2xs_grid[tid + 256u];
}
#elif VJ_IQ_TYPE == 22
#if VJ_IQ_OP == 0
// GU (K=5120 -> 5,120 B x_q): use 4 KiB iq2s_grid32 so total LDS = 9,216 B <= 10,922 B!
struct IqLutLds {
    uint32_t grid32[1024]; // 4,096 B
};
__device__ __forceinline__ void load_lut(IqLutLds& lut, uint32_t tid) {
    for (uint32_t i = tid; i < 1024u; i += 256u) {
        lut.grid32[i] = iqt::iq2s_grid32[i];
    }
}
#else
// Down (K<=1024 -> 1,024 B x_q): raw 8 KiB iq2s_grid fits in 9,216 B <= 10,922 B!
struct IqLutLds {
    uint64_t grid[1024]; // 8,192 B
};
__device__ __forceinline__ void load_lut(IqLutLds& lut, uint32_t tid) {
    for (uint32_t i = tid; i < 1024u; i += 256u) {
        lut.grid[i] = iqt::iq2s_grid[i];
    }
}
#endif
#endif

// Evaluates ONE 256-weight superblock's 8-weight slice for lane t = 4*ib + l (ib in 0..7, l in 0..3)
// and accumulates into `acc`. Zero v_mul_lo_u32 inside.
__device__ __forceinline__ float eval_blk8(GBytePtr __restrict__ blk,
                                           const IqLutLds& lut,
                                           uint32_t t, uint32_t ib, uint32_t l,
                                           uint32_t x_lo, uint32_t x_hi,
                                           float xs, int32_t s8, float acc) {
#if VJ_IQ_TYPE == 19
    // IQ1_S: [0..1] f16 d, [2..33] qs[32], [34..49] qh[8] (u16)
    const float d = ld_f16(blk);
    const uint32_t qsb = blk[2u + t];
    const uint32_t qhb = ld_u16(blk + 34u + (ib << 1));
    const uint32_t shift = l + (l << 1); // 3 * l (no mul)
    const uint32_t idx = qsb | (((qhb >> shift) & 7u) << 8);
    const uint32_t g16 = lut.grid_u16[idx];
    const uint32_t w_lo = lut.u8_to_i8x4[g16 & 0xFFu];
    const uint32_t w_hi = lut.u8_to_i8x4[g16 >> 8];
    int32_t dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_lo), static_cast<int32_t>(x_lo), 0, false);
    dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_hi), static_cast<int32_t>(x_hi), dot, false);
    const float dl = d * static_cast<float>((((qhb >> 12) & 7u) << 1) | 1u);
    const float delta = (qhb & 0x8000u) ? -0.125f : 0.125f;
    return fmaf(dl * xs, fmaf(delta, static_cast<float>(s8), static_cast<float>(dot)), acc);

#elif VJ_IQ_TYPE == 29
    // IQ1_M: [0..31] qs[32], [32..47] qh[16], [48..55] scales[8] (4 x u16 = 2 x u32)
    const uint32_t qsb = blk[t];
    const uint32_t qh_byte = blk[32u + (ib << 1) + (l >> 1)];
    const uint32_t nib = (l & 1u) ? (qh_byte >> 4) : (qh_byte & 0xFu);
    const uint32_t idx = qsb | ((nib & 7u) << 8);
    const float delta = (nib & 8u) ? -0.125f : 0.125f;

    const uint32_t sw0 = ld_u32(blk + 48u);
    const uint32_t sw1 = ld_u32(blk + 52u);
    const uint16_t d16 = static_cast<uint16_t>(
        ((sw0 >> 12) & 0x000Fu) | ((sw0 >> 24) & 0x00F0u) |
        ((sw1 >> 4) & 0x0F00u) | ((sw1 >> 16) & 0xF000u));
    const float d = static_cast<float>(__builtin_bit_cast(_Float16, d16));
    const uint32_t sc_pair = (ib & 4u) ? sw1 : sw0;
    const uint32_t sc_word = (ib & 2u) ? (sc_pair >> 16) : sc_pair;
    const uint32_t sh = ((ib & 1u) ? 6u : 0u) + ((l & 2u) ? 3u : 0u);
    const float dl = d * static_cast<float>((((sc_word >> sh) & 7u) << 1) | 1u);

    const uint32_t g16 = lut.grid_u16[idx];
    int32_t dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(lut.u8_to_i8x4[g16 & 0xFFu]),
                                         static_cast<int32_t>(x_lo), 0, false);
    dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(lut.u8_to_i8x4[g16 >> 8]),
                                 static_cast<int32_t>(x_hi), dot, false);
    return fmaf(dl * xs, fmaf(delta, static_cast<float>(s8), static_cast<float>(dot)), acc);

#elif VJ_IQ_TYPE == 16
    // IQ2_XXS: [0..1] f16 d, [2..65] 8 x {aux0(4B), aux1(4B)}
    (void)s8;
    const float d = ld_f16(blk);
    const uint32_t idx = blk[2u + (ib << 3) + l];
    const uint32_t aux1 = ld_u32(blk + 6u + (ib << 3));
    const uint32_t sh7 = (l << 3) - l; // 7 * l (no mul)
    const uint32_t signs = ksigns7((aux1 >> sh7) & 127u);
    const uint64_t g = lut.grid[idx];
    const uint32_t w_lo = apply_signs(static_cast<uint32_t>(g), byte_mask4(signs & 15u));
    const uint32_t w_hi = apply_signs(static_cast<uint32_t>(g >> 32), byte_mask4(signs >> 4));
    int32_t dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_lo), static_cast<int32_t>(x_lo), 0, false);
    dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_hi), static_cast<int32_t>(x_hi), dot, false);
    const float db = d * fmaf(static_cast<float>(aux1 >> 28), 0.25f, 0.125f);
    return fmaf(db * xs, static_cast<float>(dot), acc);

#elif VJ_IQ_TYPE == 17
    // IQ2_XS: [0..1] f16 d, [2..65] qs[32] (u16), [66..73] scales[8] (u8)
    (void)s8;
    const float d = ld_f16(blk);
    const uint32_t q16 = ld_u16(blk + 2u + (t << 1));
    const uint32_t idx = q16 & 511u;
    const uint32_t signs = ksigns7(q16 >> 9);
    const uint32_t sc = blk[66u + ib];
    const uint32_t s4 = (l & 2u) ? (sc >> 4) : (sc & 0xFu);
    const uint64_t g = lut.grid[idx];
    const uint32_t w_lo = apply_signs(static_cast<uint32_t>(g), byte_mask4(signs & 15u));
    const uint32_t w_hi = apply_signs(static_cast<uint32_t>(g >> 32), byte_mask4(signs >> 4));
    int32_t dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_lo), static_cast<int32_t>(x_lo), 0, false);
    dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_hi), static_cast<int32_t>(x_hi), dot, false);
    const float db = d * fmaf(static_cast<float>(s4), 0.25f, 0.125f);
    return fmaf(db * xs, static_cast<float>(dot), acc);

#elif VJ_IQ_TYPE == 22
    // IQ2_S: [0..1] f16 d, [2..33] qs[32], [34..65] signs[32], [66..73] qh[8], [74..81] scales[8]
    (void)s8;
    const float d = ld_f16(blk);
    const uint32_t qsb = blk[2u + t];
    const uint32_t signs = blk[34u + t];
    const uint32_t qhb = blk[66u + ib];
    const uint32_t idx = qsb | (((qhb >> (l << 1)) & 3u) << 8);
    const uint32_t sc = blk[74u + ib];
    const uint32_t s4 = (l & 2u) ? (sc >> 4) : (sc & 0xFu);
#if VJ_IQ_OP == 0
    // iq2s_grid32 packs byte j = code[j] | (code[j+4] << 2) for j=0..3, codes in {0,1,2} -> {8,25,43}.
    const uint32_t g32 = lut.grid32[idx];
    constexpr uint32_t kMagLut = 0x002B1908u; // {8, 25, 43, 0}
    const uint32_t w_lo = apply_signs(__builtin_amdgcn_perm(0u, kMagLut, g32 & 0x03030303u),
                                      byte_mask4(signs & 15u));
    int32_t dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_lo), static_cast<int32_t>(x_lo), 0, false);
    const uint32_t w_hi = apply_signs(__builtin_amdgcn_perm(0u, kMagLut, (g32 >> 2) & 0x03030303u),
                                      byte_mask4(signs >> 4));
    dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_hi), static_cast<int32_t>(x_hi), dot, false);
#else
    const uint64_t g = lut.grid[idx];
    const uint32_t w_lo = apply_signs(static_cast<uint32_t>(g), byte_mask4(signs & 15u));
    const uint32_t w_hi = apply_signs(static_cast<uint32_t>(g >> 32), byte_mask4(signs >> 4));
    int32_t dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_lo), static_cast<int32_t>(x_lo), 0, false);
    dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w_hi), static_cast<int32_t>(x_hi), dot, false);
#endif
    const float db = d * fmaf(static_cast<float>(s4), 0.25f, 0.125f);
    return fmaf(db * xs, static_cast<float>(dot), acc);
#endif
}

} // namespace

// Symbol name generator per (OP, TYPE).
#define VJ_IQ_CAT2(a, b) a##b
#define VJ_IQ_CAT(a, b) VJ_IQ_CAT2(a, b)

#if VJ_IQ_TYPE == 19
#define VJ_IQ_SFX iq1s
#elif VJ_IQ_TYPE == 29
#define VJ_IQ_SFX iq1m
#elif VJ_IQ_TYPE == 16
#define VJ_IQ_SFX iq2xxs
#elif VJ_IQ_TYPE == 17
#define VJ_IQ_SFX iq2xs
#elif VJ_IQ_TYPE == 22
#define VJ_IQ_SFX iq2s
#endif

#if VJ_IQ_OP == 0
// =================================================================================================
// Fused Gate + Up + Clamped SwiGLU (M=1, 256 threads = 4 waves = 8 rows/WG).
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 6)
void VJ_IQ_CAT(vj_ds41_iq1m_gu_m1_, VJ_IQ_SFX)(IqGuM1Args a) {
    if (a.abi != kAbiMagic) return;
    const uint32_t slot = blockIdx.y;
    if (slot >= a.n_slots) return;

    const auto* slots = as_global<const IqSlotDesc>(a.slots_ptr);
    const uint32_t sd_inter = slots[slot].inter;
    const uint64_t sd_gate_ptr = slots[slot].gate_ptr;
    const uint64_t sd_up_ptr = slots[slot].up_ptr;
    const uint32_t row_base = blockIdx.x << 3; // 8 rows per WG
    if (row_base >= sd_inter) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t half_w = lane >> 5;           // 0 or 1 (2 rows per wave)
    const uint32_t row_w0 = row_base + (wave_id << 1); // wave-uniform SGPR!
    const uint32_t row = row_w0 + half_w;
    const uint32_t t = lane & 31u;
    const uint32_t ib = t >> 2;
    const uint32_t l = t & 3u;

    __shared__ IqLutLds s_lut;
    __shared__ uint32_t s_xq[kHidden >> 2]; // 5,120 B = 1,280 u32 words

    load_lut(s_lut, tid);
    const uint32_t n_words = a.hidden >> 2;
    const auto* __restrict__ gx_q = as_global<const uint32_t>(a.x_q);
    for (uint32_t i = tid; i < n_words; i += 256u) {
        s_xq[i] = gx_q[i];
    }
    __syncthreads();

    if (row >= sd_inter) return;

    const uint32_t nblk = a.hidden >> 8; // 20 for 5120
    const uint32_t row_bytes = nblk * kBlkBytes; // <= 1,640 B (wave-uniform SGPR!)
    const uint64_t wave_off = static_cast<uint64_t>(row_w0) * row_bytes;
    GBytePtr __restrict__ gp_base = as_global<const uint8_t>(sd_gate_ptr + wave_off);
    GBytePtr __restrict__ up_base = as_global<const uint8_t>(sd_up_ptr + wave_off);
    const auto* __restrict__ xs_ptr = as_global<const float>(a.x_s);
    const auto* __restrict__ sum8_ptr = as_global<const int16_t>(a.x_sum8);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    uint32_t blk_off = half_w ? row_bytes : 0u; // single VGPR offset shared by gate & up!

    #pragma nounroll
    for (uint32_t b = 0u; b < nblk; ++b) {
        const uint32_t x_off = (b << 6) | (t << 1);
        const uint32_t x_lo = s_xq[x_off];
        const uint32_t x_hi = s_xq[x_off + 1u];
        const float xs = xs_ptr[(b << 3) | ib];
        const int32_t s8 = static_cast<int32_t>(sum8_ptr[(b << 5) | t]);
        acc_g = eval_blk8(gp_base + blk_off, s_lut, t, ib, l, x_lo, x_hi, xs, s8, acc_g);
        __builtin_amdgcn_sched_barrier(0);
        acc_u = eval_blk8(up_base + blk_off, s_lut, t, ib, l, x_lo, x_hi, xs, s8, acc_u);
        blk_off += kBlkBytes;
    }

    acc_g = sum32(acc_g);
    acc_u = sum32(acc_u);
    if (t == 0u) {
        auto* __restrict__ out = as_global<float>(a.ea_out) +
                                 static_cast<uint64_t>(slot) * a.ea_stride_elems;
        out[row] = clamped_swiglu(acc_g, acc_u, a.clamp);
    }
}

#else
// =================================================================================================
// Fused Down + Weighted Combine (M=1, 256 threads = 4 waves = 8 rows/WG).
// Loops over all active slots (0..n_slots-1) with mixed 512/768/1024 inter widths.
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 6)
void VJ_IQ_CAT(vj_ds41_iq1m_down_m1_, VJ_IQ_SFX)(IqDownM1Args a) {
    if (a.abi != kAbiMagic) return;
    const uint32_t row_base = blockIdx.x << 3; // 8 rows per WG
    if (row_base >= a.hidden) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave_id = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t half_w = lane >> 5;
    const uint32_t row_w0 = row_base + (wave_id << 1);
    const uint32_t row = row_w0 + half_w;
    const uint32_t t = lane & 31u;
    const uint32_t ib = t >> 2;
    const uint32_t l = t & 3u;

    __shared__ IqLutLds s_lut;
    __shared__ uint32_t s_xq[kMaxInterShard >> 2]; // 1,024 B = 256 u32 words (one slot at a time)

    load_lut(s_lut, tid);
    __syncthreads();

    const auto* slots = as_global<const IqSlotDesc>(a.slots_ptr);
    float y_acc = 0.0f;

    for (uint32_t s = 0u; s < a.n_slots; ++s) {
        const uint32_t sd_inter = slots[s].inter;
        const uint64_t sd_down_ptr = slots[s].down_ptr;
        const float sd_weight = slots[s].weight;
        const uint32_t n_words = sd_inter >> 2; // 128, 192, or 256
        const auto* __restrict__ src_q = as_global<const uint32_t>(
            a.ea_q + static_cast<uint64_t>(s) * a.q_stride_bytes);
        if (tid < n_words) {
            s_xq[tid] = src_q[tid];
        }
        __syncthreads();

        if (row < a.hidden) {
            const uint32_t nblk = sd_inter >> 8; // 2, 3, or 4
            const uint32_t row_bytes = nblk * kBlkBytes;
            const uint64_t wave_off = static_cast<uint64_t>(row_w0) * row_bytes;
            GBytePtr __restrict__ dp_base = as_global<const uint8_t>(sd_down_ptr + wave_off);
            const auto* __restrict__ xs_ptr =
                as_global<const float>(a.ea_s) + static_cast<uint64_t>(s) * a.s_stride_elems;
            const auto* __restrict__ sum8_ptr =
                as_global<const int16_t>(a.ea_sum8) + static_cast<uint64_t>(s) * a.sum8_stride_elems;

            float slot_acc = 0.0f;
            uint32_t blk_off = half_w ? row_bytes : 0u;

            #pragma nounroll
            for (uint32_t b = 0u; b < nblk; ++b) {
                const uint32_t x_off = (b << 6) | (t << 1);
                const uint32_t x_lo = s_xq[x_off];
                const uint32_t x_hi = s_xq[x_off + 1u];
                const float xs = xs_ptr[(b << 3) | ib];
                const int32_t s8 = static_cast<int32_t>(sum8_ptr[(b << 5) | t]);
                slot_acc = eval_blk8(dp_base + blk_off, s_lut, t, ib, l, x_lo, x_hi, xs, s8, slot_acc);
                blk_off += kBlkBytes;
            }
            y_acc = fmaf(sd_weight, slot_acc, y_acc);
        }
        __syncthreads();
    }

    if (row < a.hidden) {
        y_acc = sum32(y_acc);
        if (t == 0u) {
            auto* __restrict__ out = as_global<float>(a.y_out);
            out[row] = a.add_to_out ? (out[row] + y_acc) : y_acc;
        }
    }
}
#endif
