// SPDX-License-Identifier: AGPL-3.0-only
// DS4.1 GSQ-RCO IQ1_M batched M=2..6 routed-expert kernels (gfx906):
//   * Fused Gate + Up + Clamped SwiGLU (vj_ds41_iq1m_gu_batch_<type>)
//   * Fused Weighted Down              (vj_ds41_iq1m_down_batch_<type>)
//   * Batch Slot Combine               (vj_ds41_iq1m_batch_combine)
//
// Each unique expert task evaluates m_rows in [1..6] tokens simultaneously, loading and decoding
// each 256-weight GGML IQ superblock ONCE and reusing the decoded int8 weights across all m_rows!
// Stages 1 superblock (256 weights x up to 6 rows = 2,112 B) in LDS at a time so total LDS stays
// <= 10,304 B (< 10,922 B) for ALL 5 IQ types (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S), with
// mixed 3/3/3 resident (inter=768) and 4/2/3 & 3/2/4 cold (inter in {512, 768, 1024}) widths.
//
// Compile with -DVJ_IQ_TYPE=<19|29|16|17|22> and -DVJ_IQ_OP=<0|1> (or -DVJ_IQ_COMBINE=1).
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

template <typename T>
__device__ __forceinline__ T __attribute__((address_space(1)))* as_global(uint64_t p) {
    return reinterpret_cast<T __attribute__((address_space(1)))*>(p);
}

using GBytePtr = const uint8_t __attribute__((address_space(1)))*;

#if VJ_IQ_TYPE == 19
constexpr uint32_t kBlkBytes = 50u;
#elif VJ_IQ_TYPE == 29
constexpr uint32_t kBlkBytes = 56u;
#elif VJ_IQ_TYPE == 16
constexpr uint32_t kBlkBytes = 66u;
#elif VJ_IQ_TYPE == 17
constexpr uint32_t kBlkBytes = 74u;
#elif VJ_IQ_TYPE == 22
constexpr uint32_t kBlkBytes = 82u;
#else
#error "Unsupported VJ_IQ_TYPE"
#endif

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

__device__ __forceinline__ uint32_t byte_mask4(uint32_t n) {
    return ((n & 1u) ? 0x000000FFu : 0u) | ((n & 2u) ? 0x0000FF00u : 0u) |
           ((n & 4u) ? 0x00FF0000u : 0u) | ((n & 8u) ? 0xFF000000u : 0u);
}

__device__ __forceinline__ uint32_t apply_signs(uint32_t g4, uint32_t sm) {
    return (g4 ^ sm) + (sm & 0x01010101u);
}

__device__ __forceinline__ uint32_t ksigns7(uint32_t e) {
    return e | ((static_cast<uint32_t>(__popc(e)) & 1u) << 7);
}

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

#if VJ_IQ_TYPE == 19 || VJ_IQ_TYPE == 29
struct IqLutLds {
    uint16_t grid_u16[2048]; // 4,096 B
    uint32_t u8_to_i8x4[256];// 1,024 B
};
__device__ __forceinline__ void load_lut(IqLutLds& lut, uint32_t tid) {
    for (uint32_t i = tid; i < 2048u; i += 256u) lut.grid_u16[i] = iqt::iq1s_grid_u16[i];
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
struct IqLutLds {
    uint64_t grid[1024]; // 8,192 B (fits <= 10,304 B for BOTH GU and Down with per-block staging!)
};
__device__ __forceinline__ void load_lut(IqLutLds& lut, uint32_t tid) {
    for (uint32_t i = tid; i < 1024u; i += 256u) lut.grid[i] = iqt::iq2s_grid[i];
}
#endif

// Decoded 8-weight group reused across all m_rows in [1..6]!
struct Decoded8 {
    uint32_t w_lo;
    uint32_t w_hi;
    float    scale;
    float    delta; // +-0.125f for IQ1_S/IQ1_M, 0.0f for IQ2_*
};

__device__ __forceinline__ Decoded8 decode_blk8(GBytePtr __restrict__ blk,
                                                const IqLutLds& lut,
                                                uint32_t t, uint32_t ib, uint32_t l) {
    Decoded8 o;
#if VJ_IQ_TYPE == 19
    const float d = ld_f16(blk);
    const uint32_t qsb = blk[2u + t];
    const uint32_t qhb = ld_u16(blk + 34u + (ib << 1));
    const uint32_t idx = qsb | (((qhb >> (l + (l << 1))) & 7u) << 8);
    const uint32_t g16 = lut.grid_u16[idx];
    o.w_lo = lut.u8_to_i8x4[g16 & 0xFFu];
    o.w_hi = lut.u8_to_i8x4[g16 >> 8];
    o.scale = d * static_cast<float>((((qhb >> 12) & 7u) << 1) | 1u);
    o.delta = (qhb & 0x8000u) ? -0.125f : 0.125f;
#elif VJ_IQ_TYPE == 29
    const uint32_t qsb = blk[t];
    const uint32_t qh_byte = blk[32u + (ib << 1) + (l >> 1)];
    const uint32_t nib = (l & 1u) ? (qh_byte >> 4) : (qh_byte & 0xFu);
    const uint32_t idx = qsb | ((nib & 7u) << 8);
    const uint32_t sw0 = ld_u32(blk + 48u);
    const uint32_t sw1 = ld_u32(blk + 52u);
    const uint16_t d16 = static_cast<uint16_t>(
        ((sw0 >> 12) & 0x000Fu) | ((sw0 >> 24) & 0x00F0u) |
        ((sw1 >> 4) & 0x0F00u) | ((sw1 >> 16) & 0xF000u));
    const float d = static_cast<float>(__builtin_bit_cast(_Float16, d16));
    const uint32_t sc_pair = (ib & 4u) ? sw1 : sw0;
    const uint32_t sc_word = (ib & 2u) ? (sc_pair >> 16) : sc_pair;
    const uint32_t sh = ((ib & 1u) ? 6u : 0u) + ((l & 2u) ? 3u : 0u);
    const uint32_t g16 = lut.grid_u16[idx];
    o.w_lo = lut.u8_to_i8x4[g16 & 0xFFu];
    o.w_hi = lut.u8_to_i8x4[g16 >> 8];
    o.scale = d * static_cast<float>((((sc_word >> sh) & 7u) << 1) | 1u);
    o.delta = (nib & 8u) ? -0.125f : 0.125f;
#elif VJ_IQ_TYPE == 16
    const float d = ld_f16(blk);
    const uint32_t idx = blk[2u + (ib << 3) + l];
    const uint32_t aux1 = ld_u32(blk + 6u + (ib << 3));
    const uint32_t signs = ksigns7((aux1 >> ((l << 3) - l)) & 127u);
    const uint64_t g = lut.grid[idx];
    o.w_lo = apply_signs(static_cast<uint32_t>(g), byte_mask4(signs & 15u));
    o.w_hi = apply_signs(static_cast<uint32_t>(g >> 32), byte_mask4(signs >> 4));
    o.scale = d * fmaf(static_cast<float>(aux1 >> 28), 0.25f, 0.125f);
    o.delta = 0.0f;
#elif VJ_IQ_TYPE == 17
    const float d = ld_f16(blk);
    const uint32_t q16 = ld_u16(blk + 2u + (t << 1));
    const uint32_t signs = ksigns7(q16 >> 9);
    const uint32_t sc = blk[66u + ib];
    const uint32_t s4 = (l & 2u) ? (sc >> 4) : (sc & 0xFu);
    const uint64_t g = lut.grid[q16 & 511u];
    o.w_lo = apply_signs(static_cast<uint32_t>(g), byte_mask4(signs & 15u));
    o.w_hi = apply_signs(static_cast<uint32_t>(g >> 32), byte_mask4(signs >> 4));
    o.scale = d * fmaf(static_cast<float>(s4), 0.25f, 0.125f);
    o.delta = 0.0f;
#elif VJ_IQ_TYPE == 22
    const float d = ld_f16(blk);
    const uint32_t qsb = blk[2u + t];
    const uint32_t signs = blk[34u + t];
    const uint32_t qhb = blk[66u + ib];
    const uint32_t idx = qsb | (((qhb >> (l << 1)) & 3u) << 8);
    const uint32_t sc = blk[74u + ib];
    const uint32_t s4 = (l & 2u) ? (sc >> 4) : (sc & 0xFu);
    const uint64_t g = lut.grid[idx];
    o.w_lo = apply_signs(static_cast<uint32_t>(g), byte_mask4(signs & 15u));
    o.w_hi = apply_signs(static_cast<uint32_t>(g >> 32), byte_mask4(signs >> 4));
    o.scale = d * fmaf(static_cast<float>(s4), 0.25f, 0.125f);
    o.delta = 0.0f;
#endif
    return o;
}

// Per-superblock activation staging buffer in LDS (2,112 B total for up to 6 rows).
struct ActBlockLds {
    uint32_t q[kMaxBatchM][64];    // 6 * 256 B = 1,536 B
    float    s[kMaxBatchM][8];     // 6 *  32 B =   192 B
    int16_t  sum8[kMaxBatchM][32]; // 6 *  64 B =   384 B
};

__device__ __forceinline__ void stage_act_block(ActBlockLds& dst,
                                                uint64_t xq_base, uint64_t xs_base, uint64_t xsum_base,
                                                uint32_t q_stride_bytes, uint32_t s_stride, uint32_t sum_stride,
                                                const uint32_t act_rows[kMaxBatchM], uint32_t m_rows,
                                                uint32_t b, uint32_t tid) {
    // 256 threads load up to 6 rows x 64 u32 words = 384 words cleanly in 2 iterations.
    const uint32_t m_q0 = tid >> 6;          // 0..3
    const uint32_t w_q0 = tid & 63u;         // 0..63
    if (m_q0 < m_rows) {
        const auto* p = as_global<const uint32_t>(
            xq_base + static_cast<uint64_t>(act_rows[m_q0]) * q_stride_bytes);
        dst.q[m_q0][w_q0] = p[(b << 6) | w_q0];
    }
    if (tid < 128u) {
        const uint32_t m_q1 = 4u + (tid >> 6); // 4..5
        const uint32_t w_q1 = tid & 63u;
        if (m_q1 < m_rows) {
            const auto* p = as_global<const uint32_t>(
                xq_base + static_cast<uint64_t>(act_rows[m_q1]) * q_stride_bytes);
            dst.q[m_q1][w_q1] = p[(b << 6) | w_q1];
        }
    }
    if (tid < 48u) {
        const uint32_t ms = tid >> 3; // 0..5
        const uint32_t is = tid & 7u; // 0..7
        if (ms < m_rows) {
            const auto* p = as_global<const float>(xs_base) + static_cast<uint64_t>(act_rows[ms]) * s_stride;
            dst.s[ms][is] = p[(b << 3) | is];
        }
    }
    if (tid < 192u) {
        const uint32_t m8 = tid >> 5;  // 0..5
        const uint32_t i8 = tid & 31u; // 0..31
        if (m8 < m_rows) {
            const auto* p = as_global<const int16_t>(xsum_base) + static_cast<uint64_t>(act_rows[m8]) * sum_stride;
            dst.sum8[m8][i8] = p[(b << 5) | i8];
        }
    }
}

__device__ __forceinline__ float dot_reused(const Decoded8& w, const ActBlockLds& act,
                                            uint32_t m, uint32_t t, uint32_t ib, float acc) {
    const uint32_t x_lo = act.q[m][t << 1];
    const uint32_t x_hi = act.q[m][(t << 1) | 1u];
    int32_t dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w.w_lo), static_cast<int32_t>(x_lo), 0, false);
    dot = __builtin_amdgcn_sdot4(static_cast<int32_t>(w.w_hi), static_cast<int32_t>(x_hi), dot, false);
    const float xs = act.s[m][ib];
#if VJ_IQ_TYPE == 19 || VJ_IQ_TYPE == 29
    const float s8 = static_cast<float>(act.sum8[m][t]);
    return fmaf(w.scale * xs, fmaf(w.delta, s8, static_cast<float>(dot)), acc);
#else
    return fmaf(w.scale * xs, static_cast<float>(dot), acc);
#endif
}

} // namespace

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
// M=2..6 Batched Gate + Up + Clamped SwiGLU (reuses weights across m_rows in 1..6).
// Keeps VGPRs <= 48 (5 WGs/CU = 20 waves/CU) and LDS <= 10,304 B (< 10,922 B) for all 5 IQ types!
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 5)
void VJ_IQ_CAT(vj_ds41_iq1m_gu_batch_, VJ_IQ_SFX)(IqGuBatchArgs a) {
    if (a.abi != kAbiMagic) return;
    const uint32_t task_id = blockIdx.y;
    if (task_id >= a.n_tasks) return;

    const auto* tasks = as_global<const IqBatchTask>(a.tasks_ptr);
    const uint32_t sd_inter = tasks[task_id].inter;
    const uint32_t m_rows = tasks[task_id].m_rows;
    const uint32_t row_base = blockIdx.x << 3;
    if (row_base >= sd_inter || m_rows == 0u || m_rows > kMaxBatchM) return;

    const uint64_t sd_gate_ptr = tasks[task_id].gate_ptr;
    const uint64_t sd_up_ptr = tasks[task_id].up_ptr;
    uint32_t act_rows[kMaxBatchM];
    uint32_t out_rows[kMaxBatchM];
    #pragma unroll
    for (uint32_t m = 0u; m < kMaxBatchM; ++m) {
        act_rows[m] = tasks[task_id].act_row[m];
        out_rows[m] = tasks[task_id].out_row[m];
    }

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
    __shared__ ActBlockLds s_act;
    load_lut(s_lut, tid);
    __syncthreads();

    const uint32_t nblk = a.hidden >> 8;
    const uint32_t row_bytes = nblk * kBlkBytes;
    const uint64_t wave_off = static_cast<uint64_t>(row_w0) * row_bytes;
    GBytePtr __restrict__ gp_base = as_global<const uint8_t>(sd_gate_ptr + wave_off);
    GBytePtr __restrict__ up_base = as_global<const uint8_t>(sd_up_ptr + wave_off);

    float acc_g[kMaxBatchM] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float acc_u[kMaxBatchM] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t blk_off = half_w ? row_bytes : 0u;

    #pragma nounroll
    for (uint32_t b = 0u; b < nblk; ++b) {
        stage_act_block(s_act, a.x_q, a.x_s, a.x_sum8,
                        a.q_stride_bytes, a.s_stride_elems, a.sum8_stride_elems,
                        act_rows, m_rows, b, tid);
        __syncthreads();

        if (row < sd_inter) {
            const Decoded8 wg = decode_blk8(gp_base + blk_off, s_lut, t, ib, l);
            #pragma unroll
            for (uint32_t m = 0u; m < kMaxBatchM; ++m) {
                if (m < m_rows) acc_g[m] = dot_reused(wg, s_act, m, t, ib, acc_g[m]);
            }
            __builtin_amdgcn_sched_barrier(0);
            const Decoded8 wu = decode_blk8(up_base + blk_off, s_lut, t, ib, l);
            #pragma unroll
            for (uint32_t m = 0u; m < kMaxBatchM; ++m) {
                if (m < m_rows) acc_u[m] = dot_reused(wu, s_act, m, t, ib, acc_u[m]);
            }
            blk_off += kBlkBytes;
        }
        __syncthreads();
    }

    if (row < sd_inter) {
        #pragma unroll
        for (uint32_t m = 0u; m < kMaxBatchM; ++m) {
            if (m < m_rows) {
                const float g = sum32(acc_g[m]);
                const float u = sum32(acc_u[m]);
                if (t == 0u) {
                    auto* __restrict__ out = as_global<float>(a.ea_out) +
                                             static_cast<uint64_t>(out_rows[m]) * a.ea_stride_elems;
                    out[row] = clamped_swiglu(g, u, a.clamp);
                }
            }
        }
    }
}

#else
// =================================================================================================
// M=2..6 Batched Weighted Down (reuses down weights across m_rows in 1..6, zero atomics).
// Keeps VGPRs <= 40 (6 WGs/CU = 24 waves/CU) and LDS <= 10,304 B for all 5 IQ types!
// =================================================================================================
extern "C" __global__ __launch_bounds__(256, 6)
void VJ_IQ_CAT(vj_ds41_iq1m_down_batch_, VJ_IQ_SFX)(IqDownBatchArgs a) {
    if (a.abi != kAbiMagic) return;
    const uint32_t task_id = blockIdx.y;
    if (task_id >= a.n_tasks) return;

    const auto* tasks = as_global<const IqBatchTask>(a.tasks_ptr);
    const uint32_t sd_inter = tasks[task_id].inter;
    const uint32_t m_rows = tasks[task_id].m_rows;
    const uint32_t row_base = blockIdx.x << 3;
    if (row_base >= a.hidden || m_rows == 0u || m_rows > kMaxBatchM) return;

    const uint64_t sd_down_ptr = tasks[task_id].down_ptr;
    uint32_t act_rows[kMaxBatchM];
    uint32_t out_rows[kMaxBatchM];
    float weights[kMaxBatchM];
    #pragma unroll
    for (uint32_t m = 0u; m < kMaxBatchM; ++m) {
        act_rows[m] = tasks[task_id].act_row[m];
        out_rows[m] = tasks[task_id].out_row[m];
        weights[m] = tasks[task_id].weight[m];
    }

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
    __shared__ ActBlockLds s_act;
    load_lut(s_lut, tid);
    __syncthreads();

    const uint32_t nblk = sd_inter >> 8; // 2, 3, or 4
    const uint32_t row_bytes = nblk * kBlkBytes;
    const uint64_t wave_off = static_cast<uint64_t>(row_w0) * row_bytes;
    GBytePtr __restrict__ dp_base = as_global<const uint8_t>(sd_down_ptr + wave_off);

    float acc[kMaxBatchM] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    uint32_t blk_off = half_w ? row_bytes : 0u;

    #pragma nounroll
    for (uint32_t b = 0u; b < nblk; ++b) {
        stage_act_block(s_act, a.ea_q, a.ea_s, a.ea_sum8,
                        a.q_stride_bytes, a.s_stride_elems, a.sum8_stride_elems,
                        act_rows, m_rows, b, tid);
        __syncthreads();

        if (row < a.hidden) {
            const Decoded8 wd = decode_blk8(dp_base + blk_off, s_lut, t, ib, l);
            #pragma unroll
            for (uint32_t m = 0u; m < kMaxBatchM; ++m) {
                if (m < m_rows) acc[m] = dot_reused(wd, s_act, m, t, ib, acc[m]);
            }
            blk_off += kBlkBytes;
        }
        __syncthreads();
    }

    if (row < a.hidden) {
        #pragma unroll
        for (uint32_t m = 0u; m < kMaxBatchM; ++m) {
            if (m < m_rows) {
                const float v = sum32(acc[m]);
                if (t == 0u) {
                    auto* __restrict__ out = as_global<float>(a.ed_out) +
                                             static_cast<uint64_t>(out_rows[m]) * a.hidden;
                    out[row] = weights[m] * v;
                }
            }
        }
    }
}
#endif
