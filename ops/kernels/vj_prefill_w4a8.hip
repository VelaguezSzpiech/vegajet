// SPDX-License-Identifier: AGPL-3.0-only
// Double-buffered 64x128x64 LDS-tiled W4A8 prefill GEMM for gfx906 (v_dot4_i32_i8), lossless VJ_Q4_A8.
//
//   y[m][row] = sum_b  wd[row][b] * xd[m][b] * dp(row, m, b)  +  wm[row][b] * xs[m][b]
//   dp = exact INT32 dot of 32 u4 weights (0..15) with 32 INT8 activations of block b.
//
// Standalone prefill GEMM of the W4A8 lever: same kernargs and output layout as ornith_gemm_q4a8_tcc_kernel and
// the vj_prefill_gemm 64x128 kernel, but the LDS weight/activation tiles and their scale planes are double
// buffered, so one __syncthreads() per K-tile replaces the load -> sync -> MAC -> sync sequence: tile k+1 is
// already in flight in registers while tile k is consumed, and it is written into the LDS buffer nobody reads.
//
// Geometry: 64 weight rows x 128 tokens x K 64, 512 threads (4 waves/SIMD at 2 WGs/CU), 4x4 micro-tile.
// Thread mapping: tx = tid & 15 -> weight rows tx + 16*i (i < 4); ty = tid >> 4 -> tokens ty + 32*j (j < 4).
//   Weight LDS reads: 16 distinct rows per wave, row stride 68 B (= 17 dwords) -> 16 distinct banks.
//   Activation LDS reads: 4 distinct tokens per wave -> broadcast.
// LDS per WG: 2 x (64 x 68 B weights + 128 x 68 B activations + 64 x 2 float2 w-scales + 128 x 2 float2 x-scales)
//   = 2 x 16,128 B = 32,256 B -> two WGs exactly fill the 64 KiB LDS of a gfx906 CU.
// Global loads: plain cached buffer_load_dwordx4 / b64 / b32 with glc=0 slc=0 and LDS=0 (register target); the
// prefill weights are multi-hit, so the default L2 policy is the reuse policy. No direct-to-LDS wide load exists
// in this kernel (the vj_isa_scan gate reports lds_dword=0).
// LDS stores: ds_write_b32 x 8 dwords per 16-B chunk. A 16-B ds_write_b128 is not usable with the 68-B row stride
// that removes the bank conflicts: row r starts at 68*r bytes, 16-B aligned only for r % 4 == 0. The 4-dword
// stores keep the padded stride and the zero-conflict read pattern.
// Register budget: the K-tile stage holds only the 16-B activation chunk and (threads 0..127) the 16-B weight
// chunk; the dm word and the activation scale pair are loaded right where they are stored, after the MACs. The
// MAC loop keeps one weight dword and one activation dword live at a time. Measured: 63 VGPR, 0 B private.
//
// Accumulation order per output: blocks b = 0, 1, 2, ... in one accumulator, each block contributing exactly
//   acc = fmaf(wd * xd, (float)dp, fmaf(wm, xs, acc))
// (same integer dp and expression as the single-buffered kernel; float rounding, not bit-for-bit, vs the
// 32-lane + butterfly order of the tcc kernel). tests/test_prefill_w4a8.cpp replays this order on the CPU.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

namespace vegajet {
namespace pw4 {

__device__ __forceinline__ int32_t sdot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ float fp16_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

constexpr uint32_t RS_W = 68u;  // 64 INT8 + 4 B pad: 17 dwords -> 0 bank conflicts across tx = 0..15
constexpr uint32_t RS_X = 68u;  // 64 INT8 + 4 B pad: 17 dwords -> 0 bank conflicts across ty = 0..3
constexpr uint32_t NT = 512u;   // threads
constexpr uint32_t BN = 128u;   // token tile

struct Smem {
    uint32_t w[2][64u * (RS_W / 4u)];     // weights, INT8 0..15, row = weight row, 2 blocks per row
    uint32_t x[2][BN * (RS_X / 4u)];      // activations, row = token
    float2   wdm[2][64u * 2u];            // {wd, wm} per (row, block)
    float2   xds[2][BN * 2u];             // {xd, xs} per (token, block)
};

// One K-tile in flight: 16 B of activations per thread plus (threads 0..127) 16 B of packed weights.
struct Stage {
    uint4 xa;
    uint4 wq;
};

// Global addressing: one buffer resource (SGPRs) per stream and one 32-bit offset per stream and thread; the
// per-K-tile advance is a scalar soffset.
struct Rsrc {
    __amdgpu_buffer_rsrc_t x, w, d, s;
};
struct Offs {
    uint32_t va;    // activation chunk byte offset (soffset += 64 per K-tile)
    uint32_t vb;    // tid < 128: weight row-block byte offset (+= 32); else x_ds byte offset (+= 16)
    uint32_t vc;    // tid < 128: dm byte offset (+= 8)
};

__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_rsrc(const void* p) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), static_cast<short>(0), 0x7FFFFFFF, 0x00027000);
}

__device__ __forceinline__ Offs make_offs(uint32_t tid, uint32_t row0, uint32_t m0, uint32_t rows, uint32_t M,
                                          uint32_t cols, uint32_t nb, uint32_t stride) {
    Offs o;
    {
        const uint32_t t = tid >> 2, q = tid & 3u;
        const uint32_t m = min(m0 + t, M - 1u);                  // tail tokens re-read the last one (not stored)
        o.va = m * cols + q * 16u;
    }
    o.vb = 0u; o.vc = 0u;
    if (tid < 128u) {
        const uint32_t r = tid >> 1, b = tid & 1u;
        const uint32_t row = min(row0 + r, rows - 1u);           // tail rows re-read the last one (not stored)
        o.vb = row * stride + b * 16u;
        o.vc = (row * nb + b) * 4u;
    } else if (tid < 128u + 2u * BN) {
        const uint32_t u = tid - 128u;
        const uint32_t t = u >> 1, b = u & 1u;
        const uint32_t m = min(m0 + t, M - 1u);
        o.vb = (m * nb + b) * 8u;
    }
    return o;
}

__device__ __forceinline__ void load_stage(Stage& st, const Rsrc& rs, const Offs& o, uint32_t tid, uint32_t kt) {
    st.xa = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rs.x, o.va, kt * 64u, 0));
    if (tid < 128u)
        st.wq = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rs.w, o.vb, kt * 32u, 0));
}

// buf = the LDS buffer this tile is written to (0 or 1).
__device__ __forceinline__ void store_stage(const Stage& st, Smem& sm, const Rsrc& rs, const Offs& o,
                                            uint32_t tid, uint32_t buf, uint32_t kt) {
    {
        const uint32_t t = tid >> 2, q = tid & 3u;
        uint32_t* d = sm.x[buf] + t * (RS_X / 4u) + q * 4u;
        d[0] = st.xa.x; d[1] = st.xa.y; d[2] = st.xa.z; d[3] = st.xa.w;
    }
    if (tid < 128u) {
        const uint32_t r = tid >> 1, b = tid & 1u;
        // Low nibbles are elements 0..15 of the block, high nibbles 16..31 (VJ_Q4_A8 layout).
        uint32_t* d = sm.w[buf] + r * (RS_W / 4u) + b * 8u;
        d[0] = st.wq.x & 0x0F0F0F0Fu;         d[1] = st.wq.y & 0x0F0F0F0Fu;
        d[2] = st.wq.z & 0x0F0F0F0Fu;         d[3] = st.wq.w & 0x0F0F0F0Fu;
        d[4] = (st.wq.x >> 4) & 0x0F0F0F0Fu;  d[5] = (st.wq.y >> 4) & 0x0F0F0F0Fu;
        d[6] = (st.wq.z >> 4) & 0x0F0F0F0Fu;  d[7] = (st.wq.w >> 4) & 0x0F0F0F0Fu;
        const uint32_t dm = __builtin_amdgcn_raw_buffer_load_b32(rs.d, o.vc, kt * 8u, 0);
        sm.wdm[buf][r * 2u + b] = make_float2(fp16_to_f32(static_cast<uint16_t>(dm & 0xFFFFu)),
                                             fp16_to_f32(static_cast<uint16_t>(dm >> 16)));
    } else if (tid < 128u + 2u * BN) {
        const uint2 v = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(rs.s, o.vb, kt * 16u, 0));
        sm.xds[buf][tid - 128u] = make_float2(__uint_as_float(v.x), __uint_as_float(v.y));
    }
}

} // namespace pw4
} // namespace vegajet

// ============================================================================
// Kernargs (identical to ornith_gemm_q4a8_tcc_kernel):
//   w_qs, w_dm, x_q8, x_ds, y_out, rows, cols, M, row_stride_bytes      (cols % 64 == 0)
// Grid: x = ceil(rows/64) WGs, y = ceil(M/128); block 512.
// ============================================================================
extern "C" __global__ __launch_bounds__(512, 2)
void vj_prefill_w4a8_64x128_kernel(
    const uint8_t*  __restrict__ w_qs,
    const uint32_t* __restrict__ w_dm,
    const int8_t*   __restrict__ x_q8,
    const float2*   __restrict__ x_ds,
    float*          __restrict__ y_out,
    uint32_t rows,
    uint32_t cols,
    uint32_t M,
    uint32_t row_stride_bytes) {
    using namespace vegajet::pw4;
    __shared__ Smem sm;
    const uint32_t tid  = threadIdx.x;
    const uint32_t tx   = tid & 15u;
    const uint32_t ty   = tid >> 4;
    const uint32_t row0 = blockIdx.x * 64u;
    const uint32_t m0   = blockIdx.y * BN;
    if (row0 >= rows || m0 >= M) return;   // block-uniform
    const uint32_t nb   = cols >> 5;
    const uint32_t nkt  = cols >> 6;       // K-tiles of 2 blocks (cols % 64 == 0)

    float acc[4][4];
    #pragma unroll
    for (uint32_t i = 0u; i < 4u; ++i) {
        #pragma unroll
        for (uint32_t j = 0u; j < 4u; ++j) acc[i][j] = 0.0f;
    }

    Rsrc rs;
    rs.x = make_rsrc(x_q8); rs.w = make_rsrc(w_qs); rs.d = make_rsrc(w_dm); rs.s = make_rsrc(x_ds);
    const Offs p = make_offs(tid, row0, m0, rows, M, cols, nb, row_stride_bytes);
    Stage st;
    load_stage(st, rs, p, tid, 0u);
    store_stage(st, sm, rs, p, tid, 0u, 0u);
    __syncthreads();

    #pragma nounroll
    for (uint32_t kt = 0u; kt < nkt; ++kt) {
        const uint32_t cur = kt & 1u;
        if (kt + 1u < nkt) load_stage(st, rs, p, tid, kt + 1u);   // in flight during the MACs of tile kt
        #pragma nounroll
        for (uint32_t b = 0u; b < 2u; ++b) {
            int32_t dp[4][4];
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) dp[i][j] = 0;
            }
            #pragma nounroll
            for (uint32_t kk = 0u; kk < 8u; ++kk) {
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const uint32_t wv = sm.w[cur][(tx + 16u * i) * (RS_W / 4u) + b * 8u + kk];
                    #pragma unroll
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t xv = sm.x[cur][(ty + 32u * j) * (RS_X / 4u) + b * 8u + kk];
                        dp[i][j] = sdot4(wv, xv, dp[i][j]);
                    }
                }
            }
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                const float2 xds = sm.xds[cur][(ty + 32u * j) * 2u + b];
                #pragma unroll
                for (uint32_t i = 0u; i < 4u; ++i) {
                    const float2 wdm = sm.wdm[cur][(tx + 16u * i) * 2u + b];
                    acc[i][j] = fmaf(wdm.x * xds.x, static_cast<float>(dp[i][j]), fmaf(wdm.y, xds.y, acc[i][j]));
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        if (kt + 1u < nkt) store_stage(st, sm, rs, p, tid, cur ^ 1u, kt + 1u);
        __syncthreads();
    }

    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        const uint32_t m = m0 + ty + 32u * j;
        if (m < M) {
            #pragma unroll
            for (uint32_t i = 0u; i < 4u; ++i) {
                const uint32_t row = row0 + tx + 16u * i;
                if (row < rows) y_out[static_cast<uint64_t>(m) * rows + row] = acc[i][j];
            }
        }
    }
}
