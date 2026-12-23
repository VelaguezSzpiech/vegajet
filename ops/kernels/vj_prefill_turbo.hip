// SPDX-License-Identifier: AGPL-3.0-only
// W76 DS41 prefill turbo kernels (gfx906, wave64). Prefill-only: nothing here is reachable from the M = 1 decode
// spine. Every entry is a drop-in for an existing kernel with the SAME explicit kernarg ABI and the SAME per-output
// floating-point operation order, so outputs are bit-identical to the kernel it replaces (CPU-emulated in
// tests/test_w76_prefill_turbo_cpu.cpp against the verbatim original bodies).
//
//   vj_prefill_q4_rt        : replaces vj_vm_gemm_q4_kernel (W4A4 VJ_Q4_DOT8, Sub4Activation) for M >= 16.
//                             Old: 8 rows x 4 tokens per WG, row-block = fastest grid axis -> at M = 256 every weight
//                             byte is fetched M/4 = 64 times and the 7.9 MB/rank wq_b / wo_b planes (> 4 MB L2) are
//                             re-streamed from HBM 64x per layer (~1 GB/layer/rank).
//                             New: each 32-lane half-wave owns 4 rows x 4 tokens (16 fp32 accumulators), WG = 8 rows x
//                             16 tokens, token tile = fastest grid axis (x) so consecutive WGs reuse the same weight
//                             rows from L2. Per (row, token): lane s still accumulates blocks b = s, s+32, ... in
//                             increasing order with the identical fmaf(float(dot8 chain), ws * xd, acc) and the
//                             identical xor-16/8/4/2/1 pairwise tree (transpose-butterfly: IEEE add is commutative, so
//                             the lane that ends with a value holds exactly lane 0's bits of the original warp32_sum).
//                             Grid: x = ceil(M / 16), y = ceil(rows / 8), block 256.
//
//   vj_ds41_idx_qi8_m       : exact int8 re-encoding of the indexer query rows (FP4-grid values with power-of-two
//                             block scales -> int8 codes in [-12, 12] + one exponent per 32-dim block). Lossless.
//   vj_ds41_idx_score_i8_m  : replaces vj_ds41_idx_score_m (one WG per (query, position), fp32 GEMV that re-reads the
//                             16 KiB query per position and launches ctx-capacity WGs per row). New: WG = 32 queries x
//                             64 positions, int8 v_dot4 per 32-dim block, exact power-of-two block scaling, then the
//                             original's per-head ReLU * weight and the sequential head sum (h = 0..31) and 1/64
//                             factor. Bit-identical whenever the original fp32 dot is exact (always for FP4-grid data
//                             whose per-row block-exponent spread is <= 11 binades, see REPORT.md); positions past a
//                             query's visible length are never written (same as the original).
//
// Hard gfx906 gates: <= 64 VGPR, 0 scratch, 0 FLAT, lds_dword == 0, wave64.
#ifndef VJT_CPU_EMU
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif
#include <stdint.h>

namespace vjturbo {
#ifdef VJT_CPU_EMU
using ::vjt_emu::dot8;
using ::vjt_emu::dot4;
using ::vjt_emu::f16;
using ::vjt_emu::srd_t;
using ::vjt_emu::srd;
using ::vjt_emu::ld128;
using ::vjt_emu::ld32;
using ::vjt_emu::ld16;
template <int K> inline float xswz(float v) { return ::vjt_emu::swizzle_xor(v, K); }
#define VJT_DEV inline
#else
__device__ __forceinline__ int32_t dot8(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot8(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ int32_t dot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}
__device__ __forceinline__ float f16(uint16_t x) { return __half2float(__ushort_as_half(x)); }
// ds_swizzle bit mode: and_mask 0x1F, or_mask 0, xor_mask K -> lane ^ K inside each 32-lane group.
template <int K>
__device__ __forceinline__ float xswz(float v) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x1F | (K << 10)));
}
// Untyped MUBUF SRD (raw, stride 0) over a wave-uniform base; 32-bit voffset + uniform soffset keeps one VGPR
// per address stream. Normal cache policy (aux 0) so weight rows are reused from L2 by the next token-tile WGs.
typedef __amdgpu_buffer_rsrc_t srd_t;
__device__ __forceinline__ srd_t srd(const void* p) {
    const uint64_t va = reinterpret_cast<uint64_t>(p);
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>((static_cast<uint64_t>(hi) << 32) | lo),
                                             static_cast<short>(0), 0x7FFFFFFF, 0x00027000);
}
__device__ __forceinline__ uint4 ld128(srd_t r, uint32_t voff, uint32_t soff) {
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, voff, soff, 0));
}
__device__ __forceinline__ uint32_t ld32(srd_t r, uint32_t voff, uint32_t soff) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, voff, soff, 0);
}
__device__ __forceinline__ uint32_t ld16(srd_t r, uint32_t voff, uint32_t soff) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, voff, soff, 0);
}
#define VJT_DEV __device__ __forceinline__
#endif

// keep/send split of one butterfly level: lanes with the selector bit set keep the upper half.
template <int K, int N>
VJT_DEV void bfly(const float* in, float* out, bool hi) {
#pragma unroll
    for (int j = 0; j < N; ++j) {
        const float keep = hi ? in[N + j] : in[j];
        const float send = hi ? in[j] : in[N + j];
        out[j] = keep + xswz<K>(send);
    }
}
}  // namespace vjturbo

#ifdef VJT_CPU_EMU
#define VJT_KERNEL(name, threads, occ) void name
#define VJT_KERNEL_V64(name, threads, occ) void name
#else
#define VJT_KERNEL(name, threads, occ) extern "C" __global__ __launch_bounds__(threads, occ) void name
#define VJT_KERNEL_V64(name, threads, occ) \
    extern "C" __global__ __launch_bounds__(threads, occ) __attribute__((amdgpu_num_vgpr(64))) void name
#endif

// -------------------------------------------------------------------------------------------------------------------
// 1. vj_prefill_q4_rt — explicit args identical to vj_vm_gemm_q4_kernel (56 B).
// -------------------------------------------------------------------------------------------------------------------
VJT_KERNEL(vj_prefill_q4_rt, 256, 4)(const uint32_t* __restrict__ w,
                                     const uint16_t* __restrict__ wd,
                                     const uint32_t* __restrict__ x,
                                     const float* __restrict__ xd,
                                     float* __restrict__ y,
                                     uint32_t rows,
                                     uint32_t cols,
                                     uint32_t M,
                                     uint32_t xd_mul) {
    using namespace vjturbo;
    const uint32_t tid = threadIdx.x;
    const uint32_t s = tid & 31u;
    const uint32_t hw = tid >> 5;
    const uint32_t r0 = blockIdx.y * 8u + (hw & 1u) * 4u;
    const uint32_t m0 = blockIdx.x * 16u + (hw >> 1) * 4u;
    // The host selects this entry only for rows % 8 == 0 (every DS41 trunk Q4 plane); a tail would need per-row
    // clamping. Half-wave uniform exits only (no barriers; ds_swizzle groups are 32 lanes).
    if (cols == 0u || (rows & 7u) != 0u || r0 >= rows || m0 >= M) return;

    const uint32_t nb = (cols + 31u) >> 5;
    const uint32_t wrow = (cols + 7u) >> 3;      // dwords per weight row
    const uint32_t xstride = nb * 4u;            // dwords per activation row
    const uint32_t xdstride = nb * xd_mul;       // floats per activation scale row
    const uint32_t nm = (M - m0 < 4u) ? (M - m0) : 4u;
    const srd_t rw = srd(w), rwd = srd(wd), rx = srd(x), rxd = srd(xd);
    // Byte offsets: row/token 0 of this half-wave in the VGPR, the +r / +t steps as uniform SGPR soffsets.
    uint32_t ow = (r0 * wrow + s * 4u) * 4u;
    uint32_t owd = (r0 * nb + s) * 2u;
    uint32_t ox = (m0 * xstride + s * 4u) * 4u;
    uint32_t oxd = (m0 * xdstride + s * xd_mul) * 4u;

    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    for (uint32_t b = s; b < nb; b += 32u) {
        uint4 wv[4];
        float ws[4];
#pragma unroll
        for (uint32_t r = 0; r < 4u; ++r) {
            wv[r] = ld128(rw, ow, r * wrow * 4u);
            ws[r] = f16(static_cast<uint16_t>(ld16(rwd, owd, r * nb * 2u)));
        }
#pragma unroll
        for (uint32_t t = 0; t < 4u; ++t) {
            if (t < nm) {
                const uint4 xv = ld128(rx, ox, t * xstride * 4u);
                const float xs = __uint_as_float(ld32(rxd, oxd, t * xdstride * 4u));
#pragma unroll
                for (uint32_t r = 0; r < 4u; ++r) {
                    int32_t d = dot8(wv[r].x, xv.x, 0);
                    d = dot8(wv[r].y, xv.y, d);
                    d = dot8(wv[r].z, xv.z, d);
                    d = dot8(wv[r].w, xv.w, d);
                    acc[r * 4u + t] = fmaf(static_cast<float>(d), ws[r] * xs, acc[r * 4u + t]);
                }
            }
        }
        ow += 512u;                 // 32 blocks x 16 B
        owd += 64u;                 // 32 blocks x 2 B
        ox += 512u;
        oxd += 128u * xd_mul;       // 32 blocks x xd_mul x 4 B
    }

    // Transpose-butterfly of the 16 (row, token) partials over the 32 lanes, same xor order as warp32_sum.
    float v8[8], v4[4], v2[2], v1[1];
    bfly<16, 8>(acc, v8, (s & 16u) != 0u);
    bfly<8, 4>(v8, v4, (s & 8u) != 0u);
    bfly<4, 2>(v4, v2, (s & 4u) != 0u);
    bfly<2, 1>(v2, v1, (s & 2u) != 0u);
    const float v = v1[0] + xswz<1>(v1[0]);
    if ((s & 1u) == 0u) {
        const uint32_t idx = s >> 1, r = idx >> 2, t = idx & 3u;
        if (t < nm) y[static_cast<uint64_t>(m0 + t) * rows + r0 + r] = v;
    }
}

// -------------------------------------------------------------------------------------------------------------------
// 2. vj_ds41_idx_score_i8_m — explicit arg is vjidx::Args (104 B, ops/kernels/vj_ds41_verify_idx.hpp) with
//    param[1] = heads (must be 32), param[2] = dim (must be 128), param[3] = M (rows of this pass; the original
//    kernel ignores param[3]). Grid: x = ceil(visible_max / 128), y = ceil(M / 16), block 256.
//
//    Tile = 16 queries x 128 positions. Thread (qg = tid / 32, tg = tid % 32) owns queries {2qg, 2qg+1} and
//    positions {tg + 32i}. Every 128-dim row (one key, or one (query, head)) is re-encoded losslessly as int8 codes
//    c with v == c * 2^E_b per 32-dim block b (E_b = floor(log2 amax_b) - 3, |c| <= 15) and checked exactly.
//    Fast path per (query, key, head): T = sum_b (sum_32 c_q c_k) << (E_qb - Eq_min + E_kb - Ek_min) in int32 and
//    D = float(T) * 2^(Eq_min + Ek_min). With row spreads sq + sk <= 9, |T| < 2^24, so D is the exact dot; the
//    original's fp32 partial sums are then exact as well (each is bounded by the same |T| * ulp), so both equal
//    the exact value bit-for-bit. Otherwise (off-grid value, |E| > 40, spread > 9) the thread recomputes its pairs
//    of that head in the original order: 8 sequential fma chains d = l + 8k, then ((p0+p1)+(p2+p3))+((p4+p5)+(p6+p7)).
//    Then per head exactly as the original: p = relu(D) * iw[h] (rounded), s += p for h = 0..31, score = s * factor.
// -------------------------------------------------------------------------------------------------------------------
namespace vjturbo {
struct IdxArgs {  // byte-identical to vjidx::Args
    uint64_t base[5], stride[5];
    uint32_t param[4], pos0, ratio;
};
static_assert(sizeof(IdxArgs) == 104, "vjidx::Args ABI");
constexpr uint32_t kIdxQ = 16u, kIdxT = 128u, kIdxPitch = 33u, kIdxHeads = 32u, kIdxDim = 128u;
constexpr int kIdxEmax = 40;
constexpr uint32_t kIdxBad = 0x80000000u;

template <int K>
VJT_DEV int32_t xswzi(int32_t v) { return __float_as_int(xswz<K>(__int_as_float(v))); }

// One 128-dim row is held by 32 lanes x 4 floats (lanes 8b..8b+7 = block b). Returns this lane's packed codes and
// (row-uniform) the packed per-block shifts E_b - Emin (8 bit each, 0 for an all-zero block) and an info word:
//   bit 31 = not exactly representable / out of range, bits 0..7 = spread, bits 8..15 = Emin + 128.
VJT_DEV uint32_t idx_row_cvt(float4 v, uint32_t lane32, uint32_t& exps, uint32_t& info) {
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    am = fmaxf(am, xswz<1>(am));
    am = fmaxf(am, xswz<2>(am));
    am = fmaxf(am, xswz<4>(am));
    const uint32_t eb = (__float_as_uint(am) >> 23) & 0xffu;
    const bool zero = !(am > 0.0f);  // NaN-only blocks are caught by the exactness test below
    int32_t E = int32_t(eb) - 127 - 3;
    int32_t bad = 0;
    if (!zero && (eb == 0u || eb == 255u || E < -kIdxEmax || E > kIdxEmax)) bad = 1;
    if (zero || bad) E = 0;
    const float inv = __int_as_float((127 - E) << 23);  // exact 2^-E
    const float vv[4] = {v.x, v.y, v.z, v.w};
    uint32_t codes = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float m = vv[i] * inv;
        const float c = rintf(m);
        if (!(c == m) || fabsf(c) > 15.0f) bad = 1;  // NaN / off-grid / overflow
        codes |= (static_cast<uint32_t>(static_cast<int32_t>(c)) & 0xffu) << (8 * i);
    }
    // row reductions (32 lanes): exactness, exponent range over non-zero blocks, packed exponents
    bad |= xswzi<1>(bad); bad |= xswzi<2>(bad); bad |= xswzi<4>(bad); bad |= xswzi<8>(bad); bad |= xswzi<16>(bad);
    int32_t emin = zero ? 1000 : E, emax = zero ? -1000 : E;
    emin = min(emin, xswzi<8>(emin)); emin = min(emin, xswzi<16>(emin));
    emax = max(emax, xswzi<8>(emax)); emax = max(emax, xswzi<16>(emax));
    int32_t pk = static_cast<int32_t>((static_cast<uint32_t>(zero ? -128 : E) & 0xffu) << (8u * (lane32 >> 3)));
    pk |= xswzi<8>(pk); pk |= xswzi<16>(pk);
    if (emin > emax) { emin = 0; emax = 0; }  // all-zero row
    // per-block left shift relative to the row minimum (zero blocks: 0, their codes are zero)
    const uint32_t mysh = zero ? 0u : static_cast<uint32_t>(E - emin);
    int32_t sk = static_cast<int32_t>((mysh & 0xffu) << (8u * (lane32 >> 3)));
    sk |= xswzi<8>(sk); sk |= xswzi<16>(sk);
    (void)pk;
    exps = static_cast<uint32_t>(sk);
    info = bad ? kIdxBad : (static_cast<uint32_t>(emax - emin) | (static_cast<uint32_t>(emin + 128) << 8));
    return bad ? 0u : codes;
}
#ifdef VJT_CPU_EMU
inline void sched_fence() {}
#else
__device__ __forceinline__ void sched_fence() { __builtin_amdgcn_sched_barrier(0); }
#endif
VJT_DEV float idx_pow2(int32_t e) { return __int_as_float((e + 127) << 23); }

#ifdef VJT_CPU_EMU
typedef const float gcf32;
typedef float gf32;
inline float fmul_rn(float a, float b) { return a * b; }
inline float fadd_rn(float a, float b) { return a + b; }
inline float4 ldf4(const float* p) { float4 v; std::memcpy(&v, p, 16); return v; }
#else
typedef __attribute__((address_space(1))) const float gcf32;
typedef __attribute__((address_space(1))) float gf32;
typedef __attribute__((address_space(1))) const float4 gcf32x4;
__device__ __forceinline__ float fmul_rn(float a, float b) { return __fmul_rn(a, b); }
__device__ __forceinline__ float fadd_rn(float a, float b) { return __fadd_rn(a, b); }
__device__ __forceinline__ float4 ldf4(gcf32* p) { return *reinterpret_cast<gcf32x4*>(p); }
#endif
template <class T>
VJT_DEV T* gptr(uint64_t va) { return reinterpret_cast<T*>(static_cast<uintptr_t>(va)); }
}  // namespace vjturbo

VJT_KERNEL(vj_ds41_idx_score_i8_m, 256, 4)(vjturbo::IdxArgs a) {
    using namespace vjturbo;
    const uint32_t tid = threadIdx.x, lane32 = tid & 31u, wrow = tid >> 5;
    const uint32_t M = a.param[3];
    if (a.param[1] != kIdxHeads || a.param[2] != kIdxDim || M == 0u || a.ratio == 0u) return;
    const uint32_t m0 = blockIdx.y * kIdxQ, t0 = blockIdx.x * kIdxT;
    if (m0 >= M) return;
    const uint32_t mtop = (m0 + kIdxQ < M ? m0 + kIdxQ : M) - 1u;
    const uint32_t vis_hi = (a.pos0 + mtop + 1u) / a.ratio;  // visible() is monotone in m
    if (t0 >= vis_hi) return;                                // WG-uniform: nothing visible in this tile

    __shared__ uint32_t kc[kIdxT * kIdxPitch];
    __shared__ uint32_t kex[kIdxT], kinf[kIdxT];
    __shared__ uint32_t qc[2][kIdxQ * 32u];
    __shared__ uint32_t qex[2][kIdxQ], qinf[2][kIdxQ];
    __shared__ float dsl[8u * 256u];  // slow-path hand-off, one private column per thread

    gcf32* ikey = gptr<gcf32>(a.base[1]);
    // ---- stage the key tile once (rows past the tile's visible range are encoded as zero rows) ----
#pragma unroll 2
    for (uint32_t p = 0; p < kIdxT / 8u; ++p) {
        const uint32_t row = p * 8u + wrow, t = t0 + row;
        float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
        if (t < vis_hi) v = ldf4(ikey + static_cast<size_t>(t) * kIdxDim + lane32 * 4u);
        uint32_t sh, inf;
        const uint32_t c = idx_row_cvt(v, lane32, sh, inf);
        kc[row * kIdxPitch + lane32] = c;
        if (lane32 == 0u) { kex[row] = sh; kinf[row] = inf; }
    }
    const uint32_t qg = wrow, tg = lane32;
    // per-thread score accumulators (head-sequential sum), pair k = j * 4 + i
    float sacc[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) sacc[k] = 0.0f;

#pragma unroll 1
    for (uint32_t h = 0; h < kIdxHeads; ++h) {
        const uint32_t hb = h & 1u;
        // ---- stage Q of head h for the 16 queries (double-buffered: one barrier per head) ----
#pragma unroll
        for (uint32_t p = 0; p < 2u; ++p) {
            const uint32_t q = p * 8u + wrow, m = m0 + q;
            float4 v = {0.0f, 0.0f, 0.0f, 0.0f};
            if (m < M) v = ldf4(gptr<gcf32>(a.base[0] + m * a.stride[0]) + h * kIdxDim + lane32 * 4u);
            uint32_t sh, inf;
            const uint32_t c = idx_row_cvt(v, lane32, sh, inf);
            qc[hb][q * 32u + lane32] = c;
            if (lane32 == 0u) { qex[hb][q] = sh; qinf[hb][q] = inf; }
        }
        __syncthreads();
        uint32_t bad = qinf[hb][2u * qg] | qinf[hb][2u * qg + 1u];
        uint32_t qspr = max(qinf[hb][2u * qg] & 0xffu, qinf[hb][2u * qg + 1u] & 0xffu), kspr = 0u;
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            bad |= kinf[tg + 32u * i];
            kspr = max(kspr, kinf[tg + 32u * i] & 0xffu);
        }
        float D[8];
        if ((bad & kIdxBad) == 0u && qspr + kspr <= 9u) {
#ifdef VJT_CPU_EMU
            ++::vjt_emu::g_idx_fast;
#endif
            int32_t T[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) T[k] = 0;
#pragma unroll 1
            for (uint32_t b = 0; b < 4u; ++b) {
                // Two halves of 4 code dwords: both queries' halves stay in registers, loop over the 4 key rows.
                int32_t I[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) I[k] = 0;
#pragma unroll
                for (uint32_t half = 0; half < 2u; ++half) {
                    const uint32_t col0 = 8u * b + 4u * half;
                    uint32_t qa[4], qb[4];
#pragma unroll
                    for (uint32_t c = 0; c < 4u; ++c) {
                        qa[c] = qc[hb][(2u * qg) * 32u + col0 + c];
                        qb[c] = qc[hb][(2u * qg + 1u) * 32u + col0 + c];
                    }
#pragma unroll
                    for (uint32_t i = 0; i < 4u; ++i) {
                        const uint32_t kbase = (tg + 32u * i) * kIdxPitch + col0;
#pragma unroll
                        for (uint32_t c = 0; c < 4u; ++c) {
                            const uint32_t kv = kc[kbase + c];
                            I[i] = dot4(qa[c], kv, I[i]);
                            I[4 + i] = dot4(qb[c], kv, I[4 + i]);
                        }
                        sched_fence();  // keep each key row's LDS reads local (register budget)
                    }
                }
                const uint32_t s8 = 8u * b;
                const uint32_t qs0 = (qex[hb][2u * qg] >> s8) & 0xffu, qs1 = (qex[hb][2u * qg + 1u] >> s8) & 0xffu;
#pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    const uint32_t ks = (kex[tg + 32u * i] >> s8) & 0xffu;
                    T[i] = static_cast<int32_t>(static_cast<uint32_t>(T[i]) + (static_cast<uint32_t>(I[i]) << (qs0 + ks)));
                    T[4 + i] = static_cast<int32_t>(static_cast<uint32_t>(T[4 + i]) + (static_cast<uint32_t>(I[4 + i]) << (qs1 + ks)));
                }
            }
#pragma unroll
            for (uint32_t j = 0; j < 2u; ++j) {
                const int32_t eq = static_cast<int32_t>((qinf[hb][2u * qg + j] >> 8) & 0xffu) - 128;
#pragma unroll
                for (uint32_t i = 0; i < 4u; ++i) {
                    const int32_t ek = static_cast<int32_t>((kinf[tg + 32u * i] >> 8) & 0xffu) - 128;
                    D[j * 4 + i] = static_cast<float>(T[j * 4 + i]) * idx_pow2(eq + ek);
                }
            }
        } else {
#ifdef VJT_CPU_EMU
            ++::vjt_emu::g_idx_slow;
#endif
            // Exact original order from the fp32 rows. Runtime pair loop (register budget); each thread hands its
            // eight results back through its private LDS column (no cross-thread sharing, no barrier needed).
#pragma unroll 1
            for (uint32_t k = 0; k < 8u; ++k) {
                const uint32_t mq = m0 + 2u * qg + (k >> 2), t = t0 + tg + 32u * (k & 3u);
                gcf32* qrow = gptr<gcf32>(a.base[0] + (mq < M ? mq : m0) * a.stride[0]) + h * kIdxDim;
                gcf32* krow = ikey + static_cast<size_t>(t < vis_hi ? t : t0) * kIdxDim;
                float pl[8];
#pragma unroll
                for (int l = 0; l < 8; ++l) pl[l] = 0.0f;
#pragma unroll 1
                for (uint32_t kk = 0; kk < 16u; ++kk) {
                    const float4 qa = ldf4(qrow + 8u * kk), qb = ldf4(qrow + 8u * kk + 4u);
                    const float4 ka = ldf4(krow + 8u * kk), kb = ldf4(krow + 8u * kk + 4u);
                    pl[0] = fmaf(qa.x, ka.x, pl[0]); pl[1] = fmaf(qa.y, ka.y, pl[1]);
                    pl[2] = fmaf(qa.z, ka.z, pl[2]); pl[3] = fmaf(qa.w, ka.w, pl[3]);
                    pl[4] = fmaf(qb.x, kb.x, pl[4]); pl[5] = fmaf(qb.y, kb.y, pl[5]);
                    pl[6] = fmaf(qb.z, kb.z, pl[6]); pl[7] = fmaf(qb.w, kb.w, pl[7]);
                }
                dsl[k * 256u + tid] = fadd_rn(fadd_rn(fadd_rn(pl[0], pl[1]), fadd_rn(pl[2], pl[3])),
                                              fadd_rn(fadd_rn(pl[4], pl[5]), fadd_rn(pl[6], pl[7])));
            }
#pragma unroll
            for (uint32_t k = 0; k < 8u; ++k) D[k] = dsl[k * 256u + tid];
        }
#pragma unroll
        for (uint32_t j = 0; j < 2u; ++j) {
            const uint32_t m = m0 + 2u * qg + j;
            const float wh = gptr<gcf32>(a.base[2] + (m < M ? m : m0) * a.stride[2])[h];
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) {
                const float d = D[j * 4 + i];
                sacc[j * 4 + i] = fadd_rn(sacc[j * 4 + i], fmul_rn(d > 0.0f ? d : 0.0f, wh));
            }
        }
    }
    const float factor = 1.0f / sqrtf(static_cast<float>(kIdxDim) * static_cast<float>(kIdxHeads));
#pragma unroll
    for (uint32_t j = 0; j < 2u; ++j) {
        const uint32_t m = m0 + 2u * qg + j;
        if (m >= M) continue;
        const uint32_t vis = (a.pos0 + m + 1u) / a.ratio;
        gf32* srow = gptr<gf32>(a.base[3] + m * a.stride[3]);
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t t = t0 + tg + 32u * i;
            if (t < vis) srow[t] = fmul_rn(sacc[j * 4 + i], factor);
        }
    }
}
