// SPDX-License-Identifier: AGPL-3.0-only
// DS41 trunk GEMV design B: 2 rows per wave, two-deep MUBUF b128 weight streaming, 6-wave target.
//
// Covered DS41 trunk projections (all row-major, cols % 32 == 0, cols <= 8192):
//   wq_b  32768 x 1280  W4 (VJ_Q4_DOT8 weight image, W4A4 packed int4 activation)
//   wo_b   5120 x 8192  W4 (VJ_Q4_DOT8 weight image, W4A4 packed int4 activation)
//   wq_a   1280 x 5120  Q8 (VJ_Q8_DP4A weight image, int8 Q8 activation)
//   wkv     512 x 5120  Q8 (VJ_Q8_DP4A weight image, int8 Q8 activation)
//   head  43104 x 5120  W4 (VJ_Q4_DOT8 weight image; W4A8 with Q8 activation, or W4A4 if emitted int4)
//
// Layout geometry:
//   * Each 256-thread work-group is four wave64s. A wave owns two output rows (one half-wave = 32 lanes
//     per row), so one work-group owns eight rows per pass. `tid & 31` selects a 32-element block within
//     the row and `tid >> 5` (0..7) selects the row inside the work-group.
//   * Weight and scale planes are addressed with a 4-SGPR MUBUF SRD, a uniform 64-bit base and a 32-bit
//     per-lane byte offset. All weight/scale loads are __builtin_amdgcn_raw_buffer_load_b128/b16 with
//     aux = 3 (glc|slc, streaming) so a read-once row does not thrash L2 for the next row/op.
//   * Keep two blocks in flight. Prefetch the next block and scale before consuming the current
//     block (one b128 for W4, two for Q8). Each half-wave advances by 32 blocks.
//   * The activation vector is identical for every row, so each work-group stages it once into 10 KiB LDS:
//       - W4A4: packed signed int4 codes (one uint4 per 32 weights) + the first float of each float2 scale
//       - Q8:   two uint4 SoA halves per 32-weight block + one float scale per block
//       - W4A8: the same two Q8 halves, pre-permuted for the XOR-8 nibble dot, plus 8*sum(x) per block
//     LDS staging is plain ds_write/ds_read (no MUBUF->LDS dword loads). 10 KiB allows six work-groups per
//     CU alongside the <= 40 VGPR budget, i.e. the intended six waves per SIMD.
//   * Numerics: exact integer block dot (v_dot8_i32_i4 for int4 x int4, v_dot4_i32_i8 for Q8), followed
//     by one fp32 fmaf per 32-element block with fp16(weight_scale) * activation_scale. The half-wave
//     reduction is the ds_swizzle XOR 16/8/4/2/1 butterfly and lane 0 stores y[row]. This is the same
//     accumulation order as vj_vm_mla_block's dense GemvQ4Dot8 / GemvQ8Dp4a fast paths.
//
// ABI: one by-value TrunkGemvBArgs (64 B, alignas(16)) at kernarg offset 0. The host chooses
// grid.x = vj_ds41_trunk_gemv_b_grid(rows) work-groups of 256 threads.
//
// Offline CPU replay: build with -DVJ_DS41_TRUNK_GEMV_B_CPU_EMU and call
// vj_ds41_trunk_gemv_b_cpu(args, grid_wgs). It runs the same per-lane row kernel and the same butterfly
// reduction order as the device entry point (see tests/test_ds41_trunk_gemv_b_cpu.cpp).

#pragma once

#include <stdint.h>
#include <stddef.h>

#include "vj_ds41_dual_qkv_rms.hpp"

#if defined(VJ_DS41_TRUNK_GEMV_B_CPU_EMU)
#include <math.h>
#include <string.h>
#define VJ_TB_DEV inline
#define VJ_TB_CPU 1
#else
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define VJ_TB_DEV __device__ __forceinline__
#define VJ_TB_CPU 0
#endif

#if VJ_TB_CPU
struct alignas(16) uint4 { uint32_t x, y, z, w; };
static inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) {
    return uint4{x, y, z, w};
}
#endif

namespace vjds41trunk_b {

enum Format : uint32_t {
    kW4A4 = 0u,  // VJ_Q4_DOT8 weights x packed signed int4 activations + float2{scale, sum} per 32
    kQ8   = 1u,  // VJ_Q8_DP4A weights x signed int8 activations + float scale per 32
    kW4A8 = 2u,  // VJ_Q4_DOT8 weights x signed int8 activations + float scale per 32 (head W4 path)
};
// TrunkGemvBArgs.flags bit (VJ_DS41_FUSE_WO_Q=1, keep in sync with vmds41::kTrunkFuseQ): x is the raw
// fp32 [cols] image and the kernel quantises it into LDS in its prologue; xs is unused.
constexpr uint32_t kFlagFuseQ = 1u;

struct alignas(16) TrunkGemvBArgs {
    uint64_t w;        //   0 weights plane: W4 cols/2 B/row, Q8 cols B/row
    uint64_t ws;       //   8 weight scales: FP16, cols/32 per row
    uint64_t x;        //  16 activation codes: W4A4 cols/2 B, Q8/W4A8 cols B
    uint64_t xs;       //  24 activation scales: W4A4 float2[nb] (8 B/block), Q8/W4A8 float[nb]
    uint64_t y;        //  32 FP32 output [rows]
    uint32_t rows;     //  40
    uint32_t cols;     //  44 multiple of 32, <= 8192
    uint32_t format;   //  48 Format
    uint32_t flags;    //  52 kFlagFuseQ (fused raw-fp32 quant prologue) or 0
    uint64_t reserved; //  56
};
static_assert(sizeof(TrunkGemvBArgs) == 64, "TrunkGemvBArgs ABI size");
static_assert(offsetof(TrunkGemvBArgs, rows) == 40 && offsetof(TrunkGemvBArgs, format) == 48,
              "TrunkGemvBArgs field offsets");

// Dual Split-K trunk GEMV (vj_ds41_trunk_gemv_sk): one 256-thread WG owns an 8-row output tile and a subset of the
// K chunks (each chunk = one 32-block iteration = 1024 columns, max 8 chunks for cols <= 8192). Each task writes the
// deterministic 32-lane butterfly scalar partials[chunk][row]; the last split arrival for a tile sums the chunk
// partials in ascending chunk order (the exact split_k == 1 sequence) and writes y[row], then resets its counter.
// counters is [ceil(rows/8)] u32 zero-initialised scratch; partials is [chunks][rows] fp32 scratch.
struct alignas(16) TrunkGemvSplitArgs {
    uint64_t w;        //   0 weights plane
    uint64_t ws;       //   8 weight scales: FP16, cols/32 per row
    uint64_t x;        //  16 activation codes
    uint64_t xs;       //  24 activation scales
    uint64_t y;        //  32 FP32 output [rows]
    uint32_t rows;     //  40
    uint32_t cols;     //  44 multiple of 32, <= 8192
    uint32_t format;   //  48 Format
    uint32_t flags;    //  52 must be 0
    uint64_t partials; //  56 [chunks][rows] fp32
    uint64_t counters; //  64 [ceil(rows/8)] u32 arrival counters
    uint32_t split_k;  //  72 1..8
    uint32_t chunks;   //  76 ceil((cols/32)/32) = ceil(cols/1024)
};
static_assert(sizeof(TrunkGemvSplitArgs) == 80, "TrunkGemvSplitArgs ABI size");
static_assert(offsetof(TrunkGemvSplitArgs, rows) == 40 && offsetof(TrunkGemvSplitArgs, format) == 48 &&
              offsetof(TrunkGemvSplitArgs, partials) == 56 && offsetof(TrunkGemvSplitArgs, counters) == 64 &&
              offsetof(TrunkGemvSplitArgs, split_k) == 72 && offsetof(TrunkGemvSplitArgs, chunks) == 76,
              "TrunkGemvSplitArgs field offsets");

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kRowsPerWg = 8u;     // 8 half-waves = 2 rows per wave x 4 waves
constexpr uint32_t kMaxBlocks = 256u;   // cols <= 8192 blocks of 32
constexpr uint32_t kUltraBlocks = 160u; // cols <= 5120, 6400 B LDS (10 x 2-wave WGs per CU)
constexpr uint32_t kMaxWgs = 360u;      // 60 CUs x 6 WGs (6 waves/SIMD at <= 40 VGPR)

inline uint32_t vj_ds41_trunk_gemv_b_grid(uint32_t rows) {
    const uint32_t g = (rows + kRowsPerWg - 1u) / kRowsPerWg;
    if (g == 0u) return 1u;
    return g < kMaxWgs ? g : kMaxWgs;
}

#if VJ_TB_CPU
using TrunkSrd = const uint8_t*;
#else
using TrunkSrd = __amdgpu_buffer_rsrc_t;
#endif

VJ_TB_DEV uint32_t tb_uni32(uint32_t v) {
#if VJ_TB_CPU
    return v;
#else
    return static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(static_cast<int32_t>(v)));
#endif
}

VJ_TB_DEV float tb_u2f(uint32_t u) {
#if VJ_TB_CPU
    float f;
    memcpy(&f, &u, 4);
    return f;
#else
    return __uint_as_float(u);
#endif
}

VJ_TB_DEV float tb_f16(uint32_t h) {
#if VJ_TB_CPU
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((frac & 0x400u) == 0u) { frac <<= 1; --exp; }
            frac &= 0x3FFu;
            bits = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return tb_u2f(bits);
#else
    return __half2float(__ushort_as_half(static_cast<unsigned short>(h)));
#endif
}

VJ_TB_DEV int32_t tb_rne(float v) {
#if VJ_TB_CPU
    return static_cast<int32_t>(nearbyintf(v));
#else
    return __float2int_rn(v);
#endif
}
VJ_TB_DEV float tb_absf(float v) { return fabsf(v); }

VJ_TB_DEV TrunkSrd tb_make_srd(uint64_t va) {
#if VJ_TB_CPU
    return reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(va));
#else
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    const uint64_t u = (static_cast<uint64_t>(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF,
                                             0x00027000);
#endif
}

VJ_TB_DEV uint4 tb_ld128_stream(TrunkSrd r, uint32_t off) {
#if VJ_TB_CPU
    uint4 v;
    memcpy(&v, r + off, sizeof(v));
    return v;
#else
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 3));
#endif
}

VJ_TB_DEV uint4 tb_ld128_cached(TrunkSrd r, uint32_t off) {
#if VJ_TB_CPU
    uint4 v;
    memcpy(&v, r + off, sizeof(v));
    return v;
#else
    return __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 0));
#endif
}

VJ_TB_DEV uint32_t tb_ld16_stream(TrunkSrd r, uint32_t off) {
#if VJ_TB_CPU
    uint16_t v;
    memcpy(&v, r + off, 2);
    return v;
#else
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0u, 3);
#endif
}

VJ_TB_DEV uint32_t tb_ld32_cached(TrunkSrd r, uint32_t off) {
#if VJ_TB_CPU
    uint32_t v;
    memcpy(&v, r + off, 4);
    return v;
#else
    return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0u, 0);
#endif
}

VJ_TB_DEV void tb_store_f32(uint64_t y_va, uint32_t row, float v) {
#if VJ_TB_CPU
    reinterpret_cast<float*>(static_cast<uintptr_t>(y_va))[row] = v;
#else
    using GPF = float __attribute__((address_space(1)))*;
    reinterpret_cast<GPF>(y_va)[row] = v;
#endif
}

VJ_TB_DEV int32_t tb_dot4(uint32_t a, uint32_t b, int32_t c) {
#if VJ_TB_CPU
    int32_t acc = c;
    for (int i = 0; i < 4; ++i) {
        const int32_t ai = static_cast<int8_t>((a >> (8 * i)) & 0xFFu);
        const int32_t bi = static_cast<int8_t>((b >> (8 * i)) & 0xFFu);
        acc += ai * bi;
    }
    return acc;
#else
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
#endif
}

VJ_TB_DEV int32_t tb_dot8(uint32_t a, uint32_t b, int32_t c) {
#if VJ_TB_CPU
    int32_t acc = c;
    for (int i = 0; i < 8; ++i) {
        uint32_t an = (a >> (4 * i)) & 0xFu;
        uint32_t bn = (b >> (4 * i)) & 0xFu;
        if (an & 8u) an |= 0xFFFFFFF0u;
        if (bn & 8u) bn |= 0xFFFFFFF0u;
        acc += static_cast<int32_t>(an) * static_cast<int32_t>(bn);
    }
    return acc;
#else
    return __builtin_amdgcn_sdot8(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
#endif
}

VJ_TB_DEV uint32_t tb_perm_b32(uint32_t src0, uint32_t src1, uint32_t sel) {
#if VJ_TB_CPU
    const uint64_t in = (static_cast<uint64_t>(src0) << 32) | static_cast<uint64_t>(src1);
    uint32_t out = 0u;
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t idx = (sel >> (8u * i)) & 7u;
        out |= static_cast<uint32_t>((in >> (8u * idx)) & 0xFFu) << (8u * i);
    }
    return out;
#else
    return __builtin_amdgcn_perm(src0, src1, sel);
#endif
}

// Even/odd byte permutation used by the W4A8 XOR-8 nibble dot (matches vj_vm_straight.hip).
VJ_TB_DEV uint4 tb_perm_x16_for_w4(uint4 x) {
    return make_uint4(tb_perm_b32(x.y, x.x, 0x06040200u), tb_perm_b32(x.y, x.x, 0x07050301u),
                      tb_perm_b32(x.w, x.z, 0x06040200u), tb_perm_b32(x.w, x.z, 0x07050301u));
}

// Signed int4 weight nibbles mapped to unsigned [0,15] by ^8, dot against permuted int8 activations,
// then the caller subtracts 8*sum(x) once per block. Same arithmetic and operand order as dot32_w4_xor.
VJ_TB_DEV int32_t tb_w4_xor_dot(uint4 wv, uint4 xa, uint4 xb) {
    const uint32_t m = 0x0F0F0F0Fu;
    int32_t d;
    uint32_t u = wv.x ^ 0x88888888u;
    d = tb_dot4(u & m, xa.x, 0);
    d = tb_dot4((u >> 4) & m, xa.y, d);
    u = wv.y ^ 0x88888888u;
    d = tb_dot4(u & m, xa.z, d);
    d = tb_dot4((u >> 4) & m, xa.w, d);
    u = wv.z ^ 0x88888888u;
    d = tb_dot4(u & m, xb.x, d);
    d = tb_dot4((u >> 4) & m, xb.y, d);
    u = wv.w ^ 0x88888888u;
    d = tb_dot4(u & m, xb.z, d);
    return tb_dot4((u >> 4) & m, xb.w, d);
}

VJ_TB_DEV int32_t tb_w4_xor_dot_corr(uint4 wv, uint4 xa, uint4 xb, int32_t sx8) {
    return tb_w4_xor_dot(wv, xa, xb) - sx8;
}

struct TrunkBlock {
    uint4 lo, hi;
    uint32_t scale;
};

template <uint32_t FMT>
VJ_TB_DEV TrunkBlock tb_fetch(TrunkSrd sw, TrunkSrd ssc, uint32_t roff, uint32_t soff, uint32_t b) {
    constexpr uint32_t stride = FMT == kQ8 ? 32u : 16u;
    const uint32_t wo = roff + b * stride;
    TrunkBlock block{};
    block.lo = tb_ld128_stream(sw, wo);
    if constexpr (FMT == kQ8) block.hi = tb_ld128_stream(sw, wo + 16u);
    block.scale = tb_ld16_stream(ssc, soff + (b << 1));
    return block;
}

template <uint32_t FMT>
VJ_TB_DEV float tb_accumulate(TrunkBlock block, const uint4* s_xlo, const uint4* s_xhi,
                              const float* s_xs, const int32_t* s_xsum8, uint32_t b, float acc) {
    const uint4 w = block.lo;
    const uint32_t q = block.scale;
    if constexpr (FMT == kW4A4) {
        const uint4 x = s_xlo[b];
        int32_t d = tb_dot8(w.x, x.x, 0);
        d = tb_dot8(w.y, x.y, d);
        d = tb_dot8(w.z, x.z, d);
        d = tb_dot8(w.w, x.w, d);
        return fmaf(static_cast<float>(d), tb_f16(q) * s_xs[b], acc);
    } else if constexpr (FMT == kW4A8) {
        const int32_t d = tb_w4_xor_dot_corr(w, s_xlo[b], s_xhi[b], s_xsum8[b]);
        return fmaf(static_cast<float>(d), tb_f16(q) * s_xs[b], acc);
    } else {  // kQ8
        const uint4 x0 = s_xlo[b];
        const uint4 x1 = s_xhi[b];
        int32_t d = tb_dot4(w.x, x0.x, 0);
        d = tb_dot4(w.y, x0.y, d);
        d = tb_dot4(w.z, x0.z, d);
        d = tb_dot4(w.w, x0.w, d);
        d = tb_dot4(block.hi.x, x1.x, d);
        d = tb_dot4(block.hi.y, x1.y, d);
        d = tb_dot4(block.hi.z, x1.z, d);
        d = tb_dot4(block.hi.w, x1.w, d);
        return fmaf(static_cast<float>(d), tb_f16(q) * s_xs[b], acc);
    }
}

// Per-lane row dot. The device entry point calls one instantiation per work-group lane; the CPU replay
// calls the same template once per (row, sub-lane), so the two paths execute identical arithmetic.
template <uint32_t FMT>
VJ_TB_DEV float tb_row_lane(TrunkSrd sw, TrunkSrd ssc, const uint4* s_xlo, const uint4* s_xhi,
                            const float* s_xs, const int32_t* s_xsum8, uint32_t roff, uint32_t soff,
                            uint32_t sub, uint32_t nb) {
    float acc = 0.0f;
    uint32_t b = sub;
    if constexpr (FMT != kQ8) {
        if (b >= nb) return acc;
        // W4 carries one block across iterations. The final dot needs no speculative load.
        TrunkBlock current = tb_fetch<FMT>(sw, ssc, roff, soff, b);
#pragma unroll 2
        for (; b + 32u < nb; b += 32u) {
            const TrunkBlock next = tb_fetch<FMT>(sw, ssc, roff, soff, b + 32u);
            acc = tb_accumulate<FMT>(current, s_xlo, s_xhi, s_xs, s_xsum8, b, acc);
            current = next;
        }
        return tb_accumulate<FMT>(current, s_xlo, s_xhi, s_xs, s_xsum8, b, acc);
    }
    // Pair Q8 blocks locally to avoid carrying eight weight registers across the backedge.
    // Issue all four b128 loads before the first dot and keep the FMAs in lane order.
    for (; b + 32u < nb; b += 64u) {
        const TrunkBlock first = tb_fetch<FMT>(sw, ssc, roff, soff, b);
        const TrunkBlock second = tb_fetch<FMT>(sw, ssc, roff, soff, b + 32u);
        acc = tb_accumulate<FMT>(first, s_xlo, s_xhi, s_xs, s_xsum8, b, acc);
        acc = tb_accumulate<FMT>(second, s_xlo, s_xhi, s_xs, s_xsum8, b + 32u, acc);
    }
    if (b < nb) {
        const TrunkBlock last = tb_fetch<FMT>(sw, ssc, roff, soff, b);
        acc = tb_accumulate<FMT>(last, s_xlo, s_xhi, s_xs, s_xsum8, b, acc);
    }
    return acc;
}

// One lane's contribution to one 32-block K chunk (block index chunk*32 + sub). All formats contribute one
// 32-element block per lane per chunk; the caller reduces the 32 lanes with tb_half_sum (device) or the identical
// CPU butterfly and stores the scalar chunk partial.
template <uint32_t FMT>
VJ_TB_DEV float tb_lane_chunk(TrunkSrd sw, TrunkSrd ssc, const uint4* s_xlo, const uint4* s_xhi,
                              const float* s_xs, const int32_t* s_xsum8, uint32_t roff, uint32_t soff,
                              uint32_t sub, uint32_t chunk, uint32_t nb) {
    const uint32_t b = (chunk << 5) + sub;
    if (b >= nb) return 0.0f;
    const TrunkBlock block = tb_fetch<FMT>(sw, ssc, roff, soff, b);
    return tb_accumulate<FMT>(block, s_xlo, s_xhi, s_xs, s_xsum8, b, 0.0f);
}

#if !VJ_TB_CPU

template <int P>
VJ_TB_DEV float tb_swz32(float x) {
    return __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(x), P));
}

// Half-wave 32-lane max in the same ds_swizzle order as vj_ds41_quant_aux / k7_gu.
VJ_TB_DEV float tb_max32(float x) {
    x = fmaxf(x, tb_swz32<0x401F>(x));
    x = fmaxf(x, tb_swz32<0x201F>(x));
    x = fmaxf(x, tb_swz32<0x101F>(x));
    x = fmaxf(x, tb_swz32<0x081F>(x));
    return fmaxf(x, tb_swz32<0x041F>(x));
}
VJ_TB_DEV int32_t tb_sum32_i32(int32_t v) {
    v += __builtin_amdgcn_ds_swizzle(v, 0x401F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x201F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x101F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x081F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x041F);
    return v;
}

// Half-wave 32-lane butterfly (the VM's warp32_sum order: xor 16, 8, 4, 2, 1).
VJ_TB_DEV float tb_half_sum(float x) {
    x += tb_swz32<0x401F>(x);
    x += tb_swz32<0x201F>(x);
    x += tb_swz32<0x101F>(x);
    x += tb_swz32<0x081F>(x);
    return x + tb_swz32<0x041F>(x);
}

template <uint32_t FMT, uint32_t Threads>
VJ_TB_DEV void tb_rows(uint64_t y_va, TrunkSrd sw, TrunkSrd ssc, const uint4* s_xlo, const uint4* s_xhi,
                       const float* s_xs, const int32_t* s_xsum8, uint32_t rows, uint32_t cols,
                       uint32_t wg, uint32_t nwg, uint32_t sub, uint32_t hw) {
    constexpr uint32_t kShift = (FMT == kQ8) ? 4u : 3u;
    const uint32_t wrow = (FMT == kQ8) ? cols : (cols >> 1);
    const uint32_t nb = cols >> 5;
    constexpr uint32_t rows_wg = Threads / 32u;
    const uint32_t rstep = nwg * rows_wg;
    const uint32_t wstep = rstep * wrow;
    const uint32_t sstep = wstep >> kShift;
    uint32_t r = wg * rows_wg + hw;
    uint32_t roff = r * wrow;
    uint32_t soff = roff >> kShift;
    for (; r < rows; r += rstep, roff += wstep, soff += sstep) {
        float acc = tb_row_lane<FMT>(sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, roff, soff, sub, nb);
        acc = tb_half_sum(acc);
        if (sub == 0u) tb_store_f32(y_va, r, acc);
    }
}

#if !defined(VJ_DS41_ATTN_CHAIN_ONLY) && !defined(VJ_DS41_DUAL_QKV_RMS_ONLY)
template <uint32_t kThreads>
VJ_TB_DEV void tb_single(const TrunkGemvBArgs& a) {
    constexpr uint32_t max_blocks = kThreads == 128u ? kUltraBlocks : kMaxBlocks;
    __shared__ uint4 s_xlo[max_blocks];
    __shared__ uint4 s_xhi[max_blocks];
    __shared__ float s_xs[max_blocks];
    __shared__ int32_t s_xsum8[max_blocks];

    const uint32_t tid = threadIdx.x;
    const uint32_t rows = tb_uni32(a.rows);
    const uint32_t cols = tb_uni32(a.cols);
    const uint32_t fmt = tb_uni32(a.format);
    const uint32_t flags = tb_uni32(a.flags);
    if (rows == 0u || cols == 0u || (cols & 31u) || fmt > kW4A8 || (flags & ~kFlagFuseQ)) return;
    const uint32_t nb = cols >> 5;
    if (nb > max_blocks) return;

    const TrunkSrd sw = tb_make_srd(a.w);
    const TrunkSrd ssc = tb_make_srd(a.ws);
    const TrunkSrd sx = tb_make_srd(a.x);
    const TrunkSrd sxs = tb_make_srd(a.xs);

    if (flags & kFlagFuseQ) {
        // Fused quant prologue (VJ_DS41_FUSE_WO_Q=1): one 32-lane half-wave quantises one 32-column block of the
        // raw fp32 activation into the same LDS layout the pre-quantised staging produces.
        const uint32_t sub = tid & 31u, hw = tid >> 5;
        if (fmt == kQ8 || fmt == kW4A8) {
#pragma unroll 1
            for (uint32_t b = hw; b < nb; b += kThreads / 32u) {
                const float v = tb_u2f(tb_ld32_cached(sx, ((b << 5) + sub) << 2));
                const float mx = tb_max32(tb_absf(v));
                const float d = mx / 127.0f;
                const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
                int32_t c = tb_rne(v * id);
                c = c > 127 ? 127 : (c < -127 ? -127 : c);
                const uint8_t by = static_cast<uint8_t>(static_cast<int8_t>(c));
                if (fmt == kQ8) {
                    if (sub < 16u) reinterpret_cast<uint8_t*>(s_xlo + b)[sub] = by;
                    else reinterpret_cast<uint8_t*>(s_xhi + b)[sub - 16u] = by;
                } else {
                    const uint32_t jj = sub & 15u;
                    const uint32_t p = (jj & 8u) + 4u * (jj & 1u) + ((jj >> 1) & 3u);
                    if (sub < 16u) reinterpret_cast<uint8_t*>(s_xlo + b)[p] = by;
                    else reinterpret_cast<uint8_t*>(s_xhi + b)[p] = by;
                    const int32_t sm = tb_sum32_i32(c);
                    if (sub == 0u) s_xsum8[b] = sm << 3;
                }
                if (sub == 0u) s_xs[b] = d;
            }
        } else {  // kW4A4: packed signed int4 + float2 scale (only the first float is read by the W4A4 dot)
#pragma unroll 1
            for (uint32_t b = hw; b < nb; b += kThreads / 32u) {
                const float v = tb_u2f(tb_ld32_cached(sx, ((b << 5) + sub) << 2));
                const float mx = tb_max32(tb_absf(v));
                const float d = mx * (1.0f / 7.0f);
                const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
                int32_t c = tb_rne(v * id);
                c = c > 7 ? 7 : (c < -8 ? -8 : c);
                const uint32_t nib = static_cast<uint32_t>(c) & 0xFu;
                const uint32_t odd = __shfl_down(nib, 1u, 32u);
                if ((sub & 1u) == 0u)
                    reinterpret_cast<uint8_t*>(s_xlo + b)[sub >> 1] = static_cast<uint8_t>(nib | (odd << 4));
                if (sub == 0u) s_xs[b] = d;
            }
        }
        __syncthreads();
    } else if (fmt == kQ8) {
        for (uint32_t b = tid; b < nb; b += kThreads) {
            s_xlo[b] = tb_ld128_cached(sx, b << 5);
            s_xhi[b] = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
        }
        __syncthreads();
    } else if (fmt == kW4A8) {
        for (uint32_t b = tid; b < nb; b += kThreads) {
            const uint4 lo = tb_ld128_cached(sx, b << 5);
            const uint4 hi = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xlo[b] = tb_perm_x16_for_w4(lo);
            s_xhi[b] = tb_perm_x16_for_w4(hi);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
            const uint32_t one = 0x01010101u;
            int32_t sm = tb_dot4(one, lo.x, 0);
            sm = tb_dot4(one, lo.y, sm);
            sm = tb_dot4(one, lo.z, sm);
            sm = tb_dot4(one, lo.w, sm);
            sm = tb_dot4(one, hi.x, sm);
            sm = tb_dot4(one, hi.y, sm);
            sm = tb_dot4(one, hi.z, sm);
            sm = tb_dot4(one, hi.w, sm);
            s_xsum8[b] = sm << 3;
        }
        __syncthreads();
    } else {  // kW4A4
        for (uint32_t b = tid; b < nb; b += kThreads) {
            s_xlo[b] = tb_ld128_cached(sx, b << 4);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 3));  // first float of float2{scale, scale*sum}
        }
        __syncthreads();
    }

    const uint32_t wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    if (fmt == kQ8) {
        tb_rows<kQ8, kThreads>(a.y, sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, rows, cols, wg, nwg, sub, hw);
    } else if (fmt == kW4A8) {
        tb_rows<kW4A8, kThreads>(a.y, sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, rows, cols, wg, nwg, sub, hw);
    } else {
        tb_rows<kW4A4, kThreads>(a.y, sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, rows, cols, wg, nwg, sub, hw);
    }
}

extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_trunk_gemv_b(const TrunkGemvBArgs a) { tb_single<kThreads>(a); }

// Narrow row geometry: the host launches 128 threads. Keep the 256-thread
// upper bound so LLVM uses the same 6-wave register scheduling as design B.
extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_trunk_gemv_b_ultra(const TrunkGemvBArgs a) { tb_single<128>(a); }

#endif  // standalone single projection

#ifndef VJ_DS41_ATTN_CHAIN_ONLY
// Fused dual-output trunk GEMV for wq_a + wkv (VJ_DS41_FUSE_QKV=1). Both projections share the
// same int8 activation image, staged once per work-group in LDS; blockIdx.x < grid_a runs A and the
// rest runs B, each with its own persistent work-group index and row stride. One AQL dispatch
// replaces the two vj_ds41_trunk_gemv_b calls of the attention trunk. flags == kW4A8 selects the
// VJ_Q4_DOT8 weight planes (W4A8), keeping the same shared Q8 activation image and grid geometry.
template <uint32_t kThreads>
VJ_TB_DEV bool tb_dual(const TrunkGemvDualArgs& a) {
    constexpr uint32_t max_blocks = kThreads == 128u ? kUltraBlocks : kMaxBlocks;
    __shared__ uint4 s_xlo[max_blocks];
    __shared__ uint4 s_xhi[max_blocks];
    __shared__ float s_xs[max_blocks];
    __shared__ int32_t s_xsum8[max_blocks];

    const uint32_t tid = threadIdx.x;
    const uint32_t rows_a = tb_uni32(a.rows_a);
    const uint32_t rows_b = tb_uni32(a.rows_b);
    const uint32_t cols = tb_uni32(a.cols);
    const uint32_t grid_a = tb_uni32(a.grid_a);
    const uint32_t grid_b = tb_uni32(a.grid_b);
    const uint32_t flags = tb_uni32(a.flags);
    if (rows_a == 0u || rows_b == 0u || cols == 0u || (cols & 31u) || grid_a == 0u || grid_b == 0u ||
        (flags != 0u && flags != kQ8 && flags != kW4A8))
        return false;
    const bool w4a8 = flags == kW4A8;
    const uint32_t nb = cols >> 5;
    if (nb > max_blocks) return false;

    const TrunkSrd sx = tb_make_srd(a.x);
    const TrunkSrd sxs = tb_make_srd(a.xs);
    if (w4a8) {
        for (uint32_t b = tid; b < nb; b += kThreads) {
            const uint4 lo = tb_ld128_cached(sx, b << 5);
            const uint4 hi = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xlo[b] = tb_perm_x16_for_w4(lo);
            s_xhi[b] = tb_perm_x16_for_w4(hi);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
            const uint32_t one = 0x01010101u;
            int32_t sm = tb_dot4(one, lo.x, 0);
            sm = tb_dot4(one, lo.y, sm);
            sm = tb_dot4(one, lo.z, sm);
            sm = tb_dot4(one, lo.w, sm);
            sm = tb_dot4(one, hi.x, sm);
            sm = tb_dot4(one, hi.y, sm);
            sm = tb_dot4(one, hi.z, sm);
            sm = tb_dot4(one, hi.w, sm);
            s_xsum8[b] = sm << 3;
        }
    } else {
        for (uint32_t b = tid; b < nb; b += kThreads) {
            s_xlo[b] = tb_ld128_cached(sx, b << 5);
            s_xhi[b] = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
        }
    }
    __syncthreads();

    const uint32_t bx = blockIdx.x;
    const bool side_b = bx >= grid_a;
    const uint32_t local_wg = side_b ? bx - grid_a : bx;
    const uint32_t nwg = side_b ? grid_b : grid_a;
    if (local_wg >= nwg) return false;
    const uint32_t rows = side_b ? rows_b : rows_a;
    const uint64_t w_va = side_b ? a.w_b : a.w_a;
    const uint64_t ws_va = side_b ? a.ws_b : a.ws_a;
    const uint64_t y_va = side_b ? a.y_b : a.y_a;
    const TrunkSrd sw = tb_make_srd(w_va);
    const TrunkSrd ssc = tb_make_srd(ws_va);
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    if (w4a8)
        tb_rows<kW4A8, kThreads>(y_va, sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, rows, cols, local_wg, nwg, sub, hw);
    else
        tb_rows<kQ8, kThreads>(y_va, sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, rows, cols, local_wg, nwg, sub, hw);
    return true;
}

#ifndef VJ_DS41_DUAL_QKV_RMS_ONLY
extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_trunk_gemv_dual(const TrunkGemvDualArgs a) { tb_dual<kThreads>(a); }

extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_trunk_gemv_dual_ultra(const TrunkGemvDualArgs a) { tb_dual<128>(a); }

// Dual Split-K trunk GEMV: see TrunkGemvSplitArgs. Each task (tile, split) computes the per-chunk scalar partials for
// its 8 rows; the last arrival of a tile sums all chunks in fixed order into y and resets its arrival counter.
extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_trunk_gemv_sk(const TrunkGemvSplitArgs a) {
    __shared__ uint4 s_xlo[kMaxBlocks];
    __shared__ uint4 s_xhi[kMaxBlocks];
    __shared__ float s_xs[kMaxBlocks];
    __shared__ int32_t s_xsum8[kMaxBlocks];
    __shared__ int32_t s_last;

    const uint32_t tid = threadIdx.x;
    const uint32_t rows = tb_uni32(a.rows);
    const uint32_t cols = tb_uni32(a.cols);
    const uint32_t fmt = tb_uni32(a.format);
    const uint32_t split_k = tb_uni32(a.split_k);
    const uint32_t chunks = tb_uni32(a.chunks);
    if (rows == 0u || rows > 239u * 8u || cols == 0u || (cols & 31u) || fmt > kW4A8 || a.flags != 0u ||
        a.partials == 0ull || a.counters == 0ull || split_k == 0u || split_k > 8u || chunks == 0u || chunks > 8u ||
        chunks != (((cols >> 5) + 31u) >> 5))
        return;
    const uint32_t nb = cols >> 5;
    if (nb > kMaxBlocks) return;

    const TrunkSrd sx = tb_make_srd(a.x);
    const TrunkSrd sxs = tb_make_srd(a.xs);
    if (fmt == kQ8) {
        for (uint32_t b = tid; b < nb; b += kThreads) {
            s_xlo[b] = tb_ld128_cached(sx, b << 5);
            s_xhi[b] = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
        }
    } else if (fmt == kW4A8) {
        for (uint32_t b = tid; b < nb; b += kThreads) {
            const uint4 lo = tb_ld128_cached(sx, b << 5);
            const uint4 hi = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xlo[b] = tb_perm_x16_for_w4(lo);
            s_xhi[b] = tb_perm_x16_for_w4(hi);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
            const uint32_t one = 0x01010101u;
            int32_t sm = tb_dot4(one, lo.x, 0);
            sm = tb_dot4(one, lo.y, sm);
            sm = tb_dot4(one, lo.z, sm);
            sm = tb_dot4(one, lo.w, sm);
            sm = tb_dot4(one, hi.x, sm);
            sm = tb_dot4(one, hi.y, sm);
            sm = tb_dot4(one, hi.z, sm);
            sm = tb_dot4(one, hi.w, sm);
            s_xsum8[b] = sm << 3;
        }
    } else {
        for (uint32_t b = tid; b < nb; b += kThreads) {
            s_xlo[b] = tb_ld128_cached(sx, b << 4);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 3));
        }
    }
    __syncthreads();

    const TrunkSrd sw = tb_make_srd(a.w);
    const TrunkSrd ssc = tb_make_srd(a.ws);
    using GPF = float __attribute__((address_space(1)))*;
    using GPU = uint32_t __attribute__((address_space(1)))*;
    GPF partials = reinterpret_cast<GPF>(a.partials);
    GPU counters = reinterpret_cast<GPU>(a.counters);
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t row_wgs = (rows + 7u) >> 3;
    const uint32_t total_tasks = row_wgs * split_k;
    const uint32_t wrow = (fmt == kQ8) ? cols : (cols >> 1);
    const uint32_t kShift = (fmt == kQ8) ? 4u : 3u;
    for (uint32_t task = blockIdx.x; task < total_tasks; task += gridDim.x) {
        const uint32_t tile = task / split_k;
        const uint32_t sp = task - tile * split_k;
        const uint32_t c0 = (sp * chunks) / split_k;
        const uint32_t c1 = ((sp + 1u) * chunks) / split_k;
        const uint32_t r = (tile << 3) + hw;
        const bool rok = r < rows;
        const uint32_t roff = rok ? r * wrow : 0u;
        const uint32_t soff = rok ? (roff >> kShift) : 0u;
        for (uint32_t c = c0; c < c1; ++c) {
            float v = 0.0f;
            if (rok) {
                if (fmt == kQ8) v = tb_lane_chunk<kQ8>(sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, roff, soff, sub, c, nb);
                else if (fmt == kW4A8) v = tb_lane_chunk<kW4A8>(sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, roff, soff, sub, c, nb);
                else v = tb_lane_chunk<kW4A4>(sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, roff, soff, sub, c, nb);
            }
            v = tb_half_sum(v);
            if (rok && sub == 0u) partials[static_cast<uint64_t>(c) * rows + r] = v;
        }
        __syncthreads();
        if (tid == 0u) {
            __threadfence();
            const uint32_t prev = __atomic_fetch_add(counters + tile, 1u, __ATOMIC_RELAXED);
            s_last = (prev + 1u == split_k) ? 1 : 0;
        }
        __syncthreads();
        if (s_last) {
            __threadfence();
            if (tid < 8u) {
                const uint32_t rr = (tile << 3) + tid;
                if (rr < rows) {
                    float sum = 0.0f;
                    for (uint32_t c = 0; c < chunks; ++c)
                        sum += __builtin_nontemporal_load(partials + static_cast<uint64_t>(c) * rows + rr);
                    reinterpret_cast<GPF>(a.y)[rr] = sum;
                }
            }
            __syncthreads();
            if (tid == 0u) __atomic_store_n(counters + tile, 0u, __ATOMIC_RELAXED);
        }
        __syncthreads();
    }
}

#endif  // !VJ_DS41_DUAL_QKV_RMS_ONLY
#endif  // !VJ_DS41_ATTN_CHAIN_ONLY
#else  // VJ_TB_CPU: sequential replay of the identical kernel arithmetic

template <uint32_t FMT>
static void tb_cpu_rows(uint64_t y_va, TrunkSrd sw, TrunkSrd ssc, const uint4* s_xlo, const uint4* s_xhi,
                        const float* s_xs, const int32_t* s_xsum8, uint32_t rows, uint32_t cols, uint32_t nwg,
                        uint32_t rows_wg, uint32_t one_wg = UINT32_MAX) {
    constexpr uint32_t kShift = (FMT == kQ8) ? 4u : 3u;
    const uint32_t wrow = (FMT == kQ8) ? cols : (cols >> 1);
    const uint32_t nb = cols >> 5;
    const uint32_t rstep = nwg * rows_wg;
    const uint32_t wstep = rstep * wrow;
    const uint32_t sstep = wstep >> kShift;
    const bool all = one_wg == UINT32_MAX;
    for (uint32_t wg = all ? 0u : one_wg; wg < (all ? nwg : one_wg + 1u); ++wg) {
        for (uint32_t hw = 0; hw < rows_wg; ++hw) {
            uint32_t r = wg * rows_wg + hw;
            uint32_t roff = r * wrow;
            uint32_t soff = roff >> kShift;
            for (; r < rows; r += rstep, roff += wstep, soff += sstep) {
                float lanes[32];
                for (uint32_t sub = 0; sub < 32u; ++sub)
                    lanes[sub] = tb_row_lane<FMT>(sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, roff, soff, sub, nb);
                for (int m = 16; m >= 1; m >>= 1) {
                    float tmp[32];
                    for (uint32_t i = 0; i < 32u; ++i) tmp[i] = lanes[i] + lanes[i ^ static_cast<uint32_t>(m)];
                    for (uint32_t i = 0; i < 32u; ++i) lanes[i] = tmp[i];
                }
                tb_store_f32(y_va, r, lanes[0]);
            }
        }
    }
}

// CPU replay of the fused quant prologue (identical expressions to the device staging above).
static void tb_stage_fused_cpu(const TrunkGemvBArgs& a, uint4* s_xlo, uint4* s_xhi, float* s_xs,
                               int32_t* s_xsum8, uint32_t cols, uint32_t fmt) {
    const float* x = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.x));
    const uint32_t nb = cols >> 5;
    for (uint32_t b = 0; b < nb; ++b) {
        float mx = 0.0f;
        for (uint32_t j = 0; j < 32u; ++j) { const float av = fabsf(x[b * 32u + j]); if (av > mx) mx = av; }
        if (fmt == kQ8 || fmt == kW4A8) {
            const float d = mx / 127.0f;
            const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
            if (fmt == kQ8) {
                uint8_t* lo = reinterpret_cast<uint8_t*>(s_xlo + b);
                uint8_t* hi = reinterpret_cast<uint8_t*>(s_xhi + b);
                for (uint32_t j = 0; j < 32u; ++j) {
                    int32_t c = tb_rne(x[b * 32u + j] * id);
                    c = c > 127 ? 127 : (c < -127 ? -127 : c);
                    const uint8_t by = static_cast<uint8_t>(static_cast<int8_t>(c));
                    if (j < 16u) lo[j] = by; else hi[j - 16u] = by;
                }
            } else {
                uint8_t* lo = reinterpret_cast<uint8_t*>(s_xlo + b);
                uint8_t* hi = reinterpret_cast<uint8_t*>(s_xhi + b);
                int32_t sm = 0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    int32_t c = tb_rne(x[b * 32u + j] * id);
                    c = c > 127 ? 127 : (c < -127 ? -127 : c);
                    sm += c;
                    const uint32_t jj = j & 15u;
                    const uint32_t p = (jj & 8u) + 4u * (jj & 1u) + ((jj >> 1) & 3u);
                    const uint8_t by = static_cast<uint8_t>(static_cast<int8_t>(c));
                    if (j < 16u) lo[p] = by; else hi[p] = by;
                }
                s_xsum8[b] = sm << 3;
            }
            s_xs[b] = d;
        } else {
            const float d = mx * (1.0f / 7.0f);
            const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
            uint8_t* lo = reinterpret_cast<uint8_t*>(s_xlo + b);
            for (uint32_t j = 0; j < 32u; j += 2u) {
                int32_t c0 = tb_rne(x[b * 32u + j] * id);
                c0 = c0 > 7 ? 7 : (c0 < -8 ? -8 : c0);
                int32_t c1 = tb_rne(x[b * 32u + j + 1u] * id);
                c1 = c1 > 7 ? 7 : (c1 < -8 ? -8 : c1);
                lo[j >> 1] = static_cast<uint8_t>((static_cast<uint32_t>(c0) & 0xFu) |
                                                  ((static_cast<uint32_t>(c1) & 0xFu) << 4));
            }
            s_xs[b] = d;
        }
    }
}

extern "C" void vj_ds41_trunk_gemv_b_cpu(const TrunkGemvBArgs& a, uint32_t grid_wgs, uint32_t rows_wg = kRowsPerWg) {
    uint4 s_xlo[kMaxBlocks];
    uint4 s_xhi[kMaxBlocks];
    float s_xs[kMaxBlocks];
    int32_t s_xsum8[kMaxBlocks];

    const uint32_t rows = a.rows, cols = a.cols, fmt = a.format, flags = a.flags;
    if (rows == 0u || cols == 0u || (cols & 31u) || fmt > kW4A8 || (flags & ~kFlagFuseQ)) return;
    const uint32_t nb = cols >> 5;
    if (nb > kMaxBlocks) return;

    const TrunkSrd sw = tb_make_srd(a.w);
    const TrunkSrd ssc = tb_make_srd(a.ws);
    const TrunkSrd sx = tb_make_srd(a.x);
    const TrunkSrd sxs = tb_make_srd(a.xs);

    if (flags & kFlagFuseQ) {
        tb_stage_fused_cpu(a, s_xlo, s_xhi, s_xs, s_xsum8, cols, fmt);
    } else if (fmt == kQ8) {
        for (uint32_t b = 0; b < nb; ++b) {
            s_xlo[b] = tb_ld128_cached(sx, b << 5);
            s_xhi[b] = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
        }
    } else if (fmt == kW4A8) {
        for (uint32_t b = 0; b < nb; ++b) {
            const uint4 lo = tb_ld128_cached(sx, b << 5);
            const uint4 hi = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xlo[b] = tb_perm_x16_for_w4(lo);
            s_xhi[b] = tb_perm_x16_for_w4(hi);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
            const uint32_t one = 0x01010101u;
            int32_t sm = tb_dot4(one, lo.x, 0);
            sm = tb_dot4(one, lo.y, sm);
            sm = tb_dot4(one, lo.z, sm);
            sm = tb_dot4(one, lo.w, sm);
            sm = tb_dot4(one, hi.x, sm);
            sm = tb_dot4(one, hi.y, sm);
            sm = tb_dot4(one, hi.z, sm);
            sm = tb_dot4(one, hi.w, sm);
            s_xsum8[b] = sm << 3;
        }
    } else {
        for (uint32_t b = 0; b < nb; ++b) {
            s_xlo[b] = tb_ld128_cached(sx, b << 4);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 3));
        }
    }

    const uint32_t nwg = grid_wgs ? grid_wgs : vj_ds41_trunk_gemv_b_grid(rows);
    if (fmt == kQ8) {
        tb_cpu_rows<kQ8>(a.y, sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, rows, cols, nwg, rows_wg);
    } else if (fmt == kW4A8) {
        tb_cpu_rows<kW4A8>(a.y, sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, rows, cols, nwg, rows_wg);
    } else {
        tb_cpu_rows<kW4A4>(a.y, sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, rows, cols, nwg, rows_wg);
    }
}

template <uint32_t FMT>
static void tb_cpu_sk(const TrunkGemvSplitArgs& a) {
    uint4 s_xlo[kMaxBlocks];
    uint4 s_xhi[kMaxBlocks];
    float s_xs[kMaxBlocks];
    int32_t s_xsum8[kMaxBlocks];
    const uint32_t rows = a.rows, cols = a.cols, fmt = a.format;
    if (rows == 0u || rows > 239u * 8u || cols == 0u || (cols & 31u) || fmt > kW4A8 || a.flags != 0u ||
        a.partials == 0ull || a.counters == 0ull || a.split_k == 0u || a.split_k > 8u || a.chunks == 0u || a.chunks > 8u ||
        a.chunks != (((cols >> 5) + 31u) >> 5))
        return;
    const uint32_t nb = cols >> 5;
    if (nb > kMaxBlocks) return;
    const TrunkSrd sw = tb_make_srd(a.w);
    const TrunkSrd ssc = tb_make_srd(a.ws);
    const TrunkSrd sx = tb_make_srd(a.x);
    const TrunkSrd sxs = tb_make_srd(a.xs);
    for (uint32_t b = 0; b < nb; ++b) {
        if (FMT == kQ8) {
            s_xlo[b] = tb_ld128_cached(sx, b << 5);
            s_xhi[b] = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
        } else if (FMT == kW4A8) {
            const uint4 lo = tb_ld128_cached(sx, b << 5);
            const uint4 hi = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xlo[b] = tb_perm_x16_for_w4(lo);
            s_xhi[b] = tb_perm_x16_for_w4(hi);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
            const uint32_t one = 0x01010101u;
            int32_t sm = tb_dot4(one, lo.x, 0);
            sm = tb_dot4(one, lo.y, sm); sm = tb_dot4(one, lo.z, sm); sm = tb_dot4(one, lo.w, sm);
            sm = tb_dot4(one, hi.x, sm); sm = tb_dot4(one, hi.y, sm); sm = tb_dot4(one, hi.z, sm); sm = tb_dot4(one, hi.w, sm);
            s_xsum8[b] = sm << 3;
        } else {
            s_xlo[b] = tb_ld128_cached(sx, b << 4);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 3));
        }
    }
    float* partials = reinterpret_cast<float*>(static_cast<uintptr_t>(a.partials));
    float* y = reinterpret_cast<float*>(static_cast<uintptr_t>(a.y));
    const uint32_t row_wgs = (rows + 7u) >> 3;
    const uint32_t wrow = (FMT == kQ8) ? cols : (cols >> 1);
    const uint32_t kShift = (FMT == kQ8) ? 4u : 3u;
    for (uint32_t tile = 0; tile < row_wgs; ++tile) {
        for (uint32_t sp = 0; sp < a.split_k; ++sp) {
            const uint32_t c0 = (sp * a.chunks) / a.split_k;
            const uint32_t c1 = ((sp + 1u) * a.chunks) / a.split_k;
            for (uint32_t hw = 0; hw < 8u; ++hw) {
                const uint32_t r = (tile << 3) + hw;
                if (r >= rows) continue;
                const uint32_t roff = r * wrow, soff = roff >> kShift;
                for (uint32_t c = c0; c < c1; ++c) {
                    float lanes[32];
                    for (uint32_t sub = 0; sub < 32u; ++sub)
                        lanes[sub] = tb_lane_chunk<FMT>(sw, ssc, s_xlo, s_xhi, s_xs, s_xsum8, roff, soff, sub, c, nb);
                    for (int m = 16; m >= 1; m >>= 1) {
                        float tmp[32];
                        for (uint32_t i = 0; i < 32u; ++i) tmp[i] = lanes[i] + lanes[i ^ static_cast<uint32_t>(m)];
                        for (uint32_t i = 0; i < 32u; ++i) lanes[i] = tmp[i];
                    }
                    partials[static_cast<uint64_t>(c) * rows + r] = lanes[0];
                }
            }
        }
    }
    for (uint32_t r = 0; r < rows; ++r) {
        float sum = 0.0f;
        for (uint32_t c = 0; c < a.chunks; ++c) sum += partials[static_cast<uint64_t>(c) * rows + r];
        y[r] = sum;
    }
}

extern "C" void vj_ds41_trunk_gemv_sk_cpu(const TrunkGemvSplitArgs& a) {
    if (a.format == kW4A8) tb_cpu_sk<kW4A8>(a);
    else if (a.format == kW4A4) tb_cpu_sk<kW4A4>(a);
    else tb_cpu_sk<kQ8>(a);
}

// Optional one-WG replay keeps the original row stride; it is not a smaller GEMV.
extern "C" void vj_ds41_trunk_gemv_dual_cpu(const TrunkGemvDualArgs& a, uint32_t rows_wg = kRowsPerWg,
                                           uint32_t one_wg = UINT32_MAX) {
    uint4 s_xlo[kMaxBlocks];
    uint4 s_xhi[kMaxBlocks];
    float s_xs[kMaxBlocks];
    int32_t s_xsum8[kMaxBlocks];

    if (a.rows_a == 0u || a.rows_b == 0u || a.cols == 0u || (a.cols & 31u) ||
        a.grid_a == 0u || a.grid_b == 0u ||
        (a.flags != 0u && a.flags != kQ8 && a.flags != kW4A8))
        return;
    const bool w4a8 = a.flags == kW4A8;
    const uint32_t nb = a.cols >> 5;
    if (nb > kMaxBlocks) return;
    const TrunkSrd sx = tb_make_srd(a.x);
    const TrunkSrd sxs = tb_make_srd(a.xs);
    if (w4a8) {
        for (uint32_t b = 0; b < nb; ++b) {
            const uint4 lo = tb_ld128_cached(sx, b << 5);
            const uint4 hi = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xlo[b] = tb_perm_x16_for_w4(lo);
            s_xhi[b] = tb_perm_x16_for_w4(hi);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
            const uint32_t one = 0x01010101u;
            int32_t sm = tb_dot4(one, lo.x, 0);
            sm = tb_dot4(one, lo.y, sm);
            sm = tb_dot4(one, lo.z, sm);
            sm = tb_dot4(one, lo.w, sm);
            sm = tb_dot4(one, hi.x, sm);
            sm = tb_dot4(one, hi.y, sm);
            sm = tb_dot4(one, hi.z, sm);
            sm = tb_dot4(one, hi.w, sm);
            s_xsum8[b] = sm << 3;
        }
    } else {
        for (uint32_t b = 0; b < nb; ++b) {
            s_xlo[b] = tb_ld128_cached(sx, b << 5);
            s_xhi[b] = tb_ld128_cached(sx, (b << 5) + 16u);
            s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 2));
        }
    }
    const TrunkSrd sw_a = tb_make_srd(a.w_a);
    const TrunkSrd ssc_a = tb_make_srd(a.ws_a);
    const TrunkSrd sw_b = tb_make_srd(a.w_b);
    const TrunkSrd ssc_b = tb_make_srd(a.ws_b);
    const bool all = one_wg == UINT32_MAX;
    if (all || one_wg < a.grid_a) {
        if (w4a8)
            tb_cpu_rows<kW4A8>(a.y_a, sw_a, ssc_a, s_xlo, s_xhi, s_xs, s_xsum8, a.rows_a, a.cols, a.grid_a, rows_wg, one_wg);
        else
            tb_cpu_rows<kQ8>(a.y_a, sw_a, ssc_a, s_xlo, s_xhi, s_xs, s_xsum8, a.rows_a, a.cols, a.grid_a, rows_wg, one_wg);
    }
    if (all || (one_wg >= a.grid_a && one_wg - a.grid_a < a.grid_b)) {
        const uint32_t local = all ? UINT32_MAX : one_wg - a.grid_a;
        if (w4a8)
            tb_cpu_rows<kW4A8>(a.y_b, sw_b, ssc_b, s_xlo, s_xhi, s_xs, s_xsum8, a.rows_b, a.cols, a.grid_b, rows_wg, local);
        else
            tb_cpu_rows<kQ8>(a.y_b, sw_b, ssc_b, s_xlo, s_xhi, s_xs, s_xsum8, a.rows_b, a.cols, a.grid_b, rows_wg, local);
    }
}

#endif

}  // namespace vjds41trunk_b
