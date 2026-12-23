// SPDX-License-Identifier: AGPL-3.0-only
// DS41 verify 2D register-tiled weight-once dense GEMM/GEMV (VJ_DS41_VERIFY_REG_TILE=1, opt-in default OFF).
//
// Replaces M independent M=1 dense trunk GEMVs (vj_ds41_trunk_gemv_b: wq_a / wkv / wq_b / wo_b / engram_kv /
// mtp_main_proj, and the fused dual wq_a + wkv pair) during an M = 2..6 speculative verify pass with one launch
// that streams each output-row weight tile from HBM2 ONCE and dots all M tokens in registers.
//
// Geometry (gfx906):
//   * One 64-thread wave64 work-group owns a 4-row output tile (4 rows per wave/tile). Lanes 0 .. 4*M-1 each own
//     one (row, token) output accumulator in a VGPR: the wave holds the 4 rows x M tokens register tile. The full
//     wave cooperatively stages the activation and weight chunks into LDS (so all 64 lanes participate).
//   * K is processed in 1024-column chunks (kChunkBlocks = 32 blocks of 32). For each chunk the wave stages:
//         activation: all M tokens' Q8/int4 activations (s_xlo/s_xhi/s_sc/s_sum[M][32])
//         weights   : this 4-row tile's weight blocks + FP16 scales (s_wlo/s_whi/s_ws[4][32]) read ONCE from HBM2
//     then every active (row, token) lane iterates the 32 blocks from LDS and accumulates its scalar VGPR.
//   * LDS accounting (the two template instantiations are deliberately separate .hsaco objects):
//         per-token activation = 32 * (16 + 16 + 4 + 4) = 1280 B
//         4-row weight tile    = 4 * 32 * (16 + 16 + 4)  = 4608 B
//         MAXM = 4: 4 * 1280 + 4608 =  9728 B <= 12288 B (12 KiB; NEVER crosses the 16.1 KiB cliff)
//         MAXM = 6: 6 * 1280 + 4608 = 12288 B <= 15667 B (15.3 KB; still strictly below the 16.1 KiB cliff)
//
// Formats (identical to vj_ds41_trunk_gemv_b):
//   0 = W4A4 (VJ_Q4_DOT8 weights x packed signed int4 Sub4 activation + float2{scale, sum})
//   1 = Q8   (VJ_Q8_DP4A weights x signed int8 Q8 activation + f32 scale)
//   2 = W4A8 (VJ_Q4_DOT8 weights x signed int8 Q8 activation + f32 scale, XOR-8 nibble dot)
// flags bit 0 (kFlagFuseQ, VJ_DS41_FUSE_WO_Q=1): x is the raw fp32 [M][cols] image and each 32-element block is
// quantised into the same staging layout in the prologue (mirrors vj_ds41_trunk_gemv_b's fused quant prologue).
//
// CPU replay: build with -DVJ_VERIFY_DENSE_CPU_EMU and call vj_verify_dense_tile_cpu(args, grid_wgs). The replay
// runs the same per-block arithmetic, format decode and accumulation order as the device kernel.
#ifndef VJ_DS41_VERIFY_DENSE_TILE_HIP
#define VJ_DS41_VERIFY_DENSE_TILE_HIP

#include <stdint.h>
#include <stddef.h>

#if defined(VJ_VERIFY_DENSE_CPU_EMU)
#include <math.h>
#include <string.h>
#define VJ_DENSE_DEV inline
#define VJ_DENSE_CPU 1
#define VJ_DENSE_HIP 0
#elif defined(__HIP__) || defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define VJ_DENSE_DEV __host__ __device__ __forceinline__
#define VJ_DENSE_CPU 0
#define VJ_DENSE_HIP 1
#else
#define VJ_DENSE_CPU 0
#define VJ_DENSE_HIP 0
#endif

namespace vjdensetile {

enum Format : uint32_t {
    kW4A4 = 0u,
    kQ8 = 1u,
    kW4A8 = 2u,
};
inline constexpr uint32_t kFlagFuseQ = 1u;

constexpr uint32_t kThreads = 64u;        // one wave64 per work-group
constexpr uint32_t kRowsPerWave = 4u;     // 4 output rows per wave/tile
constexpr uint32_t kRowsPerWg = 4u;
constexpr uint32_t kChunkBlocks = 32u;    // 1024 columns per staged chunk
constexpr uint32_t kChunkCols = kChunkBlocks * 32u;
constexpr uint32_t kMaxWgs = 360u;
constexpr uint32_t kMaxCols = 8192u;
constexpr uint32_t kMaxM = 6u;

// Per-token activation LDS: 32 blocks * 40 B = 1280 B. Weight tile LDS: 4 rows * 32 blocks * (16+16+4) = 4608 B.
constexpr uint32_t dense_tile_act_lds_bytes(uint32_t M) { return M * kChunkBlocks * 40u; }
constexpr uint32_t dense_tile_wgt_lds_bytes() { return kRowsPerWave * kChunkBlocks * (16u + 16u + 4u); }
constexpr uint32_t dense_tile_lds_bytes(uint32_t M) {
    return dense_tile_act_lds_bytes(M) + dense_tile_wgt_lds_bytes();
}
static_assert(dense_tile_lds_bytes(4u) == 9728u && dense_tile_lds_bytes(4u) <= 12288u,
              "M<=4 dense tile LDS <= 12 KiB (never hits the 16.1 KiB cliff)");
static_assert(dense_tile_lds_bytes(6u) == 12288u && dense_tile_lds_bytes(6u) <= 15667u &&
                  dense_tile_lds_bytes(6u) < 16128u,
              "M=5..6 dense tile LDS <= 15.3 KB and below the 16.1 KiB cliff");

struct alignas(16) VerifyDenseTileArgs {
    uint64_t w;            //   0 weight plane: W4 cols/2 B/row, Q8 cols B/row
    uint64_t ws;           //   8 weight scales: FP16, cols/32 per row
    uint64_t x;            //  16 activation codes (or raw fp32 when flags & kFlagFuseQ), token 0 base
    uint64_t xs;           //  24 activation scales (or float2 for W4A4), token 0 base (unused with kFlagFuseQ)
    uint64_t y;            //  32 FP32 output [M][rows], token 0 base
    uint32_t rows;         //  40
    uint32_t cols;         //  44 multiple of 32, <= 8192
    uint32_t format;       //  48 Format
    uint32_t flags;        //  52 kFlagFuseQ or 0
    uint32_t M;            //  56 2..6
    uint32_t x_tok_bytes;  //  60 bytes between consecutive token activation images
    uint32_t xs_tok_bytes; //  64 bytes between consecutive token scale images
    uint32_t y_tok_bytes;  //  68 bytes between consecutive token output rows
    uint32_t pad[4];       //  72..87
};
static_assert(sizeof(VerifyDenseTileArgs) == 96 && offsetof(VerifyDenseTileArgs, rows) == 40 &&
              offsetof(VerifyDenseTileArgs, format) == 48 && offsetof(VerifyDenseTileArgs, M) == 56 &&
              offsetof(VerifyDenseTileArgs, y_tok_bytes) == 68,
              "VerifyDenseTileArgs ABI");

inline uint32_t dense_tile_grid(uint32_t rows) {
    const uint32_t tiles = (rows + kRowsPerWg - 1u) / kRowsPerWg;
    if (tiles == 0u) return 1u;
    return tiles < kMaxWgs ? tiles : kMaxWgs;
}

#if VJ_DENSE_CPU || VJ_DENSE_HIP
struct alignas(16) V4 { uint32_t x, y, z, w; };
VJ_DENSE_DEV V4 make_v4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return V4{x, y, z, w}; }

VJ_DENSE_DEV float dt_u2f(uint32_t u) {
#if VJ_DENSE_CPU
    float f;
    memcpy(&f, &u, 4);
    return f;
#else
    return __uint_as_float(u);
#endif
}

VJ_DENSE_DEV float dt_f16(uint32_t h) {
#if VJ_DENSE_CPU
    const uint32_t sign = (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            exp = 127u - 14u;
            while ((frac & 0x400u) == 0u) {
                frac <<= 1;
                --exp;
            }
            frac &= 0x3FFu;
            bits = sign | (exp << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return dt_u2f(bits);
#else
    return __half2float(__ushort_as_half(static_cast<unsigned short>(h)));
#endif
}

VJ_DENSE_DEV int32_t dt_rne(float v) {
#if VJ_DENSE_CPU
    return static_cast<int32_t>(nearbyintf(v));
#else
    return __float2int_rn(v);
#endif
}

VJ_DENSE_DEV uint32_t dt_mul24(uint32_t a, uint32_t b) {
    return a * b;
}

VJ_DENSE_DEV int32_t dt_dot4(uint32_t a, uint32_t b, int32_t c) {
#if VJ_DENSE_CPU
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

VJ_DENSE_DEV int32_t dt_dot8(uint32_t a, uint32_t b, int32_t c) {
#if VJ_DENSE_CPU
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

VJ_DENSE_DEV uint32_t dt_perm_b32(uint32_t src0, uint32_t src1, uint32_t sel) {
#if VJ_DENSE_CPU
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

VJ_DENSE_DEV V4 dt_perm16_for_w4(V4 x) {
    return make_v4(dt_perm_b32(x.y, x.x, 0x06040200u), dt_perm_b32(x.y, x.x, 0x07050301u),
                   dt_perm_b32(x.w, x.z, 0x06040200u), dt_perm_b32(x.w, x.z, 0x07050301u));
}

// Signed int4 weight nibbles mapped to unsigned [0,15] by ^8, dotted against the permuted int8 activation.
// The caller subtracts 8*sum(x) per block (s_sum).
VJ_DENSE_DEV int32_t dt_w4_xor_dot(V4 wv, V4 xa, V4 xb) {
    const uint32_t m = 0x0F0F0F0Fu;
    int32_t d;
    uint32_t u = wv.x ^ 0x88888888u;
    d = dt_dot4(u & m, xa.x, 0);
    d = dt_dot4((u >> 4) & m, xa.y, d);
    u = wv.y ^ 0x88888888u;
    d = dt_dot4(u & m, xa.z, d);
    d = dt_dot4((u >> 4) & m, xa.w, d);
    u = wv.z ^ 0x88888888u;
    d = dt_dot4(u & m, xb.x, d);
    d = dt_dot4((u >> 4) & m, xb.y, d);
    u = wv.w ^ 0x88888888u;
    d = dt_dot4(u & m, xb.z, d);
    return dt_dot4((u >> 4) & m, xb.w, d);
}

#if !VJ_DENSE_CPU
using DenseSrd = __amdgpu_buffer_rsrc_t;
#else
using DenseSrd = const uint8_t*;
#endif

VJ_DENSE_DEV DenseSrd dt_make_srd(uint64_t va) {
#if VJ_DENSE_CPU
    return reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(va));
#else
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(va >> 32));
    const uint64_t u = (static_cast<uint64_t>(hi) << 32) | lo;
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(u), static_cast<short>(0), 0x7FFFFFFF,
                                             0x00027000);
#endif
}

VJ_DENSE_DEV V4 dt_ld128_stream(DenseSrd r, uint32_t off) {
#if VJ_DENSE_CPU
    V4 v;
    memcpy(&v, r + off, sizeof(v));
    return v;
#else
    return __builtin_bit_cast(V4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 3));
#endif
}

VJ_DENSE_DEV V4 dt_ld128_cached(DenseSrd r, uint32_t off) {
#if VJ_DENSE_CPU
    V4 v;
    memcpy(&v, r + off, sizeof(v));
    return v;
#else
    return __builtin_bit_cast(V4, __builtin_amdgcn_raw_buffer_load_b128(r, off, 0u, 0));
#endif
}

VJ_DENSE_DEV uint32_t dt_ld16_stream(DenseSrd r, uint32_t off) {
#if VJ_DENSE_CPU
    uint16_t v;
    memcpy(&v, r + off, 2);
    return v;
#else
    return __builtin_amdgcn_raw_buffer_load_b16(r, off, 0u, 3);
#endif
}

VJ_DENSE_DEV uint32_t dt_ld32_cached(DenseSrd r, uint32_t off) {
#if VJ_DENSE_CPU
    uint32_t v;
    memcpy(&v, r + off, 4);
    return v;
#else
    return __builtin_amdgcn_raw_buffer_load_b32(r, off, 0u, 0);
#endif
}

VJ_DENSE_DEV void dt_st32(uint64_t base, uint32_t off, float v) {
#if VJ_DENSE_CPU
    float* dst = reinterpret_cast<float*>(static_cast<uintptr_t>(base) + off);
    *dst = v;
#else
    __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(v), dt_make_srd(base), off, 0u, 0u);
#endif
}

VJ_DENSE_DEV int32_t dt_sum_bytes8(V4 v) {
    const uint32_t one = 0x01010101u;
    int32_t s = dt_dot4(one, v.x, 0);
    s = dt_dot4(one, v.y, s);
    s = dt_dot4(one, v.z, s);
    return dt_dot4(one, v.w, s);
}

// ------------------------------------------------------------------------------------------------
// Host/CPU-visible activation block decode -- exact LDS content the device stages.
// ------------------------------------------------------------------------------------------------
struct ActBlock {
    V4 xlo, xhi;   // W4A4 uses xlo only; W4A8 has both halves pre-permuted; Q8 has raw bytes
    float scale;
    int32_t sum8;  // 8*sum(signed int8 codes) for W4A8
};

VJ_DENSE_DEV ActBlock dt_act_block(const VerifyDenseTileArgs& a, uint32_t m, uint32_t gb) {
    ActBlock out{};
    const uint32_t fmt = a.format;
    const bool fuse_q = (a.flags & kFlagFuseQ) != 0u;
    if (!fuse_q) {
        if (fmt == kW4A4) {
            const DenseSrd sx = dt_make_srd(a.x + static_cast<uint64_t>(m) * a.x_tok_bytes);
            out.xlo = dt_ld128_cached(sx, gb * 16u);
            const DenseSrd sxs = dt_make_srd(a.xs + static_cast<uint64_t>(m) * a.xs_tok_bytes);
            out.scale = dt_u2f(dt_ld32_cached(sxs, gb * 8u));  // first float of float2{scale, scale*sum}
            out.xhi = make_v4(0, 0, 0, 0);
            out.sum8 = 0;
        } else {
            const DenseSrd sx = dt_make_srd(a.x + static_cast<uint64_t>(m) * a.x_tok_bytes);
            const V4 lo = dt_ld128_cached(sx, gb * 32u);
            const V4 hi = dt_ld128_cached(sx, gb * 32u + 16u);
            const DenseSrd sxs = dt_make_srd(a.xs + static_cast<uint64_t>(m) * a.xs_tok_bytes);
            out.scale = dt_u2f(dt_ld32_cached(sxs, gb * 4u));
            if (fmt == kW4A8) {
                out.xlo = dt_perm16_for_w4(lo);
                out.xhi = dt_perm16_for_w4(hi);
                const int32_t sm = dt_sum_bytes8(lo) + dt_sum_bytes8(hi);
                out.sum8 = sm << 3;
            } else {
                out.xlo = lo;
                out.xhi = hi;
                out.sum8 = 0;
            }
        }
        return out;
    }
    // Fused raw fp32 -> Q8 (Q8/W4A8) or packed signed int4 (W4A4) block quantisation.
    const DenseSrd sx = dt_make_srd(a.x + static_cast<uint64_t>(m) * a.x_tok_bytes);
    float v[32];
    for (uint32_t i = 0; i < 32u; ++i) v[i] = dt_u2f(dt_ld32_cached(sx, (gb * 32u + i) * 4u));
    float mx = 0.0f;
    for (uint32_t i = 0; i < 32u; ++i) mx = fmaxf(mx, fabsf(v[i]));
    if (fmt == kW4A4) {
        const float d = mx * (1.0f / 7.0f);
        const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
        uint8_t bytes[16];
        for (uint32_t i = 0; i < 16u; ++i) bytes[i] = 0u;
        for (uint32_t i = 0; i < 32u; ++i) {
            int32_t c = mx > 0.0f ? dt_rne(v[i] * id) : 0;
            c = c > 7 ? 7 : (c < -8 ? -8 : c);
            const uint32_t nib = static_cast<uint32_t>(c) & 0xFu;
            bytes[i >> 1] = static_cast<uint8_t>(bytes[i >> 1] | (nib << (4u * (i & 1u))));
        }
        memcpy(&out.xlo, bytes, 16);
        out.xhi = make_v4(0, 0, 0, 0);
        out.scale = d;
        out.sum8 = 0;
    } else {
        const float d = mx * (1.0f / 127.0f);
        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
        int32_t sum = 0;
        uint8_t bytes[32];
        for (uint32_t i = 0; i < 32u; ++i) bytes[i] = 0u;
        for (uint32_t i = 0; i < 32u; ++i) {
            int32_t c = mx > 0.0f ? dt_rne(v[i] * id) : 0;
            c = c > 127 ? 127 : (c < -127 ? -127 : c);
            sum += c;
            if (fmt == kW4A8) {
                const uint32_t jj = i & 15u;
                const uint32_t p = (jj & 8u) + 4u * (jj & 1u) + ((jj >> 1) & 3u);
                bytes[(i < 16u ? 0u : 16u) + p] = static_cast<uint8_t>(static_cast<int8_t>(c));
            } else {
                bytes[i] = static_cast<uint8_t>(static_cast<int8_t>(c));
            }
        }
        memcpy(&out.xlo, bytes, 16);
        memcpy(&out.xhi, bytes + 16, 16);
        out.scale = d;
        out.sum8 = (fmt == kW4A8) ? (sum << 3) : 0;
    }
    return out;
}
#endif  // VJ_DENSE_CPU || VJ_DENSE_HIP

// ------------------------------------------------------------------------------------------------
// Device entry bodies (one instantiation per MAXM in separate .hsaco objects).
// ------------------------------------------------------------------------------------------------
#if VJ_DENSE_HIP
template <uint32_t MAXM>
struct SharedStage {
    alignas(16) V4 xlo[MAXM][kChunkBlocks];
    alignas(16) V4 xhi[MAXM][kChunkBlocks];
    float sc[MAXM][kChunkBlocks];
    int32_t sum[MAXM][kChunkBlocks];
    alignas(16) V4 wlo[kRowsPerWave][kChunkBlocks];
    alignas(16) V4 whi[kRowsPerWave][kChunkBlocks];
    float ws[kRowsPerWave][kChunkBlocks];
};
static_assert(sizeof(SharedStage<4u>) == dense_tile_lds_bytes(4u), "M<=4 SharedStage size");
static_assert(sizeof(SharedStage<6u>) == dense_tile_lds_bytes(6u), "M=5..6 SharedStage size");

VJ_DENSE_DEV int32_t dt_sum32_i32(int32_t v) {
    v += __builtin_amdgcn_ds_swizzle(v, 0x401F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x201F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x101F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x081F);
    v += __builtin_amdgcn_ds_swizzle(v, 0x041F);
    return v;
}

template <uint32_t MAXM, uint32_t FMT>
VJ_DENSE_DEV void dense_tile_body(const VerifyDenseTileArgs& a, SharedStage<MAXM>& sm) {
    auto& s_xlo = sm.xlo;
    auto& s_xhi = sm.xhi;
    auto& s_sc = sm.sc;
    auto& s_sum = sm.sum;
    auto& s_wlo = sm.wlo;
    auto& s_whi = sm.whi;
    auto& s_ws = sm.ws;

    const uint32_t tid = threadIdx.x;  // 0..63
    const uint32_t rows = a.rows;
    const uint32_t cols = a.cols;
    constexpr uint32_t fmt = FMT;
    const uint32_t flags = a.flags;
    const uint32_t M = a.M;
    if (rows == 0u || cols == 0u || (cols & 31u) || cols > kMaxCols ||
        (flags & ~kFlagFuseQ) || M == 0u || M > MAXM)
        return;
    const uint32_t nblk = cols >> 5;
    const uint32_t nchunks = (nblk + kChunkBlocks - 1u) >> 5;  // kChunkBlocks == 32
    const uint32_t total_tiles = (rows + kRowsPerWg - 1u) >> 2;  // kRowsPerWg == 4
    const uint32_t wrow = (fmt == kQ8) ? cols : (cols >> 1);
    const uint32_t nwg = gridDim.x;
    const DenseSrd sw = dt_make_srd(a.w);
    const DenseSrd ssc = dt_make_srd(a.ws);
    const DenseSrd sx_all = dt_make_srd(a.x);
    const DenseSrd sxs_all = dt_make_srd(a.xs);
    const bool fuse_q = (flags & kFlagFuseQ) != 0u;

    // Lane -> (row, token) ownership of the 4 x M register tile (lanes >= 4*M only help staging).
    uint32_t my_r = 0u, my_m = 0u;
    {
        const uint32_t lane = tid & 63u;
        uint32_t rem = lane, q = 0u;
        for (uint32_t it = 0u; it < kRowsPerWave; ++it)
            if (rem >= M) { rem -= M; ++q; }
        my_r = q;
        my_m = rem;
    }
    const bool active = (tid & 63u) < kRowsPerWave * M;

    for (uint32_t tile = blockIdx.x; tile < total_tiles; tile += nwg) {
        float acc = 0.0f;
        for (uint32_t chunk = 0u; chunk < nchunks; ++chunk) {
            const uint32_t chunk_base = chunk * kChunkBlocks;
            const uint32_t nchunk = (nblk - chunk_base < kChunkBlocks) ? (nblk - chunk_base) : kChunkBlocks;

            // ---- Stage all M tokens' activation chunk into LDS ----
            if (fuse_q) {
                const uint32_t sub = tid & 31u;
                const uint32_t hw = tid >> 5;  // 0..1 half-waves in this wave64
                #pragma unroll 1
                for (uint32_t j = hw; j < M * kChunkBlocks; j += 2u) {
                    const uint32_t m = j >> 5;
                    const uint32_t b = j & 31u;
                    const uint32_t gb = chunk_base + b;
                    const float v = (gb < nblk)
                        ? dt_u2f(dt_ld32_cached(sx_all, m * a.x_tok_bytes + (gb * 32u + sub) * 4u))
                        : 0.0f;
                    const float av = fabsf(v);
                    float mx = av;
                    mx = fmaxf(mx, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(mx), 0x401F)));
                    mx = fmaxf(mx, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(mx), 0x201F)));
                    mx = fmaxf(mx, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(mx), 0x101F)));
                    mx = fmaxf(mx, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(mx), 0x081F)));
                    mx = fmaxf(mx, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(mx), 0x041F)));
                    if (fmt == kQ8 || fmt == kW4A8) {
                        const float d = mx * (1.0f / 127.0f);
                        const float id = mx > 0.0f ? 127.0f / mx : 0.0f;
                        int32_t c = dt_rne(v * id);
                        c = c > 127 ? 127 : (c < -127 ? -127 : c);
                        const uint8_t by = static_cast<uint8_t>(static_cast<int8_t>(c));
                        if (fmt == kQ8) {
                            if (sub < 16u) reinterpret_cast<uint8_t*>(&s_xlo[m][b])[sub] = by;
                            else reinterpret_cast<uint8_t*>(&s_xhi[m][b])[sub - 16u] = by;
                        } else {
                            const uint32_t jj = sub & 15u;
                            const uint32_t p = (jj & 8u) + 4u * (jj & 1u) + ((jj >> 1) & 3u);
                            if (sub < 16u) reinterpret_cast<uint8_t*>(&s_xlo[m][b])[p] = by;
                            else reinterpret_cast<uint8_t*>(&s_xhi[m][b])[p] = by;
                            const int32_t sum_c = dt_sum32_i32(c);
                            if (sub == 0u) s_sum[m][b] = sum_c << 3;
                        }
                        if (sub == 0u) s_sc[m][b] = d;
                    } else {  // kW4A4
                        const float d = mx * (1.0f / 7.0f);
                        const float id = mx > 0.0f ? 7.0f / mx : 0.0f;
                        int32_t c = dt_rne(v * id);
                        c = c > 7 ? 7 : (c < -8 ? -8 : c);
                        const uint32_t nib = static_cast<uint32_t>(c) & 0xFu;
                        const uint32_t odd = __shfl_down(nib, 1u, 32u);
                        if ((sub & 1u) == 0u)
                            reinterpret_cast<uint8_t*>(&s_xlo[m][b])[sub >> 1] =
                                static_cast<uint8_t>(nib | (odd << 4));
                        if (sub == 0u) s_sc[m][b] = d;
                    }
                }
            } else if (fmt == kW4A8) {
                #pragma unroll 1
                for (uint32_t j = tid; j < M * kChunkBlocks; j += kThreads) {
                    const uint32_t m = j >> 5;
                    const uint32_t b = j & 31u;
                    const uint32_t gb = chunk_base + b;
                    if (gb >= nblk) {
                        s_xlo[m][b] = make_v4(0, 0, 0, 0);
                        s_xhi[m][b] = make_v4(0, 0, 0, 0);
                        s_sc[m][b] = 0.0f;
                        s_sum[m][b] = 0;
                        continue;
                    }
                    const uint32_t xo = m * a.x_tok_bytes;
                    const uint32_t so = m * a.xs_tok_bytes;
                    const V4 lo = dt_ld128_cached(sx_all, xo + gb * 32u);
                    const V4 hi = dt_ld128_cached(sx_all, xo + gb * 32u + 16u);
                    s_xlo[m][b] = dt_perm16_for_w4(lo);
                    s_xhi[m][b] = dt_perm16_for_w4(hi);
                    s_sc[m][b] = dt_u2f(dt_ld32_cached(sxs_all, so + gb * 4u));
                    const int32_t sm = dt_sum_bytes8(lo) + dt_sum_bytes8(hi);
                    s_sum[m][b] = sm << 3;
                }
            } else if (fmt == kQ8) {
                #pragma unroll 1
                for (uint32_t j = tid; j < M * kChunkBlocks; j += kThreads) {
                    const uint32_t m = j >> 5;
                    const uint32_t b = j & 31u;
                    const uint32_t gb = chunk_base + b;
                    if (gb >= nblk) {
                        s_xlo[m][b] = make_v4(0, 0, 0, 0);
                        s_xhi[m][b] = make_v4(0, 0, 0, 0);
                        s_sc[m][b] = 0.0f;
                        continue;
                    }
                    const uint32_t xo = m * a.x_tok_bytes;
                    const uint32_t so = m * a.xs_tok_bytes;
                    s_xlo[m][b] = dt_ld128_cached(sx_all, xo + gb * 32u);
                    s_xhi[m][b] = dt_ld128_cached(sx_all, xo + gb * 32u + 16u);
                    s_sc[m][b] = dt_u2f(dt_ld32_cached(sxs_all, so + gb * 4u));
                }
            } else {  // kW4A4 prequantised
                #pragma unroll 1
                for (uint32_t j = tid; j < M * kChunkBlocks; j += kThreads) {
                    const uint32_t m = j >> 5;
                    const uint32_t b = j & 31u;
                    const uint32_t gb = chunk_base + b;
                    if (gb >= nblk) {
                        s_xlo[m][b] = make_v4(0, 0, 0, 0);
                        s_sc[m][b] = 0.0f;
                        continue;
                    }
                    const uint32_t xo = m * a.x_tok_bytes;
                    const uint32_t so = m * a.xs_tok_bytes;
                    s_xlo[m][b] = dt_ld128_cached(sx_all, xo + gb * 16u);
                    s_sc[m][b] = dt_u2f(dt_ld32_cached(sxs_all, so + gb * 8u));
                }
            }

            // ---- Stage this 4-row tile's weight blocks ONCE from HBM2 into LDS ----
            #pragma unroll 1
            for (uint32_t i = tid; i < kRowsPerWave * kChunkBlocks; i += kThreads) {
                const uint32_t r = i >> 5;
                const uint32_t b = i & 31u;
                const uint32_t gb = chunk_base + b;
                const uint32_t row = tile * kRowsPerWg + r;
                if (gb >= nblk || row >= rows) {
                    s_wlo[r][b] = make_v4(0, 0, 0, 0);
                    s_whi[r][b] = make_v4(0, 0, 0, 0);
                    s_ws[r][b] = 0.0f;
                    continue;
                }
                const uint32_t roff = dt_mul24(row, wrow);
                const uint32_t soff = dt_mul24(row, cols >> 4);
                s_ws[r][b] = dt_f16(dt_ld16_stream(ssc, soff + gb * 2u));
                if (fmt == kQ8) {
                    const uint32_t wo = roff + gb * 32u;
                    s_wlo[r][b] = dt_ld128_stream(sw, wo);
                    s_whi[r][b] = dt_ld128_stream(sw, wo + 16u);
                } else {
                    s_wlo[r][b] = dt_ld128_stream(sw, roff + gb * 16u);
                    s_whi[r][b] = make_v4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            // ---- Accumulate this lane's (row, token) over the staged blocks ----
            if (active && (tile * kRowsPerWg + my_r) < rows) {
                #pragma unroll 1
                for (uint32_t b = 0u; b < nchunk; ++b) {
                    const float wscale = s_ws[my_r][b];
                    if (fmt == kQ8) {
                        const V4 w0 = s_wlo[my_r][b];
                        const V4 w1 = s_whi[my_r][b];
                        const V4 x0 = s_xlo[my_m][b];
                        const V4 x1 = s_xhi[my_m][b];
                        int32_t d = dt_dot4(w0.x, x0.x, 0);
                        d = dt_dot4(w0.y, x0.y, d);
                        d = dt_dot4(w0.z, x0.z, d);
                        d = dt_dot4(w0.w, x0.w, d);
                        d = dt_dot4(w1.x, x1.x, d);
                        d = dt_dot4(w1.y, x1.y, d);
                        d = dt_dot4(w1.z, x1.z, d);
                        d = dt_dot4(w1.w, x1.w, d);
                        acc = fmaf(static_cast<float>(d), wscale * s_sc[my_m][b], acc);
                    } else if (fmt == kW4A8) {
                        const V4 w0 = s_wlo[my_r][b];
                        const V4 x0 = s_xlo[my_m][b];
                        const V4 x1 = s_xhi[my_m][b];
                        const int32_t d = dt_w4_xor_dot(w0, x0, x1) - s_sum[my_m][b];
                        acc = fmaf(static_cast<float>(d), wscale * s_sc[my_m][b], acc);
                    } else {  // kW4A4
                        const V4 w0 = s_wlo[my_r][b];
                        const V4 x0 = s_xlo[my_m][b];
                        int32_t d = dt_dot8(w0.x, x0.x, 0);
                        d = dt_dot8(w0.y, x0.y, d);
                        d = dt_dot8(w0.z, x0.z, d);
                        d = dt_dot8(w0.w, x0.w, d);
                        acc = fmaf(static_cast<float>(d), wscale * s_sc[my_m][b], acc);
                    }
                }
            }
            __syncthreads();
        }
        if (active && (tile * kRowsPerWg + my_r) < rows) {
            dt_st32(a.y, dt_mul24(my_m, a.y_tok_bytes) + ((tile * kRowsPerWg + my_r) << 2), acc);
        }
    }
}

#endif  // VJ_DENSE_HIP

// ------------------------------------------------------------------------------------------------
// CPU replay: exact per-block arithmetic and accumulation order as the device kernel.
// ------------------------------------------------------------------------------------------------
#if VJ_DENSE_CPU
inline void vj_verify_dense_tile_cpu(const VerifyDenseTileArgs& a, uint32_t grid_wgs) {
    if (!grid_wgs) grid_wgs = 1u;
    const uint32_t rows = a.rows, cols = a.cols, fmt = a.format, M = a.M;
    if (rows == 0u || cols == 0u || (cols & 31u) || cols > kMaxCols || fmt > kW4A8 ||
        (a.flags & ~kFlagFuseQ) || M == 0u || M > kMaxM)
        return;
    const uint32_t nblk = cols >> 5;
    const uint32_t nchunks = (nblk + kChunkBlocks - 1u) >> 5;
    const uint32_t total_tiles = (rows + kRowsPerWg - 1u) >> 2;
    const uint32_t wrow = (fmt == kQ8) ? cols : (cols >> 1);
    const DenseSrd sw = dt_make_srd(a.w);
    const DenseSrd ssc = dt_make_srd(a.ws);

    for (uint32_t tile = 0u; tile < total_tiles; ++tile) {
        for (uint32_t m = 0u; m < M; ++m) {
            for (uint32_t r = 0u; r < kRowsPerWave; ++r) {
                const uint32_t row = tile * kRowsPerWg + r;
                if (row >= rows) continue;
                const uint32_t roff = dt_mul24(row, wrow);
                const uint32_t soff = dt_mul24(row, cols >> 4);
                float acc = 0.0f;
                for (uint32_t chunk = 0u; chunk < nchunks; ++chunk) {
                    const uint32_t chunk_base = chunk * kChunkBlocks;
                    const uint32_t nchunk = (nblk - chunk_base < kChunkBlocks) ? (nblk - chunk_base) : kChunkBlocks;
                    for (uint32_t b = 0u; b < nchunk; ++b) {
                        const uint32_t gb = chunk_base + b;
                        const float wscale = dt_f16(dt_ld16_stream(ssc, soff + gb * 2u));
                        const ActBlock ab = dt_act_block(a, m, gb);
                        if (fmt == kQ8) {
                            const uint32_t wo = roff + gb * 32u;
                            const V4 w0 = dt_ld128_stream(sw, wo);
                            const V4 w1 = dt_ld128_stream(sw, wo + 16u);
                            int32_t d = dt_dot4(w0.x, ab.xlo.x, 0);
                            d = dt_dot4(w0.y, ab.xlo.y, d);
                            d = dt_dot4(w0.z, ab.xlo.z, d);
                            d = dt_dot4(w0.w, ab.xlo.w, d);
                            d = dt_dot4(w1.x, ab.xhi.x, d);
                            d = dt_dot4(w1.y, ab.xhi.y, d);
                            d = dt_dot4(w1.z, ab.xhi.z, d);
                            d = dt_dot4(w1.w, ab.xhi.w, d);
                            acc = fmaf(static_cast<float>(d), wscale * ab.scale, acc);
                        } else if (fmt == kW4A8) {
                            const V4 w0 = dt_ld128_stream(sw, roff + gb * 16u);
                            const int32_t d = dt_w4_xor_dot(w0, ab.xlo, ab.xhi) - ab.sum8;
                            acc = fmaf(static_cast<float>(d), wscale * ab.scale, acc);
                        } else {
                            const V4 w0 = dt_ld128_stream(sw, roff + gb * 16u);
                            int32_t d = dt_dot8(w0.x, ab.xlo.x, 0);
                            d = dt_dot8(w0.y, ab.xlo.y, d);
                            d = dt_dot8(w0.z, ab.xlo.z, d);
                            d = dt_dot8(w0.w, ab.xlo.w, d);
                            acc = fmaf(static_cast<float>(d), wscale * ab.scale, acc);
                        }
                    }
                }
                float* dst = reinterpret_cast<float*>(static_cast<uintptr_t>(a.y + static_cast<uint64_t>(m) * a.y_tok_bytes));
                dst[row] = acc;
            }
        }
    }
}
#endif

}  // namespace vjdensetile

#if VJ_DENSE_HIP
#if defined(__HIP_DEVICE_COMPILE__)
// Keep amdgpu_num_vgpr(48) as the only register bound: a __launch_bounds__(64, min_waves)
// attribute overrides it on gfx906 and lets the allocator use 52 VGPRs.
#define VJ_DENSE_VGPR __attribute__((amdgpu_num_vgpr(48)))
#else
#define VJ_DENSE_VGPR
#endif

template <uint32_t MAXM>
VJ_DENSE_DEV void dense_tile_dispatch(const vjdensetile::VerifyDenseTileArgs& a,
                                      vjdensetile::SharedStage<MAXM>& sm) {
    if (a.format == vjdensetile::kW4A4) vjdensetile::dense_tile_body<MAXM, vjdensetile::kW4A4>(a, sm);
    else if (a.format == vjdensetile::kQ8) vjdensetile::dense_tile_body<MAXM, vjdensetile::kQ8>(a, sm);
    else if (a.format == vjdensetile::kW4A8) vjdensetile::dense_tile_body<MAXM, vjdensetile::kW4A8>(a, sm);
}

#if !defined(VJ_VERIFY_DENSE_MAXM) || (VJ_VERIFY_DENSE_MAXM == 4)
extern "C" __global__ VJ_DENSE_VGPR
void vj_verify_dense_tile_m4(const vjdensetile::VerifyDenseTileArgs a) {
    __shared__ alignas(16) vjdensetile::SharedStage<4u> sm;
    dense_tile_dispatch<4u>(a, sm);
}
#endif
#if !defined(VJ_VERIFY_DENSE_MAXM) || (VJ_VERIFY_DENSE_MAXM == 6)
extern "C" __global__ VJ_DENSE_VGPR
void vj_verify_dense_tile_m6(const vjdensetile::VerifyDenseTileArgs a) {
    __shared__ alignas(16) vjdensetile::SharedStage<6u> sm;
    dense_tile_dispatch<6u>(a, sm);
}
#endif
#undef VJ_DENSE_VGPR
#endif

#endif  // VJ_DS41_VERIFY_DENSE_TILE_HIP
