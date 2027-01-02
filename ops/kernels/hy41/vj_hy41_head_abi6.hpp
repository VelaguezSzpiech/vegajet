// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash: 6-bit 128-column exact screened output matrix v2 ("head6"): layout, arguments, bounds, CPU packer.
//
// Exactness guarantee (bit-for-bit identical to h1 / head_logit on all kept logits, zero missed ties):
//   Every row r is approximated in 24 blocks of 128 columns by signed 6-bit integers q in [-31, 31] with FP16 scale s64[b] = half(64 * s[b]).
//   Store unsigned u[j] = q[j] + 31 in [0, 62] directly at IEEE FP16 mantissa bits [9:4], so (0x3c00 | (u << 4)) = exact FP16 (1.0 + u/64.0).
//   On gfx906, screen6 unpacks pairs via v_bfi_b32 and accumulates via v_dot2_f32_f16 against FP16 RTZ activations xh[j]:
//     A[r] = sum_{b=0..23} s64[b] * (sum_{j=0..127} (1.0 + u[j]/64.0) * xh[j] - 1.484375 * sum_{j=0..127} xh[j])
//   With w_hat[b,j] = (s64[b]/64.0) * (u[j] - 31) and Euclidean norm |.| :
//     |L[r] - A[r]| <= E_w[r] * |x| + N_w[r] * |x - xh|
//   where E_w[r] bounds |w - w_hat| + FP32 rounding in h1 and A (including bias subtraction cancellation), and N_w[r] >= |w_hat|.
//   Seed threshold: for k=1, evaluating the exact BF16 logit L[r_seed] of the max-A row r_seed yields L[r_seed] <= max_j L[j].
//   pick6 v2 runs 60x256 WGs (1 WG/CU): 3-wave collaborative seed in exact h1 order once/WG, skips r_seed in replay, scans hi coalesced
//   across strided tiles t = wg + i*60, and balances survivors across all 4 waves in LDS.
//
// Screen tile layout (64 rows = 64 lanes, kHead6Tile = 151,040 bytes, 256-byte aligned):
//   24 blocks of 128 cols: each block has 2 halves of 64 cols; each 64-col half is 3 steps of uint4 per lane (3072 B), total 147,456 B.
//   Within each 64-col half, the 12 dwords pack 4 groups of 16 weights (3 dwords/16 = w0, w1, w2):
//     w0: u[0] in [9:4], u[2] in [15:10], u[12][3:0] in [3:0]; u[1] in [25:20], u[3] in [31:26], u[13][3:0] in [19:16]
//     w1: u[4] in [9:4], u[6] in [15:10], u[14][3:0] in [3:0]; u[5] in [25:20], u[7] in [31:26], u[15][3:0] in [19:16]
//     w2: u[8] in [9:4], u[10] in [15:10], u[12][5:4] in [1:0], u[14][5:4] in [3:2];
//         u[9] in [25:20], u[11] in [31:26], u[13][5:4] in [17:16], u[15][5:4] in [19:18]
//   Followed by: uint16_t s64[24][64] (3072 B), float E_w[64] (256 B), float N_w[64] (256 B).
//   Total on card 0 (40,320 rows, 630 tiles): 95,155,200 bytes = 95.155 MB (0.08862 GiB).
#pragma once
#include "ops/kernels/hy41/vj_hy41_head_abi.hpp"

namespace vegajet::hy41 {
constexpr uint32_t kHead6Abi = 0x48533632u;  // "HS62"
constexpr uint32_t kHead6Block = 128u;
constexpr uint32_t kHead6Blocks = kHeadCols / kHead6Block;  // 24
constexpr uint32_t kHead6Half = 3u * 1024u;                 // 64 cols x 64 lanes = 3 uint4/lane = 3072 B
constexpr uint32_t kHead6BlkBytes = 2u * kHead6Half;        // 128 cols x 64 lanes = 6144 B
constexpr uint32_t kHead6ScalesOff = kHead6Blocks * kHead6BlkBytes;  // 147,456 B
constexpr uint32_t kHead6ErrOff = kHead6ScalesOff + kHead6Blocks * 128u;  // 150,528 B
constexpr uint32_t kHead6NormOff = kHead6ErrOff + 256u;     // 150,784 B
constexpr uint32_t kHead6Tile = kHead6NormOff + 256u;       // 151,040 B (multiple of 256)
constexpr uint32_t kHead6PickGroups = 60u;
static_assert(kHead6Blocks == 24u && kHead6Tile == 151040u && (kHead6Tile % 256u) == 0u);

// thr layout (12 bytes per tile): float lo[tiles], float seed_val[tiles], uint32_t seed_row[tiles]
VJ_HEAD_FN uint64_t head6_thr_bytes(uint32_t rows) { return uint64_t(head_tiles(rows)) * 12u; }
VJ_HEAD_FN uint64_t head6_side_bytes(uint32_t rows) {
    return uint64_t(head_tiles(rows)) * kHead6Tile + ((head6_thr_bytes(rows) + 255u) & ~uint64_t(255u));
}

struct alignas(8) Head6Args {
    uint64_t q, w, x, hi, thr;  // screen6 tiles, BF16 rows, f32 x[3072], f32 hi[64*tiles], thr[3*tiles]
    uint32_t rows, first;
    uint32_t k, abi;
    uint32_t groups, pad;
};
static_assert(sizeof(Head6Args) == 64);
}  // namespace vegajet::hy41

#if !defined(__HIP__)
#include <algorithm>
#include <cmath>
#include <cstring>
namespace vegajet::hy41 {

inline uint16_t head6_f32_to_f16(float f) {
    _Float16 h = static_cast<_Float16>(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}
inline float head6_f16_to_f32(uint16_t u) {
    _Float16 h;
    std::memcpy(&h, &u, 2);
    return static_cast<float>(h);
}

inline void head6_pack16_u(uint32_t& w0, uint32_t& w1, uint32_t& w2, const uint32_t u[16]) {
    const uint32_t lo0 = (u[12] & 15u) | ((u[0] & 63u) << 4) | ((u[2] & 63u) << 10);
    const uint32_t hi0 = (u[13] & 15u) | ((u[1] & 63u) << 4) | ((u[3] & 63u) << 10);
    w0 = lo0 | (hi0 << 16);

    const uint32_t lo1 = (u[14] & 15u) | ((u[4] & 63u) << 4) | ((u[6] & 63u) << 10);
    const uint32_t hi1 = (u[15] & 15u) | ((u[5] & 63u) << 4) | ((u[7] & 63u) << 10);
    w1 = lo1 | (hi1 << 16);

    const uint32_t lo2 = ((u[12] >> 4) & 3u) | (((u[14] >> 4) & 3u) << 2) | ((u[8] & 63u) << 4) | ((u[10] & 63u) << 10);
    const uint32_t hi2 = ((u[13] >> 4) & 3u) | (((u[15] >> 4) & 3u) << 2) | ((u[9] & 63u) << 4) | ((u[11] & 63u) << 10);
    w2 = lo2 | (hi2 << 16);
}

// Pack up to 64 BF16 rows into one kHead6Tile buffer. Missing rows get E_w = -inf.
inline bool head6_pack_tile(uint8_t* dst, const uint16_t* w, uint32_t rows) {
    std::memset(dst, 0, kHead6Tile);
    uint16_t* scales = reinterpret_cast<uint16_t*>(dst + kHead6ScalesOff);
    float* errs = reinterpret_cast<float*>(dst + kHead6ErrOff);
    float* norms = reinterpret_cast<float*>(dst + kHead6NormOff);
    for (uint32_t r = 0; r < 64u; ++r) {
        errs[r] = -INFINITY;
        norms[r] = 0.f;
        if (r >= rows) continue;
        const uint16_t* a = w + size_t(r) * kHeadCols;
        double e = 0.0, n = 0.0, k = 0.0, s64_sq = 0.0;
        for (uint32_t blk = 0; blk < kHead6Blocks; ++blk) {
            const uint32_t c0 = blk * kHead6Block;
            float m = 0.f;
            for (uint32_t c = 0; c < kHead6Block; ++c) {
                const float v = bf16_f(a[c0 + c]);
                if (!std::isfinite(v) || std::fabs(v) > 1024.f || (v && std::fabs(v) < 1.e-15f)) return false;
                m = std::max(m, std::fabs(v));
            }
            uint16_t s64_16 = 0;
            double sc = 0.0, s64 = 0.0;
            if (m > 0.f) {
                const float target_s64 = std::max(m * (64.f / 31.f), float(std::ldexp(1.0, -24)));
                s64_16 = head6_f32_to_f16(target_s64);
                s64 = double(head6_f16_to_f32(s64_16));
                if (!std::isfinite(s64) || s64 <= 0.0) { s64_16 = 1u; s64 = double(head6_f16_to_f32(s64_16)); }
                sc = s64 / 64.0;
            }
            scales[blk * 64u + r] = s64_16;
            s64_sq += s64 * s64;
            for (uint32_t half = 0; half < 2u; ++half) {
                uint32_t dwords[12];
                for (uint32_t grp = 0; grp < 4u; ++grp) {
                    uint32_t u[16];
                    for (uint32_t j = 0; j < 16u; ++j) {
                        const float v = bf16_f(a[c0 + half * 64u + grp * 16u + j]);
                        const int q = sc > 0.0 ? std::clamp(int(std::lrint(double(v) / sc)), -31, 31) : 0;
                        u[j] = uint32_t(q + 31);
                        const double wq = sc * double(q);
                        const double diff = double(v) - wq;
                        e += diff * diff;
                        n += double(v) * double(v);
                        k += wq * wq;
                    }
                    head6_pack16_u(dwords[grp * 3u], dwords[grp * 3u + 1u], dwords[grp * 3u + 2u], u);
                }
                uint8_t* hbase = dst + blk * kHead6BlkBytes + half * kHead6Half;
                for (uint32_t s = 0; s < 3u; ++s) {
                    std::memcpy(hbase + s * 1024u + r * 16u, dwords + s * 4u, 16u);
                }
            }
        }
        const double g_h1 = 4.0 * kHeadCols * std::ldexp(1.0, -24);
        const double g_bias = 128.0 * 4.0 * std::sqrt(double(kHead6Block)) * std::ldexp(1.0, -24);
        errs[r] = std::nextafter(float((std::sqrt(e) + g_h1 * (std::sqrt(n) + std::sqrt(k)) + g_bias * std::sqrt(s64_sq)) * 1.0005), INFINITY);
        norms[r] = std::nextafter(float(std::sqrt(k) * 1.0005), INFINITY);
    }
    return true;
}

inline bool head6_prove(const Head6Args& a, uint64_t qb, uint64_t wb, uint64_t hb, uint64_t tb, uint64_t xb) {
    const uint64_t t = head_tiles(a.rows);
    return a.abi == kHead6Abi && a.rows && a.rows <= 120832 &&
           (a.groups == t || (a.groups > 0u && a.groups <= t)) &&
           a.k && a.k <= 64 && tb >= 12u * t && xb >= kHeadCols * 4u &&
           a.q && a.w && a.x && a.hi && a.thr &&
           t * kHead6Tile <= qb && uint64_t(a.rows) * kHeadCols * 2u <= wb && t * 256u <= hb &&
           !(a.q & 255u) && !(a.w & 15u) && !(a.x & 63u) && !(a.hi & 63u) && !(a.thr & 3u);
}
}  // namespace vegajet::hy41
#endif
