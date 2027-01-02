// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash routed experts, one row: launch arguments, packed layouts and address arithmetic (kernel, host, CPU proof).
//
// Gate/up: a unit is gate row i | up row i of one expert (6 + 6 superblocks of 256 weights), 512 units per expert and card.
//          A workgroup of 192 lanes stays with one expert; 16 lanes share a superblock, every lane keeps 16 activations.
// Down:    a unit is row r of this card's 512 columns (2 superblocks), 1536 units per expert. A workgroup of 512 lanes holds the
//          same row of all 16 experts, so the sum over experts needs no second pass.
// The packed unit has the bytes of its ggml blocks in another order: first the per-lane parts of all superblocks, then the headers.
//   IQ4_XS (136): 8 bytes per lane: weight 2j low, 2j + 1 high (ggml: 16 low, then 16 high nibbles) | 8 per superblock: d, scales_h, scales_l[4]
//   IQ3_S  (110): 4 bytes A per lane, then 2 bytes B per lane | 14 per superblock: 4 x (qh, qh, scales) for 4 lanes each, d
//     A = idx0 low 8 | signs of even weights of pair 0..7 at 15..8 | idx1 low 8 << 16 | signs of odd weights at 31..24
//     B = idx2 low 8 | idx3 low 8 << 8
#pragma once
#include <stdint.h>
#include "ops/kernels/hy41/vj_hy41_q8_abi.hpp"

namespace vegajet::hy41 {

constexpr uint32_t kExpAbi = 0x45585031u, kExpPlaneAbi = 0x45585032u;
constexpr uint32_t kExpSlots = 16u, kGuBlocks = 12u, kGuUnits = 512u, kDownBlocks = 2u, kDownUnits = 1536u;
constexpr uint32_t kGuPart = 32u, kDownPart = 32u;  // most units of a workgroup

struct alignas(8) GuArgs {
    uint64_t w;    // packed units, expert e at e * stride
    uint64_t ids;  // u32[16]
    uint64_t u;    // f32[1536]
    uint64_t a;    // f32[16][512] = silu(min(g, clamp)) * clamp(v)
    uint32_t stride;
    float clamp;
    uint32_t q, rem;  // group g of a slot: units g*q + min(g, rem), count q + (g < rem)
    uint32_t gps;     // groups per slot
    uint32_t abi;
};
static_assert(sizeof(GuArgs) == 56);
struct alignas(8) DownArgs {
    uint64_t w, ids;
    uint64_t wt;   // f32[16]
    uint64_t a;    // f32[16][512]
    uint64_t out;  // f32[1536]
    uint32_t stride, q, rem, abi;
};
static_assert(sizeof(DownArgs) == 56);

constexpr uint32_t exp_block_bytes(uint32_t fmt) { return fmt == 23u ? 136u : fmt == 21u ? 110u : fmt == 18u ? 98u : fmt == 22u ? 82u : fmt == 16u ? 66u : 0u; }
// Byte offsets inside a unit of nb superblocks, lane l of superblock b.
struct ExpOff {
    uint32_t a, b, h, d;  // A part, B part (0 if none), header word of the lane, FP16 d (IQ3_S)
};
VJ_HY_FN ExpOff exp_off(uint32_t fmt, uint32_t nb, uint32_t blk, uint32_t l) {
    if (fmt == 23u) return {blk * 128u + l * 8u, 0u, nb * 128u + blk * 8u, 0u};
    if (fmt == 16u || fmt == 18u || fmt == 22u) {
        const uint32_t tail = fmt == 16u ? 0u : fmt == 18u ? 2u : 1u;
        return {blk * 64u + l * 4u, nb * 64u + (blk * 16u + l) * tail, 0u, nb * (64u + 16u * tail) + blk * 2u};
    }
    return {blk * 64u + l * 4u, nb * 64u + blk * 32u + l * 2u, nb * 96u + blk * 14u + (l >> 2) * 3u, nb * 96u + blk * 14u + 12u};
}

// Plane ABI: the primary load of each 16-lane block starts on a cache line.
// The tail plane retains the order of every byte after the primary load.
struct ExpPlane {
    uint32_t primary, tail, units;
    VJ_HY_FN uint32_t at(uint32_t row, uint32_t byte) const {
        return byte < primary ? row * primary + byte : units * primary + row * tail + (byte - primary);
    }
};
constexpr ExpPlane exp_plane(uint32_t fmt, uint32_t nb) {
    const uint32_t p = nb * (fmt == 23 ? 128u : 64u);
    return {p, nb * exp_block_bytes(fmt) - p, nb == kDownBlocks ? kDownUnits : kGuUnits};
}

#if !defined(__HIP__)
// dst: one unit, raw: its nb consecutive ggml blocks (gate row blocks, then up row blocks)
inline void pack_exp_unit(uint8_t* dst, const uint8_t* raw, uint32_t nb, uint32_t fmt) {
    const uint32_t bb = exp_block_bytes(fmt);
    for (uint32_t i = 0; i < nb; ++i) {
        const uint8_t* p = raw + i * bb;
        if (fmt == 23u) {
            uint8_t *q = dst + exp_off(fmt, nb, i, 0).a, *h = dst + exp_off(fmt, nb, i, 0).h;
            for (uint32_t k = 0; k < 128u; ++k) {   // weights 2j and 2j + 1 of 32: both from the low nibbles for j < 8, then from the high ones
                const uint8_t *g = p + 8u + (k & ~15u) + 2u * (k & 7u), h4 = (k & 8u) ? 4u : 0u;
                q[k] = uint8_t(((g[0] >> h4) & 15u) | ((g[1] >> h4) & 15u) << 4);
            }
            for (uint32_t k = 0; k < 8u; ++k) h[k] = p[k];
            continue;
        }
        if (fmt == 16u || fmt == 18u || fmt == 22u) {
            // XXS: split the 4 scale bits across two lanes. Each keeps two 7-bit sign codes.
            // IQ2_S: a lane gets two index bytes, two sign bytes and a byte of high bits + scale.
            const auto d = exp_off(fmt, nb, i, 0).d;
            dst[d] = p[0]; dst[d + 1] = p[1];
            for (uint32_t l = 0; l < 16; ++l) {
                const auto o = exp_off(fmt, nb, i, l);
                const uint32_t s = l / 2, j = l % 2;
                uint8_t* a = dst + o.a;
                if (fmt == 22u) {
                    a[0] = p[2 + 2*l]; a[1] = p[3 + 2*l];
                    const uint32_t signs = p[34 + 2*l] | uint32_t(p[35 + 2*l]) << 8;
                    a[2] = a[3] = 0;
                    for (unsigned k = 0; k < 16; ++k) a[2 + k%2] |= ((signs >> k) & 1u) << (7 - k/2);
                    dst[o.b] = ((p[66+s] >> (4*j)) & 15u) | (((p[74+s] >> (4*j)) & 15u) << 4);
                } else {
                    const auto* aux = p + (fmt == 18u ? 66 + 4*s : 6 + 8*s);
                    const uint32_t h = aux[0] | uint32_t(aux[1]) << 8 | uint32_t(aux[2]) << 16 | uint32_t(aux[3]) << 24;
                    const uint32_t code = ((h >> (14*j)) & 16383u) | (((h >> (28 + 2*j)) & 3u) << 14);
                    const auto* q = p + 2 + 8*s + (fmt == 18u ? 4 : 2)*j;
                    a[0] = q[0]; a[1] = q[1];
                    if (fmt == 18u) { a[2] = q[2]; a[3] = q[3]; }
                    uint8_t* z = fmt == 18u ? dst + o.b : a + 2;
                    z[0] = uint8_t(code); z[1] = uint8_t(code >> 8);
                }
            }
            continue;
        }
        const uint8_t *qs = p + 2, *qh = p + 66, *sg = p + 74, *sc = p + 106;
        const ExpOff o0 = exp_off(fmt, nb, i, 0);
        uint8_t* h = dst + o0.h;
        for (uint32_t k = 0; k < 4u; ++k) {  // lane l reads 4 bytes at 3 * (l >> 2): index bits at 4 * (l & 3), scale at 16 + 4 * (l >> 1 & 1)
            h[3u * k] = qh[2u * k];
            h[3u * k + 1u] = qh[2u * k + 1u];
            h[3u * k + 2u] = sc[k];
        }
        h[12] = p[0];
        h[13] = p[1];
        for (uint32_t l = 0; l < 16u; ++l) {
            const uint32_t s = uint32_t(sg[2u * l]) | uint32_t(sg[2u * l + 1u]) << 8;
            uint32_t A = uint32_t(qs[4u * l]) | uint32_t(qs[4u * l + 1u]) << 16;
            for (uint32_t k = 0; k < 8u; ++k) A |= ((s >> (2u * k)) & 1u) << (15u - k) | ((s >> (2u * k + 1u)) & 1u) << (31u - k);
            const ExpOff o = exp_off(fmt, nb, i, l);
            for (uint32_t k = 0; k < 4u; ++k) dst[o.a + k] = uint8_t(A >> (8u * k));
            dst[o.b] = qs[4u * l + 2u];
            dst[o.b + 1u] = qs[4u * l + 3u];
        }
    }
}
// dst is the beginning of the expert, NOT the beginning of the row.
inline void pack_exp_plane(uint8_t* dst, const uint8_t* raw, uint32_t nb, uint32_t fmt, uint32_t row) {
    const auto p = exp_plane(fmt, nb);
    uint8_t tmp[kGuBlocks * 136];
    pack_exp_unit(tmp, raw, nb, fmt);
    __builtin_memcpy(dst + p.at(row, 0), tmp, p.primary);
    __builtin_memcpy(dst + p.at(row, p.primary), tmp + p.primary, p.tail);
}
#endif
}  // namespace vegajet::hy41
