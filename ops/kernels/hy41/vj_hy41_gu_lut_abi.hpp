// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash routed experts Gate+Up (one row): Multi-expert shared T(u) Butterfly-LUT in LDS
// + 64-row-coalesced zero-extra-byte layout + wait-free deterministic superblock-chunk reduce & SwiGLU.
//
// Key structural win: ALL 16 active experts and BOTH Gate & Up share the exact same input vector u[0..1535].
// By assigning 1 WG (256 threads = 4 waves64 = 128 Gate + 128 Up rows) to E=8 or E=16 experts over one
// sub-block slice (g_per_wg = 2 for E=8 -> 24 chunks, G=192; g_per_wg = 1 for E=16 -> 48 chunks, G=192),
// each T(u) LUT is built ONCE and amortized over 2,048 or 4,096 rows (8x-16x fewer LUT builds & barriers!).
#pragma once
#include <stdint.h>
#include <cstring>

namespace vegajet::hy41 {

constexpr uint32_t kGuLutAbi = 0x47554C55u;  // "GULU"
constexpr uint32_t kGuLutTileRows = 64u;     // 1 wave64 = 64 rows coalesced
constexpr uint32_t kGuLutHalfTiles = 8u;     // 8 tiles x 64 = 512 rows Gate, 8 tiles Up
constexpr uint32_t kGuLutSbs = 6u;           // 6 superblocks x 256 = 1536 cols
constexpr uint32_t kGuLutMaxChunks = 48u;    // 6 superblocks x 8 sub-blocks of 32 weights
constexpr uint32_t kGuLutPartBytes = kGuLutMaxChunks * 16u * 1024u * 4u;  // 3,145,728 B (3.0 MiB, L2-hot)
constexpr uint32_t kGuLutSyncBank = 128u;    // up to 16 slots x 8 paired tiles = 128 counters per parity bank
constexpr uint32_t kGuLutSyncBytes = 256u * 4u;  // 1024 B (2 alternating banks, self-clearing)

struct alignas(8) GuLutArgs {
    uint64_t w;       // packed Gate+Up expert weights, expert e at e * stride
    uint64_t ids;     // u32[16]
    uint64_t u;       // f32[1536]
    uint64_t part;    // f32[chunks][16][1024] scratch (1.5 MiB for 24 chunks, 3.0 MiB for 48 chunks)
    uint64_t a;       // f32[16][512] final SwiGLU output
    uint64_t sync;    // u32[128] (2 parity banks of 64, zeroed once)
    uint32_t stride;  // bytes per expert (6 * (512*bb_g + 512*bb_u))
    float clamp;
    uint32_t experts_per_wg;  // 8 (chunks=24, G=192) or 16 (chunks=48, G=192)
    uint32_t epoch;           // monotonic counter >= 1
    uint32_t abi;             // kGuLutAbi
};
static_assert(sizeof(GuLutArgs) == 72);

constexpr uint32_t gu_lut_bb(uint32_t fmt) {
    return fmt == 23u ? 136u : fmt == 21u ? 110u : fmt == 18u ? 98u : fmt == 22u ? 82u : fmt == 16u ? 66u : 0u;
}
constexpr uint32_t gu_lut_tile_bytes(uint32_t fmt) { return kGuLutTileRows * gu_lut_bb(fmt); }
constexpr uint32_t gu_lut_sb_bytes(uint32_t gf, uint32_t uf) {
    return kGuLutHalfTiles * gu_lut_tile_bytes(gf) + kGuLutHalfTiles * gu_lut_tile_bytes(uf);
}
constexpr uint32_t gu_lut_expert_stride(uint32_t gf, uint32_t uf) { return kGuLutSbs * gu_lut_sb_bytes(gf, uf); }

#if !defined(__HIP__)
inline void pack_gu_lut_tile(uint8_t* dst, const uint8_t* raw_rows, uint32_t row_stride, uint32_t fmt) {
    if (fmt == 22u) {
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint8_t* p = raw_rows + size_t(r) * row_stride;
            std::memcpy(dst + r * 2u, p, 2);
            for (uint32_t g = 0; g < 8u; ++g) {
                uint8_t* gp = dst + 128u + g * 640u;
                std::memcpy(gp + r * 4u, p + 2u + g * 4u, 4);
                std::memcpy(gp + 256u + r * 4u, p + 34u + g * 4u, 4);
                gp[512u + r * 2u] = p[66u + g];
                gp[512u + r * 2u + 1u] = p[74u + g];
            }
        }
    } else if (fmt == 16u) {
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint8_t* p = raw_rows + size_t(r) * row_stride;
            std::memcpy(dst + r * 2u, p, 2);
            for (uint32_t g = 0; g < 8u; ++g) {
                uint8_t* gp = dst + 128u + g * 512u;
                std::memcpy(gp + r * 4u, p + 2u + g * 8u, 4);
                std::memcpy(gp + 256u + r * 4u, p + 6u + g * 8u, 4);
            }
        }
    } else if (fmt == 18u) {
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint8_t* p = raw_rows + size_t(r) * row_stride;
            std::memcpy(dst + r * 2u, p, 2);
            for (uint32_t g = 0; g < 8u; ++g) {
                uint8_t* gp = dst + 128u + g * 768u;
                std::memcpy(gp + r * 4u, p + 2u + g * 8u, 4);
                std::memcpy(gp + 256u + r * 4u, p + 6u + g * 8u, 4);
                std::memcpy(gp + 512u + r * 4u, p + 66u + g * 4u, 4);
            }
        }
    } else if (fmt == 21u) {
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint8_t* p = raw_rows + size_t(r) * row_stride;
            std::memcpy(dst + r * 2u, p, 2);
            std::memcpy(dst + 128u + r * 4u, p + 106u, 4);
            std::memcpy(dst + 384u + r * 4u, p + 66u, 4);
            std::memcpy(dst + 640u + r * 4u, p + 70u, 4);
            for (uint32_t g = 0; g < 8u; ++g) {
                uint8_t* gp = dst + 896u + g * 768u;
                std::memcpy(gp + r * 4u, p + 2u + g * 8u, 4);
                std::memcpy(gp + 256u + r * 4u, p + 6u + g * 8u, 4);
                std::memcpy(gp + 512u + r * 4u, p + 74u + g * 4u, 4);
            }
        }
    } else if (fmt == 23u) {
        // Pack each 32-weight sub-block as 4 contiguous 4-byte streams across 64 rows:
        //   q0[64] (256B), q1[64] (256B), q2[64] (256B), q3[64] (256B) -> 100% coalesced 4-byte dword loads, ZERO 2x cache-line over-read!
        for (uint32_t r = 0; r < 64u; ++r) {
            const uint8_t* p = raw_rows + size_t(r) * row_stride;
            std::memcpy(dst + r * 2u, p, 2);
            std::memcpy(dst + 128u + r * 2u, p + 2u, 2);
            std::memcpy(dst + 256u + r * 4u, p + 4u, 4);
            for (uint32_t g = 0; g < 8u; ++g) {
                uint8_t* gp = dst + 512u + g * 1024u;
                std::memcpy(gp +   0u + r * 4u, p + 8u + g * 16u +  0u, 4);
                std::memcpy(gp + 256u + r * 4u, p + 8u + g * 16u +  4u, 4);
                std::memcpy(gp + 512u + r * 4u, p + 8u + g * 16u +  8u, 4);
                std::memcpy(gp + 768u + r * 4u, p + 8u + g * 16u + 12u, 4);
            }
        }
    }
}

inline void pack_gu_lut_expert(uint8_t* dst, const uint8_t* raw_gate, const uint8_t* raw_up, uint32_t gf, uint32_t uf) {
    const uint32_t gbb = gu_lut_bb(gf), ubb = gu_lut_bb(uf);
    const uint32_t g_rstride = 6u * gbb, u_rstride = 6u * ubb;
    const uint32_t g_tb = gu_lut_tile_bytes(gf), u_tb = gu_lut_tile_bytes(uf);
    const uint32_t sb_bytes = gu_lut_sb_bytes(gf, uf);
    for (uint32_t sb = 0; sb < kGuLutSbs; ++sb) {
        uint8_t* sbp = dst + size_t(sb) * sb_bytes;
        for (uint32_t t = 0; t < kGuLutHalfTiles; ++t) {
            pack_gu_lut_tile(sbp + size_t(t) * g_tb,
                             raw_gate + size_t(t * 64u) * g_rstride + size_t(sb) * gbb, g_rstride, gf);
        }
        uint8_t* up_base = sbp + size_t(kGuLutHalfTiles) * g_tb;
        for (uint32_t t = 0; t < kGuLutHalfTiles; ++t) {
            pack_gu_lut_tile(up_base + size_t(t) * u_tb,
                             raw_up + size_t(t * 64u) * u_rstride + size_t(sb) * ubb, u_rstride, uf);
        }
    }
}

inline uint32_t perm_sg32_fdot2(uint32_t raw_sg) {
    uint32_t out = 0u;
    for (uint32_t k = 0; k < 16u; ++k) {
        if ((raw_sg >> (2u * k)) & 1u) out |= 1u << (15u - k);
        if ((raw_sg >> (2u * k + 1u)) & 1u) out |= 1u << (31u - k);
    }
    return out;
}

// Same 64-row coalesced zero-extra-byte layout as pack_gu_lut_expert, with 32-bit sign words
// pre-permuted for single-shift v_bfi_b32 in Scalar-X v_dot2_f32_f16 (GuRow64).
inline void pack_gu_row64_tile(uint8_t* dst, const uint8_t* raw_rows, uint32_t row_stride, uint32_t fmt) {
    pack_gu_lut_tile(dst, raw_rows, row_stride, fmt);
    if (fmt == 22u) {
        for (uint32_t g = 0; g < 8u; ++g) {
            uint8_t* sgp = dst + 128u + g * 640u + 256u;
            for (uint32_t r = 0; r < 64u; ++r) {
                uint32_t v; std::memcpy(&v, sgp + r * 4u, 4);
                v = perm_sg32_fdot2(v);
                std::memcpy(sgp + r * 4u, &v, 4);
            }
        }
    } else if (fmt == 21u) {
        for (uint32_t g = 0; g < 8u; ++g) {
            uint8_t* sgp = dst + 896u + g * 768u + 512u;
            for (uint32_t r = 0; r < 64u; ++r) {
                uint32_t v; std::memcpy(&v, sgp + r * 4u, 4);
                v = perm_sg32_fdot2(v);
                std::memcpy(sgp + r * 4u, &v, 4);
            }
        }
    }
}

inline void pack_gu_row64_expert(uint8_t* dst, const uint8_t* raw_gate, const uint8_t* raw_up, uint32_t gf, uint32_t uf) {
    const uint32_t gbb = gu_lut_bb(gf), ubb = gu_lut_bb(uf);
    const uint32_t g_rstride = 6u * gbb, u_rstride = 6u * ubb;
    const uint32_t g_tb = gu_lut_tile_bytes(gf), u_tb = gu_lut_tile_bytes(uf);
    const uint32_t sb_bytes = gu_lut_sb_bytes(gf, uf);
    for (uint32_t sb = 0; sb < kGuLutSbs; ++sb) {
        uint8_t* sbp = dst + size_t(sb) * sb_bytes;
        for (uint32_t t = 0; t < kGuLutHalfTiles; ++t) {
            pack_gu_row64_tile(sbp + size_t(t) * g_tb,
                               raw_gate + size_t(t * 64u) * g_rstride + size_t(sb) * gbb, g_rstride, gf);
        }
        uint8_t* up_base = sbp + size_t(kGuLutHalfTiles) * g_tb;
        for (uint32_t t = 0; t < kGuLutHalfTiles; ++t) {
            pack_gu_row64_tile(up_base + size_t(t) * u_tb,
                               raw_up + size_t(t * 64u) * u_rstride + size_t(sb) * ubb, u_rstride, uf);
        }
    }
}
#endif
}  // namespace vegajet::hy41
