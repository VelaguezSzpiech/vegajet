// SPDX-License-Identifier: AGPL-3.0-only
// Expert down, one row, in tiles of 64 rows (one lane = one row) with the PRODUCTS AND THE ORDER OF ADDITIONS of vj_hy41_exp_row1.hip: the same bits.
// Layout, winner of a tile and buffers: idea of lane balance (vj_hy41_down_s64). Here the products stay v_dot2 on two FP16 parts of the input, and the sums
// follow the old tree: 16 columns a term, 16 terms a block of 256 (pairs), 4 blocks in sequence (two experts), then the pairs of experts as a tree.
#pragma once
#include "ops/kernels/hy41/vj_hy41_gu_lut_abi.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kDownX64Abi = 0x58363444u, kDownX64Tiles = 24u, kDownX64Groups = 768u, kDownX64Threads = 128u;     // group: tile + 24 * (block + 2 * place)
constexpr uint32_t kDownX64PartBytes = kDownX64Tiles * 32u * 64u * 4u, kDownX64SyncBytes = 256u;                      // sync: zero before the first step, zero after every launch
struct alignas(8) DownX64Args {
    uint64_t w, ids, wt, a;          // packed experts at e * stride; u32[16]; f32[16]; f32[16][512]
    uint64_t part, sync, out;        // f32[24][32][64]; u32[24]; f32[1536]
    uint32_t stride, abi;
};
static_assert(sizeof(DownX64Args) == 64);
constexpr uint32_t down_x64_tile(uint32_t fmt) { return 64u * gu_lut_bb(fmt); }
constexpr uint32_t down_x64_stride(uint32_t fmt) { return 2u * kDownX64Tiles * down_x64_tile(fmt); }                  // the bytes of the file, not one more
inline const char* down_x64_kernel(uint32_t fmt) { return fmt == 23u ? "vj_hy41_down_x64_23" : fmt == 21u ? "vj_hy41_down_x64_21" : fmt == 18u ? "vj_hy41_down_x64_18" : nullptr; }
// Gate and up of one format: 12 blocks of 256 columns for 64 results. Packed [block 0..5][gate tiles 0..7 | up tiles 0..7].
constexpr uint32_t kGuX64Abi = 0x58363447u, kGuX64Waves = 1536u, kGuX64PartBytes = 16u * 8u * 3072u, kGuX64SyncBytes = 512u;
struct alignas(8) GuX64Args {
    uint64_t w, ids, u;              // u32[16]; f32[1536]
    uint64_t part, sync, a;          // f32[128][12][64]; u32[128]; f32[16][512]
    uint32_t stride; float clamp; uint32_t abi, pad;
};
static_assert(sizeof(GuX64Args) == 64);
constexpr uint32_t gu_x64_stride(uint32_t fmt) { return 6u * 16u * 64u * gu_lut_bb(fmt); }
#if !defined(__HIP__)
// 64 rows of one block. As pack_gu_row64_tile; in IQ4_XS byte j of 16 holds weights 2 j (low) and 2 j + 1 (high) of its 32, so that a byte is one v_dot2.
inline void pack_x64_tile(uint8_t* dst, const uint8_t* raw, uint32_t row_stride, uint32_t fmt) {
    pack_gu_row64_tile(dst, raw, row_stride, fmt);
    if (fmt != 23u) return;
    for (uint32_t r = 0; r < 64u; ++r) for (uint32_t g = 0; g < 8u; ++g) for (uint32_t j = 0; j < 16u; ++j) {
        const uint8_t* p = raw + size_t(r) * row_stride + 8u + g * 16u + 2u * (j & 7u);
        const uint32_t s = j & 8u ? 4u : 0u;
        dst[512u + g * 1024u + (j >> 2) * 256u + r * 4u + (j & 3u)] = uint8_t(((p[0] >> s) & 15u) | ((p[1] >> s) & 15u) << 4);
    }
}
inline void pack_down_x64_expert(uint8_t* dst, const uint8_t* raw, uint32_t fmt) {
    const uint32_t bb = gu_lut_bb(fmt), tb = down_x64_tile(fmt);
    for (uint32_t b = 0; b < 2u; ++b) for (uint32_t t = 0; t < kDownX64Tiles; ++t)
        pack_x64_tile(dst + size_t(b * kDownX64Tiles + t) * tb, raw + (size_t(t) * 64u * 2u + b) * bb, 2u * bb, fmt);
}
inline const char* gu_x64_kernel(uint32_t gate, uint32_t up) {      // layer 15 has two formats and keeps its kernel
    return gate != up ? nullptr : gate == 23u ? "vj_hy41_gu_x64_23" : gate == 21u ? "vj_hy41_gu_x64_21" : gate == 18u ? "vj_hy41_gu_x64_18" : gate == 22u ? "vj_hy41_gu_x64_22" : gate == 16u ? "vj_hy41_gu_x64_16" : nullptr;
}
inline void pack_gu_x64_expert(uint8_t* dst, const uint8_t* gate, const uint8_t* up, uint32_t fmt) {
    const uint32_t bb = gu_lut_bb(fmt), tb = 64u * bb;
    for (uint32_t b = 0; b < 6u; ++b) for (uint32_t t = 0; t < 16u; ++t)
        pack_x64_tile(dst + size_t(b * 16u + t) * tb, (t < 8u ? gate : up) + (size_t(t & 7u) * 64u * 6u + b) * bb, 6u * bb, fmt);
}
template <class Need> inline bool down_x64_spans(const DownX64Args& a, uint32_t fmt, uint32_t experts, uint32_t gx, uint32_t block, Need need) {
    return a.abi == kDownX64Abi && down_x64_kernel(fmt) && a.stride == down_x64_stride(fmt) && gx == kDownX64Groups && block == kDownX64Threads && !(a.sync % 4u) &&
           need(a.w, uint64_t(experts) * a.stride, "down weights") && need(a.ids, 64ull, "ids") && need(a.wt, 64ull, "weights of the experts") && need(a.a, 16ull * 512u * 4u, "a") &&
           need(a.part, uint64_t(kDownX64PartBytes), "partial sums") && need(a.sync, uint64_t(kDownX64SyncBytes), "counters") && need(a.out, 1536ull * 4u, "out");
}
#endif
}  // namespace vegajet::hy41
