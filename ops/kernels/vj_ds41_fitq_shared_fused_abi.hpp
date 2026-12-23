// SPDX-License-Identifier: AGPL-3.0-only
// Host + device ABI for the opt-in fused shared-expert verify path
// (VJ_DS41_SHARED_COMBINE_FUSED=1, ops/kernels/vj_ds41_fitq_shared_fused.hip).
//
// The fused shared GU kernel replaces the pair
//   vj_ds41_fitq_w4_pack + vj_ds41_fitq_w4_gu_act{, _retile}
// with one launch: it quantises the FFN activation x (fp32 [m][5120]) into a padded
// 48-byte-per-block LDS image and streams the shared W4 gate/up image ONCE per
// 32-row inter-block, reusing each weight block across the token group. Outputs are
// the same token-strided eaq/eas/easum shared-slot (slot 6) frame bytes as the
// baseline, so the combine kernel is a drop-in consumer and parity is bit-exact.
//
// The fused combine kernel (vj_ds41_fitq_shared_combine_m6 / _m12) keeps the existing
// 256-byte vjds41spec::K7DownArgs ABI and replaces vj_ds41_fitq_w4_combine: it stages
// the shared Q8 activation in a padded 48-byte-per-block LDS image, preloads each
// row's three W4 weight blocks once for ALL tokens, and emits the same routed+shared
// combine with the identical k7_combine7 order and sticky status atomics.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace vjfitqshared {

// Fused shared GU + SwiGLU + Q8 activation frame (replaces pack + w4_gu_act).
// 6 u64 pointers + 4 32-bit words + f32 + pad = 72 bytes (8-byte aligned).
struct alignas(8) GuFusedArgs {
    uint64_t gate, up;          // shared expert W4 row-interleaved images (2880 B/row: 2560 codes + 160 f16 scales)
    uint64_t x;                 // fp32 [m][5120] input, token stride 5120 floats (20480 B)
    uint64_t eaq, eas, easum;   // token-strided shared-slot outputs: eaq 7*768 B, eas/easum 7*24*4 B per token
    uint32_t m;                 // total tokens 1..12
    uint32_t group;             // tokens per workgroup 1..6 (host picks; kernel symbol matches)
    uint32_t dim, inter;        // fixed 5120 x 768 (checked by the kernel; otherwise the kernel returns)
    float limit;                // SwiGLU clamp L > 0
    uint32_t reserved;
};
static_assert(sizeof(GuFusedArgs) == 72 && offsetof(GuFusedArgs, m) == 48 &&
              offsetof(GuFusedArgs, group) == 52 && offsetof(GuFusedArgs, dim) == 56 &&
              offsetof(GuFusedArgs, inter) == 60 && offsetof(GuFusedArgs, limit) == 64,
              "GuFusedArgs ABI");

inline constexpr uint32_t kDim = 5120, kInter = 768, kSlots = 7;
inline constexpr uint32_t kGroups = kInter / 32;          // 24 inter blocks
inline constexpr uint32_t kKBlocks = kDim / 32;           // 160 K blocks
inline constexpr uint32_t kRowStride = 2880;              // shared W4 output row bytes
inline constexpr uint32_t kDownRowStride = 432;           // shared W4 down row bytes (384 codes + 24 f16 scales)
inline constexpr uint32_t kActBlockWords = 12;            // 48 B padded Q8 block: 8 code words + f32 scale + i32 sum + 2 pad
inline constexpr uint32_t kGuMaxT = 6;                    // max tokens per fused GU workgroup
inline constexpr uint32_t kCombineMaxM6 = 6, kCombineMaxM12 = 12;

// Opt-in object / kernel identities (VJ_DS41_SHARED_COMBINE_FUSED=1). The eight
// kernels are split across three code objects so each .text section stays below
// the 16 KiB L1I/compiler-gate ceiling: T=1..4 GU, T=5..6 GU, and the combines.
inline constexpr const char* kGuLoObject = "vj_ds41_fitq_shared_gu_lo.hsaco";
inline constexpr const char* kGuHiObject = "vj_ds41_fitq_shared_gu_hi.hsaco";
inline constexpr const char* kCombineObject = "vj_ds41_fitq_shared_combine.hsaco";
inline constexpr const char* kGuFusedPrefix = "vj_ds41_fitq_shared_gu_fused_t";
inline constexpr const char* kCombineM6 = "vj_ds41_fitq_shared_combine_m6";
inline constexpr const char* kCombineM12 = "vj_ds41_fitq_shared_combine_m12";
inline constexpr const char* gu_fused_symbol(uint32_t t) {
    switch (t) {
        case 1: return "vj_ds41_fitq_shared_gu_fused_t1";
        case 2: return "vj_ds41_fitq_shared_gu_fused_t2";
        case 3: return "vj_ds41_fitq_shared_gu_fused_t3";
        case 4: return "vj_ds41_fitq_shared_gu_fused_t4";
        case 5: return "vj_ds41_fitq_shared_gu_fused_t5";
        case 6: return "vj_ds41_fitq_shared_gu_fused_t6";
        default: return nullptr;
    }
}
inline constexpr const char* shared_combine_symbol(uint32_t m) { return m <= kCombineMaxM6 ? kCombineM6 : kCombineM12; }

// Host->kernel token-group plan: grid_y groups, tokens per group = ceil(m/grid_y),
// token index of blockIdx.y * T. M<=6 keeps one group (single shared weight pass);
// M>6 splits into two groups so the grid reaches 48 1024-thread workgroups.
inline uint32_t gu_group(uint32_t m, uint32_t* grid_y) {
    uint32_t g = m <= 6u ? 1u : 2u;
    if (grid_y) *grid_y = g;
    return (m + g - 1u) / g;
}

}  // namespace vjfitqshared
