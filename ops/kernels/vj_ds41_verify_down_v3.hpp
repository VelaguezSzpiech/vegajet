// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace vjverify::downv3 {
inline constexpr uint32_t kRows = 32, kDim = 5120, kThreads = 256, kGrid = kDim / kRows;
inline constexpr uint32_t kRouted = 6, kSlots = kRouted + 1, kBlocks = 24;
inline constexpr const char* kM4Symbol = "vj_verify_down_gemv_v3_m4";
inline constexpr const char* kM6Symbol = "vj_verify_down_gemv_v3_m6";
inline constexpr uint32_t kM4KernargBytes = 112, kM6KernargBytes = 112;
inline constexpr const char* kObjects[] = {"vj_ds41_verify_down_m4_v3.hsaco", "vj_ds41_verify_down_m6_v3.hsaco"};

struct Args {
    uint64_t down_img, expert_stride, sh_down_img;
    uint64_t eaq, eas, easum, idx, w, status, partial;
    uint32_t M, experts;
    uint32_t coprune_flags, coprune_kmin, coprune_max_unique;
    float coprune_wmin;
    uint64_t commit;  // AcceptMoE f32[M] commitment weights
};
static_assert(sizeof(Args) == kM4KernargBytes && sizeof(Args) == kM6KernargBytes);
static_assert(offsetof(Args, coprune_wmin) == offsetof(Args, coprune_flags) + 12);
static_assert(offsetof(Args, commit) == offsetof(Args, coprune_wmin) + 4);
constexpr uint64_t partial_bytes(uint32_t M) { return uint64_t(M) * kDim * sizeof(float); }

#if defined(__HIP__) || defined(__HIPCC__)
#define VJ_D3_HD __host__ __device__ __forceinline__
#else
#define VJ_D3_HD inline
#endif
// The low seven bits are the original slot mask, including repeated slots
// within one token. The first active slot supplies the activation for all.
VJ_D3_HD uint16_t owner(uint32_t token, uint32_t slots) { return (token << 7) | slots; }
VJ_D3_HD uint32_t token_of(uint16_t own) { return own >> 7; }
VJ_D3_HD uint32_t slots_of(uint16_t own) { return own & 127u; }
VJ_D3_HD uint32_t first_slot(uint16_t own) { return __builtin_ctz(slots_of(own)); }
VJ_D3_HD uint32_t activation_slot(uint16_t own) { return token_of(own) * kSlots + first_slot(own); }
// Pack one owner per set token into increasing token order, independently
// from the order of its slots. Wave 0 runs this on the per-expert ballot.
VJ_D3_HD uint32_t compact(uint64_t pairs, uint32_t m, uint16_t* owners) {
    const uint32_t slots = static_cast<uint32_t>(pairs >> (kRouted * m)) & 63u;
    const uint64_t starts = 0x41041041ull;  // low bits of the six 6-bit token fields
    pairs |= pairs >> 1;
    pairs |= pairs >> 2;
    pairs |= pairs >> 2;  // 0..5, never carry across from the next token's first slot
    const uint32_t active = static_cast<uint32_t>(pairs & starts);
    const uint32_t before = m ? active & ((1u << (kRouted * m)) - 1u) : 0u;
    if (slots) owners[__builtin_popcount(before)] = owner(m, slots);
    return __builtin_popcount(active);
}
#undef VJ_D3_HD
} // namespace vjverify::downv3
