// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "vj_ds41_spec_abi.hpp"

namespace vjds41verifyattn {
inline constexpr uint32_t kSlots = 128u, kWinBytes = 528u;
inline constexpr const char* kRopeRingMSymbol = "vj_ds41_verify_rope_ring_m";
inline constexpr const char* kCsaAttnMSymbol = "vj_ds41_verify_csa_attn_m";
inline constexpr const char* kRopeRingLongMSymbol = "vj_ds41_verify_rope_ring_long_m";
inline constexpr uint32_t kRopeRingLongMKernargBytes = 256;
inline constexpr const char* kCsaSplitKvMSymbol = "vj_ds41_verify_csa_splitkv_m";
inline constexpr const char* kCsaSplitKvReduceMSymbol = "vj_ds41_verify_csa_splitkv_reduce_m";
inline constexpr const char* kCsaMSharedM4Symbol = "vj_ds41_verify_csa_mshared_m4";
inline constexpr const char* kCsaMSharedM6Symbol = "vj_ds41_verify_csa_mshared_m6";
inline constexpr const char* kCsaMSharedM4Object = "vj_ds41_verify_csa_mshared_m4.hsaco";
inline constexpr const char* kCsaMSharedM6Object = "vj_ds41_verify_csa_mshared_m6.hsaco";
inline constexpr const char* kCsaV2Symbol = "vj_ds41_verify_csa_v2";
inline constexpr const char* kCsaV2ReduceSymbol = "vj_ds41_verify_csa_v2_reduce";
inline constexpr const char* kCsaV2Object = "vj_ds41_verify_csa_v2.hsaco";
inline constexpr uint32_t kCsaV2KernargBytes = 176;
inline constexpr uint32_t kCsaV2ReduceKernargBytes = 176;
inline constexpr uint32_t kRopeRingMKernargBytes = 240;
inline constexpr uint32_t kCsaAttnMKernargBytes = 160;

struct alignas(16) RopeRingMArgs {
    // One scalar row's geometry. start_pos is pos0; rope.pos[t] is a signed
    // position delta encoded modulo 2^32 (0 or 1 - compression ratio).
    vjds41spec::RopeRingFusedArgs ring;
    uint32_t x_stride[vjds41spec::kRopeMultiMax]; // bytes between verify rows of each task
};
struct alignas(16) RopeRingLongMArgs {
    RopeRingMArgs rope;
    uint64_t undo, reserved;
};
static_assert(sizeof(RopeRingLongMArgs) == kRopeRingLongMKernargBytes && offsetof(RopeRingLongMArgs, undo) == 240);
struct alignas(16) CsaAttnMArgs {
    vjds41spec::MlaLatentArgs csa; // pos is pos0, OS unused; cmp is shared, read-only
    uint64_t undo; // undo[j] holds the pre-window image of slot (pos0 + j) % 128, if overwritten
    uint32_t q_stride, out_stride, sel_stride;   // byte strides, sel_stride=0 for dummy selection
    uint32_t ultra_short;                       // short scalar path clears only touched wo_a groups
};
// The partial grid is (local_heads, wph, M); the reduce grid is (local_heads, 1, M).
// For rows before the scalar cut, only y=0 runs and the reducer reads only that slot.
inline constexpr uint32_t kMaxWph = 4, kMaxHeads = 64, kMaxRows = 12;
inline constexpr uint32_t kCsaSplitKvMKernargBytes = 176;
inline constexpr uint32_t kCsaSplitKvReduceMKernargBytes = 176;
inline constexpr uint32_t kCsaMSharedMKernargBytes = 176;
inline constexpr uint32_t kCsaMSharedM4KernargBytes = 176;
inline constexpr uint32_t kCsaMSharedM6KernargBytes = 176;
struct alignas(16) CsaSplitKvMArgs {
    CsaAttnMArgs attn;  // csa.os is the per-rank verify scratch; not the scalar barrier workspace
    uint32_t wph;
    uint32_t reserved[3];
};
struct alignas(16) CsaMSharedMArgs {
    CsaAttnMArgs attn;  // csa.pos is pos0; q_stride/out_stride/sel_stride are per-token byte strides
    uint32_t M;         // number of verify rows (2..4 for m4 object, 5..6 for m6 object)
    uint32_t reserved[3];
};
// V2 shared-KV verify attention: one workgroup per (head, split) with M token
// waves (blockDim = M*64), fixed 4 splits, csa.os = per-rank partial workspace.
struct alignas(16) CsaV2MArgs {
    CsaAttnMArgs attn;
    uint32_t M, wph, reserved[2];
};
struct alignas(16) CsaPartial {
    float acc[512], max, sum;
};
constexpr uint64_t partial_bytes(uint32_t M) {
    return uint64_t(M) * kMaxHeads * kMaxWph * sizeof(CsaPartial);
}
constexpr uint32_t partial_slot(uint32_t m, uint32_t lh, uint32_t local, uint32_t wph, uint32_t sp) {
    return (m * lh + local) * wph + sp;
}
static_assert(sizeof(CsaSplitKvMArgs) == kCsaSplitKvMKernargBytes &&
              sizeof(CsaSplitKvMArgs) == kCsaSplitKvReduceMKernargBytes &&
              offsetof(CsaSplitKvMArgs, attn) == 0 && offsetof(CsaSplitKvMArgs, wph) == kCsaAttnMKernargBytes);
static_assert(sizeof(CsaMSharedMArgs) == kCsaMSharedMKernargBytes &&
              offsetof(CsaMSharedMArgs, attn) == 0 && offsetof(CsaMSharedMArgs, M) == kCsaAttnMKernargBytes);
static_assert(sizeof(CsaV2MArgs) == kCsaV2KernargBytes && offsetof(CsaV2MArgs, attn) == 0 &&
              offsetof(CsaV2MArgs, M) == kCsaAttnMKernargBytes &&
              offsetof(CsaV2MArgs, wph) == kCsaAttnMKernargBytes + 4);
static_assert(sizeof(CsaPartial) == 2064 && offsetof(CsaPartial, max) == 2048);
static_assert(sizeof(RopeRingMArgs) == kRopeRingMKernargBytes && offsetof(RopeRingMArgs, x_stride) == 208);
static_assert(sizeof(CsaAttnMArgs) == kCsaAttnMKernargBytes && offsetof(CsaAttnMArgs, undo) == 128);
}  // namespace vjds41verifyattn
