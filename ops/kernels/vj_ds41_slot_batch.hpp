// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in VJ_DS41_MULTISLOT_BATCH_OPT=1 slot-aware batched decode ABIs.
//
// A committed multi-slot decode batch packs one independent root row per
// sequence slot.  Rows therefore have per-row sequence positions and per-row
// persistent KV slot bases, which the linear M-token verify ABIs cannot
// express (they assume pos0 + m and one shared KV base).  These compact
// descriptors carry per-row positions and slot ids plus the linear byte
// strides of the packed token-local arena.  Every descriptor fits inside the
// 288 B BatchDispatch inline kernarg.
#pragma once

#include "ops/kernels/vj_ds41_verify_idx.hpp"
#include "ops/kernels/vj_ds41_verify_attn_abi.hpp"
#include <stdint.h>

namespace vjslot {
inline constexpr uint32_t kMaxRows = 12u;

inline constexpr const char* kSlotRopeSymbol = "vj_ds41_slot_rope_m";
inline constexpr const char* kSlotCsaAttnSymbol = "vj_ds41_slot_csa_attn_m";
inline constexpr const char* kSlotPoolSymbol = "vj_ds41_slot_pool_m";
inline constexpr const char* kSlotFp4Symbol = "vj_ds41_slot_fp4_row_fast_m";
inline constexpr const char* kSlotIkeyMx4WriteSymbol = "vj_ds41_slot_ikey_mx4_write_m";
inline constexpr const char* kSlotIdxScoreSymbol = "vj_ds41_slot_idx_score_m";
inline constexpr const char* kSlotIdxScoreMx4Symbol = "vj_ds41_slot_idx_score_mx4_m";
inline constexpr const char* kSlotIdxSelectSymbol = "vj_ds41_slot_idx_select_fast_m";

inline constexpr const char* kSlotAttnObject = "vj_ds41_verify_slot_attn_m.hsaco";
inline constexpr const char* kSlotRopeObject = "vj_ds41_verify_slot_rope_m.hsaco";
inline constexpr const char* kSlotIdxObject = "vj_ds41_verify_slot_idx_m.hsaco";
inline constexpr const char* kSlotIdxSelectObject = "vj_ds41_verify_slot_idx_select_m.hsaco";

inline constexpr const char* kSlotSymbols[] = {
    kSlotRopeSymbol, kSlotCsaAttnSymbol, kSlotPoolSymbol, kSlotFp4Symbol, kSlotIkeyMx4WriteSymbol, kSlotIdxScoreSymbol,
    kSlotIdxScoreMx4Symbol, kSlotIdxSelectSymbol,
};

// Rope-tail + fp32->bf16->ring write over one root row per sequence slot.
// x[t]/table[t] are row-0 addresses; x_stride[t] advances the packed token
// arena row.  ring_dst_base/ring_dst_stride select the row's persistent ring.
// pos_delta[t] is the constant task offset (e.g. 1 - compression ratio).
struct alignas(16) SlotRopeArgs {
    uint64_t x[5];
    uint64_t table[5];
    uint64_t ring_dst_base;
    uint64_t ring_dst_stride;
    uint64_t slot_packed;  // 4 bits per row, low nibble = row 0
    uint32_t rows[5];
    uint32_t dim[5];
    uint32_t x_stride[5];
    int32_t pos_delta[5];
    int32_t sign[5];
    uint32_t n, ring_task, ring_slots, D, fmt, M;
    uint32_t pos[kMaxRows];
};
static_assert(sizeof(SlotRopeArgs) <= 288 && sizeof(SlotRopeArgs) % 16 == 0, "SlotRopeArgs");

// Slot-aware CSA attention (non-split / Split-KV).  attn.csa is the row-0
// scalar image; q_stride/out_stride/sel_stride advance the packed row,
// win_stride/cmp_stride advance a slot's persistent KV slice, slot[m] picks
// the slice and pos[m] the row's absolute token position.  attn.csa.os is the
// per-rank Split-KV partial workspace; undo is always unused (roots are
// independent slots and never alias each other's live window).
struct alignas(16) SlotCsaArgs {
    vjds41verifyattn::CsaAttnMArgs attn;
    uint64_t win_stride;
    uint64_t cmp_stride;
    uint32_t slot[kMaxRows];
    uint32_t pos[kMaxRows];
    uint32_t wph;
    uint32_t reserved;
};
static_assert(sizeof(SlotCsaArgs) == 288, "SlotCsaArgs");
static_assert(sizeof(SlotCsaArgs) <= sizeof(uint8_t[288]), "SlotCsaArgs inline");

// Slot-aware compressor / indexer family.  Reuses vjidx::Args base/stride
// slots: row(field, m) = base[field] + slot[m]*slot_stride[field] +
// m*stride[field].  Token-local fields use slot_stride == 0; persistent
// per-slot fields (compressed row destination, ikey, pool) use stride == 0
// and slot_stride == the per-slot byte slice.  pos[m] is the absolute token
// position of packed row m.  Param meanings match the per-op kernels:
//   Fp4 / IkeyMx4Write: param[0]=rows, [1]=dim, [2]=mode, [3]=dst_stride;
//       ratio = compression ratio (0 => token-local destination)
//   Pool: param[0]=dim, [1]=ratio, [2]=float-bits(eps)
//   Score: param[0]=heads, [1]=dim; ratio = source ratio
//   Select: param[1]=flags, [2]=block_size, [3]=topk_blocks; ratio = source ratio
struct alignas(8) SlotIdxArgs {
    vjidx::Args rows;
    uint64_t slot_stride[5];
    uint32_t slot[kMaxRows];
    uint32_t pos[kMaxRows];
};
static_assert(sizeof(SlotIdxArgs) == 240, "SlotIdxArgs");
static_assert(sizeof(SlotIdxArgs) <= 288, "SlotIdxArgs inline");
}  // namespace vjslot
