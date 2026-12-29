// SPDX-License-Identifier: AGPL-3.0-only
// ABI for Hy4.1 Flash small-format routed-expert one-row kernels (dsexp lane).
// Layout is field-compatible with the DS4.1 IqSlotDesc / IqGuM1F32Args / IqDownM1F32Args
// so the flow can share dispatch plumbing; geometry is hidden=1536, inter shard=512 per card.
#pragma once
#include <stddef.h>
#include <stdint.h>

namespace vegajet::hy41::dsexp {

constexpr uint32_t kAbiMagic = 0x48343144u;  // "H41D"
constexpr uint32_t kBlockElems = 256u;
constexpr uint32_t kMaxSlots = 16u;          // top-16 routed experts per token
constexpr uint32_t kHidden = 1536u;          // 6 blocks of 256
constexpr uint32_t kInter = 1536u;
constexpr uint32_t kMaxBlocks = 6u;

// One selected routed-expert slot on this rank.
//   gate_ptr/up_ptr: [inter, hidden] contiguous row-major ggml blocks, row stride
//                    = (hidden/256) * block_bytes(format); rank owns its row shard.
//   down_ptr       : [hidden, inter] contiguous row-major ggml blocks, row stride
//                    = (inter/256) * block_bytes(format); rank owns its column shard.
//                    All slots in one launch must have the same inter (512 on TP3).
struct alignas(8) SlotDesc {
    uint64_t gate_ptr;
    uint64_t up_ptr;
    uint64_t down_ptr;
    uint32_t inter;
    float    weight;
};
static_assert(sizeof(SlotDesc) == 32 && offsetof(SlotDesc, inter) == 24 && offsetof(SlotDesc, weight) == 28,
              "Hy41 SlotDesc ABI mismatch");

// M=1 Fused Gate + Up + clamped SwiGLU over n_slots selected experts, FP32 activation.
// Grid for hidden=1536: x = ceil(max_inter / (2*RPG_tile)), y = n_slots, block = 192 threads.
struct alignas(8) GuM1Args {
    uint64_t slots_ptr;       // SlotDesc[n_slots]
    uint64_t x_f32;           // float[hidden]
    uint64_t ea_out;          // float[n_slots][ea_stride_elems]
    uint32_t hidden;          // 1536 (multiple of 256, <= kMaxBlocks*256)
    uint32_t n_slots;         // 1..16
    uint32_t ea_stride_elems; // >= max inter (512 typical, 1536 full)
    float    clamp;           // SwiGLU clamp (10.0 in Hy4.1; 0 disables)
    uint32_t abi;             // kAbiMagic
    uint32_t pad0;
};
static_assert(sizeof(GuM1Args) == 48, "Hy41 GuM1Args ABI mismatch");

// M=1 Fused Weighted Down across n_slots experts for one column shard, FP32 activation.
// Grid: x = ceil(hidden / rows_per_wg), y = 1, block = n_slots * (inter/256) * 16 threads.
// Thread map: slot = tid / (nblk*16), blk = (tid / 16) % nblk, lane = tid & 15.
struct alignas(8) DownM1Args {
    uint64_t slots_ptr;       // SlotDesc[n_slots]
    uint64_t ea_f32;          // float[n_slots][ea_stride_elems]
    uint64_t y_out;           // float[hidden] (partial over this rank's column shard)
    uint32_t hidden;          // 1536 (multiple of 256; output rows)
    uint32_t n_slots;         // 1..16
    uint32_t add_to_out;      // 0 = store, 1 = y_out[row] += partial
    uint32_t ea_stride_elems; // >= inter (512)
    uint32_t abi;             // kAbiMagic
    uint32_t pad0;
};
static_assert(sizeof(DownM1Args) == 48, "Hy41 DownM1Args ABI mismatch");

}  // namespace vegajet::hy41::dsexp
