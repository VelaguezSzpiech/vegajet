// SPDX-License-Identifier: AGPL-3.0-only
// Shared host/device ABI and CPU reference oracle for DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M
// routed-expert kernels (all 5 IQ types: IQ1_S=19, IQ1_M=29, IQ2_XXS=16, IQ2_XS=17, IQ2_S=22).
//
// Supports BOTH agreed TP3 expert shard layouts simultaneously in one launch:
//   * Permanent resident VRAM experts: 3/3/3 blocks of 256 (inter = 768/768/768).
//   * Cold RAM-tier experts: alternating 4/2/3 (even: 1024/512/768) and 3/2/4 (odd: 768/512/1024).
// Each active slot carries its own gate/up/down base pointers, inter width (512/768/1024), and
// router weight, so a single dispatch handles any mix of resident and fetched cold experts.
#pragma once

#include <stddef.h>
#include <stdint.h>

namespace vegajet::ds41_iq1m_abi {

constexpr uint32_t kAbiMagic = 0x4951314Du; // "IQ1M"
constexpr uint32_t kMaxSlotsM1 = 6u;
constexpr uint32_t kMaxBatchM = 6u;
constexpr uint32_t kMaxInterShard = 1024u;  // max shard inter (4 * 256)
constexpr uint32_t kHidden = 5120u;
constexpr uint32_t kBlockElems = 256u;
constexpr uint32_t kSubBlockElems = 32u;

// Q8_32 activation frame strides (for one row of length K <= 5120):
//   q     : int8_t[K]
//   s     : float[K / 32]
//   sum8  : int16_t[K / 8]   (sum of each 8-element group of q, used by IQ1_S / IQ1_M delta)
constexpr uint32_t kActQStrideHidden = 5120u;
constexpr uint32_t kActSStrideHidden = 160u;
constexpr uint32_t kActSum8StrideHidden = 640u;

constexpr uint32_t kActQStrideInter = 1024u;
constexpr uint32_t kActSStrideInter = 32u;
constexpr uint32_t kActSum8StrideInter = 128u;

// Per-selected-expert slot descriptor (32 bytes, 8-byte aligned).
struct alignas(8) IqSlotDesc {
    uint64_t gate_ptr;  // rank-local device address of gate shard [inter, hidden]
    uint64_t up_ptr;    // rank-local device address of up shard   [inter, hidden]
    uint64_t down_ptr;  // rank-local device address of down shard [hidden, inter]
    uint32_t inter;     // 512, 768, or 1024 (exact multiple of 256)
    float    weight;    // router combine weight
};
static_assert(sizeof(IqSlotDesc) == 32 && offsetof(IqSlotDesc, inter) == 24 && offsetof(IqSlotDesc, weight) == 28,
              "IqSlotDesc ABI mismatch");

// Quantize n_rows FP32 vectors into Q8_32 (q, s, sum8).
// If slots_ptr != 0, row r uses k = slots[r].inter (variable-width Down activations);
// otherwise every row uses uniform k_uniform (e.g. hidden = 5120 for M=1..6 Gate/Up).
// Grid: x = n_rows, block = 256 (4 waves).
struct alignas(8) IqActQuantArgs {
    uint64_t src_f32;
    uint64_t dst_q;
    uint64_t dst_s;
    uint64_t dst_sum8;
    uint64_t slots_ptr;        // 0 => uniform k_uniform; non-zero => slots[row].inter
    uint32_t k_uniform;
    uint32_t n_rows;
    uint32_t src_stride_elems; // FP32 elements between consecutive rows in src_f32
    uint32_t q_stride_bytes;   // int8 bytes between consecutive rows in dst_q
    uint32_t s_stride_elems;   // float elements between consecutive rows in dst_s
    uint32_t sum8_stride_elems;// int16 elements between consecutive rows in dst_sum8
    uint32_t abi;
    uint32_t pad0;
};
static_assert(sizeof(IqActQuantArgs) == 72, "IqActQuantArgs ABI mismatch");

// M=1 Fused Gate + Up + Clamped SwiGLU across n_slots active experts (mixed 512/768/1024 widths).
// Grid: x = max_inter / 8 (<= 128), y = n_slots (<= 6), block = 256 (4 waves, 8 rows/WG).
struct alignas(8) IqGuM1Args {
    uint64_t slots_ptr;        // IqSlotDesc[n_slots]
    uint64_t x_q;              // int8[hidden]
    uint64_t x_s;              // float[hidden/32]
    uint64_t x_sum8;           // int16[hidden/8]
    uint64_t ea_out;           // float[n_slots][ea_stride_elems]
    uint32_t hidden;           // 5120 (multiple of 256)
    uint32_t n_slots;          // 1..6
    uint32_t ea_stride_elems;  // >= max_inter (default 1024)
    float    clamp;            // SwiGLU clamp (> 0 up to [-clamp, clamp], gate to at most clamp; 0 disables clamp)
    uint32_t abi;
    uint32_t pad0;
};
static_assert(sizeof(IqGuM1Args) == 64, "IqGuM1Args ABI mismatch");

// M=1 Fused Down + Weighted Combine across n_slots active experts (mixed 512/768/1024 widths).
// Grid: x = hidden / 8 (640 for 5120), y = 1, block = 256 (4 waves, 8 rows/WG).
// Loops over all n_slots experts in registers, writing (or adding when add_to_out != 0) to y_out[hidden].
struct alignas(8) IqDownM1Args {
    uint64_t slots_ptr;        // IqSlotDesc[n_slots]
    uint64_t ea_q;             // int8[n_slots][q_stride_bytes]
    uint64_t ea_s;             // float[n_slots][s_stride_elems]
    uint64_t ea_sum8;          // int16[n_slots][sum8_stride_elems]
    uint64_t y_out;            // float[hidden]
    uint32_t hidden;           // 5120 (multiple of 8)
    uint32_t n_slots;          // 1..6
    uint32_t add_to_out;       // 0 = store, 1 = y_out[row] += acc (overlap resident then cold)
    uint32_t q_stride_bytes;   // default 1024
    uint32_t s_stride_elems;   // default 32
    uint32_t sum8_stride_elems;// default 128
    uint32_t abi;
    uint32_t pad0;
};
static_assert(sizeof(IqDownM1Args) == 72, "IqDownM1Args ABI mismatch");

// M=2..6 Batched expert descriptors (one unique expert evaluated across m_rows in 2..6).
// Each row m in [0..m_rows) reads activation row `act_row[m]` and writes output row `out_row[m]`
// (scaled by `weight[m]` for Down). Weight bytes and IQ LUT decodes are reused across all m_rows!
struct alignas(8) IqBatchTask {
    uint64_t gate_ptr;
    uint64_t up_ptr;
    uint64_t down_ptr;
    uint32_t inter;            // 512, 768, or 1024
    uint32_t m_rows;           // 1..6 active rows sharing this expert
    uint32_t act_row[kMaxBatchM];   // index into batched activation frame [0..total_rows)
    uint32_t out_row[kMaxBatchM];   // index into output buffer (GU: [total_slots][1024]; Down: token index [0..M))
    float    weight[kMaxBatchM];    // router weight per row (used by Down combine)
};
static_assert(sizeof(IqBatchTask) == 104, "IqBatchTask ABI mismatch");

// M=2..6 Fused Gate + Up + Clamped SwiGLU across n_tasks unique experts (each reused over 1..6 rows).
// Grid: x = max_inter / 8 (<= 128), y = n_tasks, block = 256 (4 waves, 8 rows/WG).
struct alignas(8) IqGuBatchArgs {
    uint64_t tasks_ptr;        // IqBatchTask[n_tasks]
    uint64_t x_q;              // int8[M][q_stride_bytes]
    uint64_t x_s;              // float[M][s_stride_elems]
    uint64_t x_sum8;           // int16[M][sum8_stride_elems]
    uint64_t ea_out;           // float[total_slots][ea_stride_elems]
    uint32_t hidden;           // 5120
    uint32_t n_tasks;
    uint32_t q_stride_bytes;   // default 5120
    uint32_t s_stride_elems;   // default 160
    uint32_t sum8_stride_elems;// default 640
    uint32_t ea_stride_elems;  // default 1024
    float    clamp;
    uint32_t abi;
};
static_assert(sizeof(IqGuBatchArgs) == 72, "IqGuBatchArgs ABI mismatch");

// M=2..6 Fused Down across n_tasks unique experts (each reused over 1..6 rows), writing per-task
// partial outputs to `ed_out[out_row[m]][hidden]` (zero atomics! combine sums the 6 slots per token).
// Grid: x = hidden / 8 (640), y = n_tasks, block = 256 (4 waves, 8 rows/WG).
struct alignas(8) IqDownBatchArgs {
    uint64_t tasks_ptr;        // IqBatchTask[n_tasks]
    uint64_t ea_q;             // int8[total_slots][q_stride_bytes]
    uint64_t ea_s;             // float[total_slots][s_stride_elems]
    uint64_t ea_sum8;          // int16[total_slots][sum8_stride_elems]
    uint64_t ed_out;           // float[total_slots][hidden] (weighted by weight[m])
    uint32_t hidden;           // 5120
    uint32_t n_tasks;
    uint32_t q_stride_bytes;   // default 1024
    uint32_t s_stride_elems;   // default 32
    uint32_t sum8_stride_elems;// default 128
    uint32_t abi;
};
static_assert(sizeof(IqDownBatchArgs) == 64, "IqDownBatchArgs ABI mismatch");

// =================================================================================================
// Exact FP32-activation reference ABIs (UPDATE 13 Item B: zero activation quantization error,
// relL2 < 1e-5 vs FP32 ggml oracle, zero act_quant launches, reuses IqSlotDesc verbatim).
// =================================================================================================

// M=1 Fused Gate + Up + Clamped SwiGLU (FP32 activations).
// Grid: x = max_inter / 8 (<= 128), y = n_slots (<= 6), block = 256 (4 waves, 8 rows/WG).
struct alignas(8) IqGuM1F32Args {
    uint64_t slots_ptr;        // IqSlotDesc[n_slots]
    uint64_t x_f32;            // float[hidden]
    uint64_t ea_out;           // float[n_slots][ea_stride_elems]
    uint32_t hidden;           // 5120 (multiple of 256)
    uint32_t n_slots;          // 1..6
    uint32_t ea_stride_elems;  // >= max_inter (default 1024)
    float    clamp;            // SwiGLU clamp (> 0 up to [-clamp, clamp], gate to at most clamp)
    uint32_t abi;
    uint32_t pad0;
};
static_assert(sizeof(IqGuM1F32Args) == 48, "IqGuM1F32Args ABI mismatch");

// M=1 Fused Down + Weighted Combine (FP32 activations directly from IqGuM1F32Args::ea_out).
// Compatible grid: x = hidden / 8 (640 for 5120), y = 1, block = 256.
// Paired version processes 16 rows per active group when hidden % 16 == 0;
// excess groups return before publication. Keep the old grid for old objects.
struct alignas(8) IqDownM1F32Args {
    uint64_t slots_ptr;        // IqSlotDesc[n_slots]
    uint64_t ea_f32;           // float[n_slots][ea_stride_elems]
    uint64_t y_out;            // float[hidden]
    uint32_t hidden;           // 5120 (multiple of 8)
    uint32_t n_slots;          // 1..6
    uint32_t add_to_out;       // 0 = store, 1 = y_out[row] += acc (overlap resident then cold)
    uint32_t ea_stride_elems;  // default 1024
    uint32_t abi;
    uint32_t pad0;
};
static_assert(sizeof(IqDownM1F32Args) == 48, "IqDownM1F32Args ABI mismatch");

} // namespace vegajet::ds41_iq1m_abi
