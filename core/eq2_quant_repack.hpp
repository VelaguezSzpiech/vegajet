// SPDX-License-Identifier: AGPL-3.0-only
// Equation 2 load-time split-plane repacker: on-disk GGUF quant blocks -> the two Equation 2 native
// formats declared by the frozen ABI header (ops/kernels/vj_moe_eq2_desc.hpp).
//
// SCOPE. This is the only load-time producer of Eq2WeightLayout'd planes. It consumes the GGUF block
// types a quantised MoE artifact actually carries and emits exactly two layouts:
//
//   VJ_Q4_DOT8 <- Q4_K (12, 144 B/256), IQ4_XS (23, 136 B/256), IQ4_NL (20, 18 B/32)
//   VJ_Q3_DOT8 <- Q3_K (11, 110 B/256), IQ3_XXS (18, 98 B/256)
//
// The dispatch input is the tensor's own ggml type id plus its role; there is no model-name, file-name or
// "file type" branch anywhere in this file. A mixed file (the UD-Q4_K_XL convention is a per-tensor mix of
// Q4_K and Q6_K tensors) therefore resolves per tensor: the Q4_K tensors repack, the Q6_K tensors are
// refused by type (Q6_K is a 6-bit format: VJ_Q4_DOT8 cannot hold it) and stay in their disk form.
//
// -------------------------------------------------------------------------------------------------
// What the target formats can and cannot hold (this drives every refusal and every metric below)
// -------------------------------------------------------------------------------------------------
// Both targets are LINEAR integer-dot formats: the kernel streams an integer code c per weight and folds
// one FP16 scale d in per 32 weights, so the representable set of a 32-weight slot is
//     VJ_Q4_DOT8: d * c,  c in [-8, 7]   (16 evenly spaced levels, one FP16 d per 32 weights)
//     VJ_Q3_DOT8: d * c,  c in [-4, 3]   ( 8 evenly spaced levels, one FP16 d per 32 weights)
// (VJ_Q3_DOT8 stores c offset-binary: stored 3-bit value = c + kQ3CodeBias, so the all-zero code is 4 and
// a zero weight costs nothing. See "Q3 block layout" below.)
//
// A source 32-weight group is therefore reproduced BIT-EXACTLY iff its values already sit on 16 (8) evenly
// spaced levels anchored at 0 with an exactly-FP16-representable step. That holds for
//   * Q4_K when the 6-bit min field of a 32-weight sub-block equals 8 x its 6-bit scale (the affine
//     offset cancels: d*sc*q - dmin*m == d*sc*(q-8)) and d*sc is FP16 exact,
//   * Q3_K when the two 16-weight 6-bit sub-scales of the slot agree (the source code set is already
//     {-4..3} and the target step is d*(s-32)) and d*(s-32) is FP16 exact,
// and it does not hold for IQ4_XS / IQ4_NL / IQ3_XXS: those sources carry 16 levels per 32 weights through
// the non-uniform kvalues_iq4nl LUT / the iq3xxs_grid magnitudes, and neither set is an arithmetic
// progression, while VJ_Q3_DOT8 offers only 8 levels at all. `eq2_source_lattice_exact()` states this per
// source and the promotion planner refuses to hide it (no silent lossy downgrade).
//
// Every repack is nonetheless the least-squares optimum of the target's own grid over the group (see
// eq2_fit_group_q4 / eq2_fit_group_q3), so the error is bounded by half a step and never by a block.
//
// -------------------------------------------------------------------------------------------------
// Plane geometry (all of it through the frozen make_layout()/layout_ok(), never re-derived here)
// -------------------------------------------------------------------------------------------------
//   * rows are expert-major, cols are the shard's logical columns; col_offset is the global first column.
//   * code_row_bytes / scale_row_bytes / code_row_stride / scale_row_stride / num_k_tiles all come from
//     make_layout(): clean 128-bit strides, no odd-256 B row padding, no tile swizzle. For VJ_Q4_DOT8 the
//     code row is exactly cols/2 B (160 -> 80 B, 192 -> 96 B, 512 -> 256 B), so no padding exists at all.
//   * one FP16 scale per 32-weight slot, cols/32 slots per row. The ABI requires cols and col_offset to be
//     whole 32-column quanta (kQuantumCols), so every slot of every plane and every TP shard is full and the
//     scale plane is global-group aligned (scale_first_group): local slot s is scale entry s of the row and
//     global group (scale_first_group + s). A sharded plane therefore fits exactly the groups the single-rank
//     plane fits, and the concatenated shards reproduce it bit for bit.
//
// Slot layout, cols multiple of 32 (the 160 and 512 shards):
//   VJ_Q4_DOT8: slot s = 16 B = 4 uint32; word j (0..3), byte b (0..3): low nibble = weight 4j+b,
//               high nibble = 16+4j+b (two's complement int4, the v_dot8_i32_i4 group order, identical to
//               the Q4_0 / VJ_Q4_A8 element order so activation bytes 0..15 pair with the low nibbles).
//   VJ_Q3_DOT8: slot s = 12 B: 2 x uint32 of packed 2-bit low planes (weights 0..15 in word 0, 16..31 in
//               word 1, weight w at bits 2(w%16), 2(w%16)+1) + 1 x uint32 MSB plane (bit 2 of weight w at
//               bit w). On device the kernel unpacks the 2-bit planes into nibble lanes - the low lane
//               word then holds bits 0..1 of every nibble (kQ3LowLaneMask) and the MSB lane word holds
//               bit 2 in the 0x4 lane (kQ3MsbMergeMask) - and merges them with
//                   code_nibbles = V_AND_OR_B32(msb, kQ3MsbMergeMask, low)
//                                == (msb & kQ3MsbMergeMask) | (low & kQ3LowLaneMask)
//               which is eq2_q3_merge() below, so kernels and this repacker share one definition.
//               The stored nibble is bias-encoded: signed code c = nibble - kQ3CodeBias.
//
// The ABI's TP=3 split is 32-column aligned (160 / 192 / 160 on a 512-column plane), so a 32-weight scale
// group is never split between ranks: each slot's fit window is exactly one global group, every group is
// fitted identically on every rank, and no partial slot, zero-filled lane or re-derived scale can occur
// (layout_ok() rejects a plane whose cols or col_offset is not a whole quantum).
//
// -------------------------------------------------------------------------------------------------
// Load-time guards (each returns false and a reason, never a silent zero and never a propagated NaN)
// -------------------------------------------------------------------------------------------------
//   * any block whose FP16/FP32 scale is NaN or Inf,
//   * a ggml type that is not one of the five sources above,
//   * a role that is not a weight plane (norms / small vectors keep their F32/F16 form),
//   * cols that is not a whole multiple of the source block, cols/rows == 0,
//   * any plane for which layout_ok() fails,
//   * a TP=3 request whose expert count is not a multiple of the world size, or whose global width is not
//     the frozen 512-column quantum plane, or a tp_rank/tp_world outside {1,3},
//   * a plane whose cols or col_offset is not a whole 32-column scale group (layout_ok()).
#pragma once

#include "core/ggml_types.hpp"
#include "ops/kernels/vj_moe_eq2_desc.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::eq2 {

// ---------------------------------------------------------------------------------------------------
// Budget domain (aggregate HBM2 across the ranks this process plans for)
// ---------------------------------------------------------------------------------------------------
inline constexpr uint64_t kEq2AggregateBudgetBytes = 88ull * (1ull << 30);  // 88 GiB

// ---------------------------------------------------------------------------------------------------
// Sources
// ---------------------------------------------------------------------------------------------------
inline constexpr uint32_t kQ3CodeBias = 4u;   // signed code c in [-4,3] is stored as c + kQ3CodeBias

enum class Eq2Source : uint32_t {
    Q4_K    = 12u,
    Q3_K    = 11u,
    IQ4_XS  = 23u,
    IQ4_NL  = 20u,
    IQ3_XXS = 18u,
};

struct Eq2SourceTraits {
    Eq2Source source = Eq2Source::Q4_K;
    uint32_t ggml_type = 0;
    uint32_t block_elems = 0;
    uint32_t block_bytes = 0;
    WeightFormat target = WeightFormat::VJ_Q4_DOT8;
    const char* name = "";
};

// Resolves a tensor's ggml type id. Returns false for every id this repacker cannot consume (including
// Q6_K, Q5_K, Q4_0, F16, ...), which is how a mixed per-tensor file is dispatched safely.
bool eq2_source_traits(uint32_t ggml_type, Eq2SourceTraits* out);
// Whether a 32-weight group of `s` can land exactly on the target lattice (see the header comment).
bool eq2_source_lattice_exact(Eq2Source s);
const char* eq2_source_name(Eq2Source s);

// Role of the tensor inside the artifact. Drives plane eligibility and promotion order only.
enum class Eq2Role : uint32_t {
    MoeRoutedGateUp = 0,
    MoeRoutedDown   = 1,
    MoeShared       = 2,
    Dense           = 3,
    MtpDraft        = 4,
    Other           = 5,   // norms, gates, small vectors: not a plane, refused
};
const char* eq2_role_name(Eq2Role r);

// ---------------------------------------------------------------------------------------------------
// Requests and planes
// ---------------------------------------------------------------------------------------------------
struct Eq2PlaneRequest {
    uint32_t ggml_type = 12u;              // the tensor's ggml type id
    Eq2Role role = Eq2Role::MoeRoutedGateUp;
    uint32_t rows = 0;                     // expert-major rows of the whole plane
    uint32_t cols = 0;                     // GLOBAL logical columns (512 for a TP=3 routed FFN plane)
    uint32_t n_experts = 1u;               // expert-major row groups (rows % n_experts == 0)
    uint32_t tp_rank = 0u;
    uint32_t tp_world = 1u;
};

struct Eq2Plane {
    Eq2WeightLayout layout{};
    std::vector<uint8_t> codes;    // rows * code_row_stride
    std::vector<uint8_t> scales;   // rows * scale_row_stride (FP16 little endian)
    uint64_t code_bytes() const { return static_cast<uint64_t>(layout.rows) * layout.code_row_stride; }
    uint64_t scale_bytes() const { return static_cast<uint64_t>(layout.rows) * layout.scale_row_stride; }
    uint64_t total_bytes() const { return code_bytes() + scale_bytes(); }
};

// Geometry only: validates the request and fills the layout through make_layout()/layout_ok().
// Returns false and sets *why (when non-null) on every refusal listed in the file comment.
bool eq2_plane_layout(const Eq2PlaneRequest& req, Eq2WeightLayout* out, std::string* why);

// Full load-time repack. `src` holds `req.rows` rows of `req.cols` weights in req.ggml_type with
// `src_row_stride_bytes` between consecutive rows (>= ggml_row_bytes(type, cols)). Stride padding inside
// a plane row is written as zeros. Thread safety: read-only on `src`, disjoint planes per thread.
bool eq2_repack_plane(const Eq2PlaneRequest& req, const uint8_t* src, uint64_t src_row_stride_bytes,
                      Eq2Plane* out, std::string* why);

// ---------------------------------------------------------------------------------------------------
// 32-weight group fit (the quantization rule, exposed so kernels / oracles can be validated against it)
// ---------------------------------------------------------------------------------------------------
// Rule, applied per slot: the target grid is {d * c, c in [c_lo, c_hi]} with d an FP16 value, so
//   1. build a candidate scale set from the group's own geometry - span/(c_hi-c_lo) (exact whenever the
//      group spans every code), span/(c_hi-c_lo +- 1,2), hi/c_hi, -lo/|c_lo| and their neighbours, plus
//      max(|lo|,|hi|)/(c_hi-c_lo)*2,
//   2. round each candidate to FP16 and score the exact squared error of the nearest-code reconstruction,
//   3. run three least-squares fixed-point refinements d <- sum(v*c)/sum(c*c) from the best candidate,
//   4. keep the smallest error (ties keep the earlier candidate), then recompute the codes against the
//      final FP16 d so the stored codes and the stored scale are always consistent.
// A constant non-zero group is fitted over the integer codes that can hold it. `codes` come back signed
// (VJ_Q4_DOT8: [-8,7] int4; VJ_Q3_DOT8: [-4,3], the packer biases them by kQ3CodeBias).
bool eq2_fit_group_q4(const float v[32], int8_t codes[32], uint16_t* d_fp16);
bool eq2_fit_group_q3(const float v[32], int8_t codes[32], uint16_t* d_fp16);

// ---------------------------------------------------------------------------------------------------
// Source block decode (GGUF spec, FP32) and plane decode (kernel semantics)
// ---------------------------------------------------------------------------------------------------
// Decodes one block of `traits.block_elems` weights into out[] (>= block_elems floats). Refuses a block
// whose scale (or min scale) is NaN/Inf with a reason instead of decoding garbage.
bool eq2_decode_source_block(const Eq2SourceTraits& traits, const uint8_t* blk, float* out,
                             std::string* why);

// Kernel-identical decode of one plane row: value = eq2_fp16_to_f32(scale[slot]) * signed_code.
// `codes_row` points at the row's code region, `scales_row` at its scale region.
void eq2_decode_row(const Eq2WeightLayout& lay, const uint8_t* codes_row, const uint8_t* scales_row,
                    float* out);

// Device merge model for VJ_Q3_DOT8: (msb & kQ3MsbMergeMask) | (low & kQ3LowLaneMask).
inline uint32_t eq2_q3_merge(uint32_t msb_nibble_word, uint32_t low_nibble_word) {
    return (msb_nibble_word & kQ3MsbMergeMask) | (low_nibble_word & kQ3LowLaneMask);
}

// ---------------------------------------------------------------------------------------------------
// FP16 helpers (bit-level, no implicit conversions)
// ---------------------------------------------------------------------------------------------------
float eq2_fp16_to_f32(uint16_t h);
uint16_t eq2_f32_to_fp16(float f);   // round to nearest even
inline bool eq2_fp16_finite(uint16_t h) { return (h & 0x7C00u) != 0x7C00u; }

// ---------------------------------------------------------------------------------------------------
// VramBudgetPlanner hook: a pure decision function over DECLARED numbers (no GPU queries)
// ---------------------------------------------------------------------------------------------------
// A class is a set of equally shaped layers of one tensor class (ggml type x role). Promotion is admitted
// only when all of the following hold, otherwise the class is refused WITH a reason:
//   1. the aggregate budget is inside the frozen domain (<= 88 GiB), else the whole request is refused,
//   2. the ggml type is one this repacker consumes and the role is a weight plane,
//   3. both declared bandwidths are measured (> 0) - a declared zero is "unknown", not "fast",
//   4. the repack wins on time: bw_new / bw_old > new_read_bytes / old_read_bytes (strict). Byte-neutral
//      repacks (Q4_K -> VJ_Q4_DOT8 is 4.5 bpw on both sides) therefore need a real bandwidth win, and a
//      slower decode is refused even when it is smaller,
//   5. the charged delta (new - old, or the full new size when the source copy is not released) still fits
//      in budget - resident_bytes, and
//   6. the source must be lattice-exact for the target (no silent lossy downgrade) when the class asks for
//      it (require_lossless) or when the role is accuracy critical: a routed expert's error is mixed by the
//      router and averaged over top_k, a Dense / MtpDraft layer's error is not, so those two roles keep
//      their disk levels unless the source is exactly representable.
struct Eq2PromotionClass {
    std::string name;
    uint32_t ggml_type = 12u;
    Eq2Role role = Eq2Role::MoeRoutedGateUp;
    uint32_t layers = 1u;
    uint64_t old_bytes_per_layer = 0;   // resident bytes of the current form, per layer per rank
    uint64_t new_bytes_per_layer = 0;   // repacked plane bytes, per layer per rank (incl. row strides)
    double   bw_old_gbs = 0.0;          // declared / measured streaming bandwidth of the current form
    double   bw_new_gbs = 0.0;          // declared / measured streaming bandwidth of the repacked form
    bool     frees_old = true;          // the current form is released right after the repack
    bool     require_lossless = false;
};

struct Eq2ClassVerdict {
    std::string name;
    bool promote = false;
    std::string reason;      // always filled
    double bw_ratio = 0.0;   // bw_new / bw_old
    double bpw_ratio = 0.0;  // new_read_bytes / old_read_bytes
    int64_t delta_bytes = 0;
    bool lossy = false;      // the repack does not preserve the source levels
    uint32_t priority = 0;
};

struct Eq2PromotionPlan {
    std::vector<Eq2ClassVerdict> verdicts;   // input order
    uint64_t budget_bytes = 0;
    uint64_t resident_bytes = 0;
    uint64_t promoted_bytes = 0;             // sum of admitted new_bytes
    uint64_t used_bytes = 0;                 // resident + admitted deltas
    bool refused = false;                    // the request itself was refused
    std::string reason;
};

Eq2PromotionPlan plan_eq2_promotion(const std::vector<Eq2PromotionClass>& classes, uint64_t budget_bytes,
                                    uint64_t resident_bytes);

} // namespace vegajet::eq2
