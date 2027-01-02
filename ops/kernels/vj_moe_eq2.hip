// SPDX-License-Identifier: AGPL-3.0-only
// Equation 2 MoE expert-union gfx906 kernels (Gate+Up Q4, Down Q4, Gate+Up Q3) plus the first-principles scalar
// model they are checked against.
//
// Everything the three kernels obey comes from the frozen ABI header ops/kernels/vj_moe_eq2_desc.hpp:
// Eq2ExpertUnionPlan (expert CSR + per-expert cache hint), Eq2WeightLayout (split planes, global scale grid),
// k_start() (anti-camping K walk), mubuf_aux() / use_l2_cache (glc, slc), kLdsRowStrideBytes / kLdsTileBytes (the
// 132 B product tile).
//
// ---------------------------------------------------------------------------------------------------------
// Union pass: one weight pass per expert, never one per slot
// ---------------------------------------------------------------------------------------------------------
// A union batch is M in 1..8 tokens and top_k in 1..8 ids per token, i.e. n_slots = M * top_k routed (token, slot)
// pairs deduplicated into n_union experts. Both kernels walk the plan's expert CSR
// (experts[e].slot_begin .. + slot_count):
//   * Gate+Up: the fused SiLU(gate) * up value of a column depends only on (expert rows, token activation), so it
//     is computed once per (expert, distinct token) and reused for every slot of that token - at most one weight
//     pass per expert;
//   * Down: the decoded weight block of an output row stays in registers while every routed slot of the expert is
//     dotted against its own INT8 intermediate in that same pass.
// The per-token accumulators are fully unrolled arrays indexed by compile-time constants, so a runtime token index
// never becomes a VGPR array index (gfx9 has no indexed VGPR access; dynamic indexing spills to private memory and
// would fail the 0 B scratch gate).
//
// ---------------------------------------------------------------------------------------------------------
// Runtime cache hint (per expert, from the plan)
// ---------------------------------------------------------------------------------------------------------
// Weight loads are register-targeted MUBUF loads (__builtin_amdgcn_raw_buffer_load_b128 into a uint4, LDS bit
// clear - the LDS-direct form of buffer_load_dwordx4 is not legal on gfx906) whose aux operand comes from
// eq2::mubuf_aux(experts[e].use_l2_cache): use_l2_cache == 1 -> aux 0 (glc = 0, slc = 0, the read stays in L2 for
// the next slot of the same expert), 0 -> aux 3 (glc = 1, slc = 1, nontemporal: a 1-hit expert cannot evict the
// multi-hit working set). Clang requires a constant aux operand on that builtin, so both encodings are
// instantiated and the per-expert runtime hint selects between them in a wave-uniform branch (eq2_ld_x4). No
// kernel is specialised on the hint; every weight load of a pass uses the value the planner stored.
//
// ---------------------------------------------------------------------------------------------------------
// LDS staging
// ---------------------------------------------------------------------------------------------------------
//  * Activation / intermediate slices: rows of kEq2ActSlice = 512 B (one K chunk of 16 x 32-weight blocks),
//    16-byte aligned, filled from registers with __builtin_amdgcn_raw_buffer_load_b128 -> ds_write_b128. A slice is
//    read by all 16 groups of the workgroup, so staging removes 15 of 16 global loads. Bytes past the end of a row
//    are zero filled, which is also what a short shard block needs (an all-zero weight group contributes exactly 0).
//  * The fused SiLU(gate) * up product tile of the frozen ABI: 32 rows of kLdsRowStrideBytes = 132 B
//    (kLdsProdFloats = 32 floats + kLdsPadBytes = 4 B), i.e. kLdsTileBytes = 4224 B. The +4 B pad makes a row
//    4-byte aligned, and gfx9 requires 16 B alignment for ds_write_b128, so the tile is filled one float per lane
//    (ds_write_b32). That is exactly the access the pad exists for: a lane reading column `t` of the 32 rows walks
//    (33 * row + t) * 4 and hits bank (row + t) & 31, so the 32 lanes of the quantisation step never collide.
//
// ---------------------------------------------------------------------------------------------------------
// Weight planes (VJ_Q4_DOT8 / VJ_Q3_DOT8) as decoded here
// ---------------------------------------------------------------------------------------------------------
// Eq2WeightLayout::rows is the plane's output rows for ONE expert (expert width for gate/up, model width for
// down, per the ABI field comment), so expert e's first row is e * rows.
//
// A VJ_Q4_DOT8 row is cols/2 B of codes; a group of 4 * nw weights occupies 4 * nw bytes and byte i carries weight
// i in its low nibble and weight 4 * nw + i in its high nibble, so byte i pairs with activation byte i and the high
// nibble with activation byte 4 * nw + i. A whole block is nw = 4 (32 weights, 16 B); the remainder of a
// quantum-16 shard width that is not a multiple of 32 (cols & 31 in {8, 16, 24}) is one shorter group with the same
// rule (nw = 1, 2, 3), so a 176-column shard is five full blocks plus one nw = 2 group and needs no pad byte. A
// decoded weight is d(FP16) * nibble, with the nibble read as a 4-bit two's complement integer.
//
// A VJ_Q3_DOT8 row is 12 B per 32 weights: word 0 holds bits 0..1 of weights 0..15 (2 bits per weight), word 1 the
// same for weights 16..31, and bit w of word 2 is the third bit of weight w (the repacker's packing, see the ABI
// note next to kQ3MsbMergeMask). Both planes are spread into the nibble lanes the merge expects.
// Nibbles are merged with no LUT and no LDS, exactly as the ABI states:
// code_nibbles = v_and_or_b32(msb_plane, kQ3MsbMergeMask, low_bits). A shard's last block covers fewer than 32
// columns and carries zero weights there (ABI), so the activation slice is zero past the shard end and the padded
// lanes contribute exactly 0. The 3-bit code is read as a two's complement integer (-4..3) times the FP16 d of its
// 32 weights.
//
// Scales follow the ABI's GLOBAL 32-weight grid: column c of a plane uses global group
// ((col_offset + c) / 32) - scale_first_group, never a per-shard grid. Because a shard starts on a quantum-16
// boundary, a 32-weight code block can contain at most one group boundary, and it always sits at block column 16 -
// exactly where the code block switches from low nibbles (columns 0..15, group A) to high nibbles (columns 16..31,
// group B). The kernels therefore form two integer dots per block (eq2_dot_pair: group A columns and group B
// columns) and scale each with its own d, which is what keeps a split group's two halves bit-exact. A 24-weight
// remainder group splits between A and B at column 12, and the same pair rule handles it.
//
// ---------------------------------------------------------------------------------------------------------
// Refusal (fail closed: no store is executed, never a crash and never a quiet wrong answer)
// ---------------------------------------------------------------------------------------------------------
// eq2_gu_violation() / eq2_down_violation() are the single definition of a serviceable launch and are called by
// the host launcher *and* by the kernels themselves before their first store. eq2_data_violation() is the host
// pre-check for float data (a non-finite activation scale, routing weight or intermediate scale is refused instead
// of being multiplied into every accumulator). A weight scale that decodes to a non-finite value is dropped (its
// block contributes 0) so one corrupt block cannot NaN-poison a token.
#ifndef VJ_MOE_EQ2_HIP_INCLUDED
#define VJ_MOE_EQ2_HIP_INCLUDED

#include <stdint.h>

#include "ops/kernels/vj_moe_eq2_desc.hpp"

#if defined(__HIP__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#define EQ2_HD __device__ __forceinline__
#else
#define EQ2_HD inline
#endif

// `VJ_EQ2_UNROLL` is a device-only hint, but this translation unit is also compiled by a plain C++17 host compiler
// for the acceptance test, where an unknown pragma is a warning and therefore an error under -Werror.
#if defined(__HIP__) || defined(__clang__)
#define VJ_EQ2_UNROLL _Pragma("unroll")
#define VJ_EQ2_UNROLL_1 _Pragma("unroll 1")
#else
#define VJ_EQ2_UNROLL
#define VJ_EQ2_UNROLL_1
#endif

namespace vegajet {
namespace eq2 {

// ---------------------------------------------------------------------------------------------------------
// Launch geometry (host and device share it)
// ---------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kEq2Threads = 256u;     // 4 waves: 16 x 16-lane groups
inline constexpr uint32_t kEq2TileCols = 32u;     // output columns per workgroup == one INT8 quantisation block
inline constexpr uint32_t kEq2MaxFf = 512u;       // expert width bound (product tile + Down pass sizing)
inline constexpr uint32_t kEq2MaxD = 16384u;      // model width bound the ABI allows
inline constexpr uint32_t kEq2ActSlice = 512u;    // bytes of one K chunk of activations (16 blocks of 32)
inline constexpr uint32_t kEq2HitStage = 4u;      // Down: routed slots staged per pass

// The host mirror of the workgroup shape and of the static LDS these kernels reserve lives in
// core/eq2_moe_dispatch.hpp, which sizes and validates a launch without including this translation unit. Both
// sides pin the same literals so a change here fails to compile there instead of disagreeing about a grid.
static_assert(kEq2Threads == 256u && kEq2TileCols == 32u, "host dispatch mirror pins 256 threads / 32-column tiles");
static_assert(kEq2ActSlice == 512u && kEq2HitStage == 4u, "host dispatch mirror pins the activation staging");

// ---------------------------------------------------------------------------------------------------------
// Register transforms, written once for the device code and for the model it is checked against
// ---------------------------------------------------------------------------------------------------------
// 4-bit -> 8-bit two's complement extension of four isolated nibbles (one per byte, each 0..15):
// byte = (nibble < 8) ? nibble : nibble + 0xF8. The mask term is added, never or-ed into a borrow chain, so no
// carry crosses a byte boundary (low bits <= 7, mask term 0 or 248, sum <= 255).
EQ2_HD uint32_t eq2_sx4(uint32_t nib_bytes) {
    return (nib_bytes & 0x07070707u) | ((nib_bytes & 0x08080808u) * 0x0000001Fu);
}
// 3-bit -> 8-bit two's complement extension: byte = (code < 4) ? code : code + 0xFC.
EQ2_HD uint32_t eq2_sx3(uint32_t code_bytes) {
    return (code_bytes & 0x03030303u) | ((code_bytes & 0x04040404u) * 0x0000003Fu);
}
// The ABI's zero-LUT 3-bit merge: (msb_plane & kQ3MsbMergeMask) | low_bits, low already holding bits 0..1.
EQ2_HD uint32_t eq2_q3_merge(uint32_t msb_plane, uint32_t low_bits) {
    return (msb_plane & kQ3MsbMergeMask) | (low_bits & kQ3LowLaneMask);
}
// v_perm_b32 byte select over the 64-bit {src0 : src1} pair (bytes 0..3 from src1, bytes 4..7 from src0).
EQ2_HD uint32_t eq2_perm(uint32_t src0, uint32_t src1, uint32_t sel) {
#if defined(__HIP__)
    return __builtin_amdgcn_perm(src0, src1, sel);
#else
    const uint64_t in = (static_cast<uint64_t>(src0) << 32) | src1;
    uint32_t out = 0;
    for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t s = (sel >> (8u * i)) & 0xFFu;
        uint32_t b;
        if (s >= 13u)      b = 0xFFu;
        else if (s == 12u) b = 0x00u;
        else if (s >= 8u)  b = ((in >> (8u * ((s - 8u) * 2u + 1u) + 7u)) & 1u) ? 0xFFu : 0x00u;
        else               b = static_cast<uint32_t>((in >> (8u * s)) & 0xFFu);
        out |= b << (8u * i);
    }
    return out;
#endif
}
// One v_dot4_i32_i8 step: four signed INT8 products per dword.
EQ2_HD int32_t eq2_sdot4(uint32_t a, uint32_t b, int32_t c) {
#if defined(__HIP__)
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
#else
    int32_t acc = c;
    for (uint32_t i = 0; i < 4u; ++i) {
        const int32_t wa = static_cast<int32_t>(static_cast<int8_t>((a >> (8u * i)) & 0xFFu));
        const int32_t wb = static_cast<int32_t>(static_cast<int8_t>((b >> (8u * i)) & 0xFFu));
        acc += wa * wb;
    }
    return acc;
#endif
}
// IEEE binary16 -> binary32 (exact; the device uses the hardware conversion).
EQ2_HD float eq2_h2f(uint32_t h16) {
#if defined(__HIP__)
    return __half2float(__ushort_as_half(static_cast<unsigned short>(h16 & 0xFFFFu)));
#else
    const uint32_t h = h16 & 0xFFFFu;
    const uint32_t sign = (h & 0x8000u) ? 0x80000000u : 0u;
    const uint32_t expo = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (expo == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            uint32_t e = 113u;
            while ((man & 0x400u) == 0u) {
                man <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((man & 0x3FFu) << 13);
        }
    } else if (expo == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((expo + 112u) << 23) | (man << 13);
    }
    union { uint32_t u; float f; } cv;
    cv.u = bits;
    return cv.f;
#endif
}
// Round to nearest, ties to even (v_rndne_f32 on the device, the default FP mode on the host).
EQ2_HD float eq2_rne(float v) { return __builtin_rintf(v); }
EQ2_HD bool eq2_finite(float v) {
    return (v == v) && (v != __builtin_inff()) && (v != -__builtin_inff());
}
// SwiGLU activation g * sigmoid(g). Written so a finite g can never produce NaN (the 1 / (1 + inf) limit is 0).
EQ2_HD float eq2_silu(float g) { return g * (1.0f / (1.0f + __builtin_expf(-g))); }
// One INT8 quantisation block: n values -> scale + signed codes clipped to [-127, 127]. An all-zero block maps to
// scale 0 and codes 0, so the padded tail columns of a shard stay exactly 0.
EQ2_HD void eq2_quant_block(const float* v, uint32_t n, float* scale, int8_t* code) {
    float mx = 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        const float a = (v[i] < 0.0f) ? -v[i] : v[i];
        if (a > mx) mx = a;
    }
    const float rcp = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    *scale = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
    for (uint32_t i = 0; i < n; ++i) {
        float q = eq2_rne(v[i] * rcp);
        if (q > 127.0f) q = 127.0f;
        if (q < -127.0f) q = -127.0f;
        code[i] = static_cast<int8_t>(static_cast<int32_t>(q));
    }
}

// ---------------------------------------------------------------------------------------------------------
// Device-portable re-statements of the frozen header's helpers. The header's own helpers are plain inline (host)
// functions, so a gfx906 translation unit cannot call them from device code; the four predicates below restate
// their exact expressions over the frozen constants, and the host test asserts each of them equals the header's
// function over a wide input matrix so the two cannot drift apart.
// ---------------------------------------------------------------------------------------------------------
EQ2_HD uint32_t eq2_k_start(uint32_t wg_id, uint32_t num_k_tiles) {
    return num_k_tiles ? (wg_id * kQuantumCols) % num_k_tiles : 0u;
}
EQ2_HD uint32_t eq2_mubuf_aux(uint32_t use_l2_cache) {
    return use_l2_cache ? 0u : (kMubufAuxGlc | kMubufAuxSlc);
}
EQ2_HD uint32_t eq2_use_l2_cache_for(uint32_t hit_count, uint32_t is_shared) {
    return (hit_count >= 2u || is_shared) ? 1u : 0u;
}
EQ2_HD bool eq2_layout_ok(const Eq2WeightLayout& l) {
    if (l.format > static_cast<uint32_t>(WeightFormat::VJ_Q3_DOT8)) return false;
    if (l.rows == 0u || l.cols == 0u || l.code_row_bytes == 0u) return false;
    if ((l.cols % kQuantumCols) != 0u) return false;
    if (l.format == static_cast<uint32_t>(WeightFormat::VJ_Q4_DOT8) && (l.cols % kQ4GroupWeights) != 0u) return false;
    if (l.code_row_bytes != code_row_bytes(static_cast<WeightFormat>(l.format), l.cols)) return false;
    if (l.scale_row_bytes != scale_row_bytes(l.cols, l.col_offset)) return false;
    if (l.scale_first_group != scale_first_group(l.col_offset)) return false;
    if ((l.code_row_stride % 16u) != 0u || (l.scale_row_stride % 16u) != 0u) return false;
    if (l.code_row_stride < l.code_row_bytes || l.scale_row_stride < l.scale_row_bytes) return false;
    if (l.tp_world != 1u && l.tp_world != 3u) return false;
    if (l.tp_rank >= l.tp_world) return false;
    if (l.tp_world == 3u && (l.cols != tp3_shard_cols(l.tp_rank) || l.col_offset != tp3_shard_begin(l.tp_rank)))
        return false;
    if ((l.col_offset % kQuantumCols) != 0u) return false;
    if (l.num_k_tiles != (l.code_row_stride + 255u) / 256u) return false;
    return true;
}
// Local scale index of local column c, exactly the ABI's scale_index() over the global 32-weight grid.
EQ2_HD uint32_t eq2_scale_index(const Eq2WeightLayout& l, uint32_t c) {
    return ((l.col_offset + c) / 32u) - l.scale_first_group;
}
EQ2_HD uint32_t eq2_blocks(uint32_t cols) { return (cols + 31u) >> 5; }
EQ2_HD uint32_t eq2_chunks(uint32_t cols) { return (eq2_blocks(cols) + 15u) >> 4; }

// ---------------------------------------------------------------------------------------------------------
// Weight decode: one group of 4 * kNw weights against 8 * kNw activation bytes (*kNw* is a compile-time group size)
// ---------------------------------------------------------------------------------------------------------
// All three expanders produce the same flat form: *ew[j]* holds weights 4j..4j+3 of the 32-weight block as four
// signed INT8, so one dot routine serves a whole block, a short shard remainder and a Q3 block.
//
// A whole VJ_Q4_DOT8 block (four code words): byte i of word u carries weight 4u + i (low) and 16 + 4u + i (high).
EQ2_HD void eq2_expand_q4_block(const uint32_t* cw, uint32_t* ew) {
    VJ_EQ2_UNROLL
    for (uint32_t u = 0; u < 4u; ++u) {
        ew[u] = eq2_sx4(cw[u] & 0x0F0F0F0Fu);
        ew[4u + u] = eq2_sx4((cw[u] >> 4) & 0x0F0F0F0Fu);
    }
}
// A short VJ_Q4_DOT8 remainder group (nw = 1..3 code words, G = 8 * nw weights): the block rule applied to a group of
// G weights, i.e. word u carries weight 4u + b in its low nibbles and G/2 + 4u + b = 4 * nw + 4u + b in its high
// nibbles. Weights past G are zero, so the padded activation lanes contribute exactly 0. Written with constant
// indices so the flat dword order (dword j holds block columns 4j..4j+3) is preserved for every nw.
EQ2_HD void eq2_expand_q4_short(const uint32_t* cw, uint32_t nw, uint32_t* ew) {
    ew[0] = eq2_sx4(cw[0] & 0x0F0F0F0Fu);
    ew[1] = (nw >= 2u) ? eq2_sx4(cw[1] & 0x0F0F0F0Fu) : 0u;
    ew[2] = (nw >= 3u) ? eq2_sx4(cw[2] & 0x0F0F0F0Fu) : 0u;
    ew[3] = 0u;
    ew[4] = 0u;
    ew[5] = 0u;
    ew[6] = 0u;
    ew[7] = 0u;
    const uint32_t h0 = eq2_sx4((cw[0] >> 4) & 0x0F0F0F0Fu);
    const uint32_t h1 = eq2_sx4((cw[1] >> 4) & 0x0F0F0F0Fu);
    const uint32_t h2 = eq2_sx4((cw[2] >> 4) & 0x0F0F0F0Fu);
    if (nw == 1u) {
        ew[1] = h0;
    } else if (nw == 2u) {
        ew[2] = h0;
        ew[3] = h1;
    } else {
        ew[3] = h0;
        ew[4] = h1;
        ew[5] = h2;
    }
}
// A VJ_Q3_DOT8 block (12 B): word 0 holds bits 0..1 of weights 0..15, word 1 the same for weights 16..31, and bit w
// of word 2 is bit 2 of weight w. The nibble-lane form the ABI merges is one nibble per weight (low two bits at
// 4n, third bit at 4n + 2) spread over four lane words, so the two 2-bit planes are bit-spread by two and the MSB
// plane by four (a Morton-style spread: three shift/or/and steps each), merged with the ABI's mask, then each lane
// word is byte-permuted into two dwords of four 3-bit codes and sign-extended. No LUT, no LDS, no table.
//   8 x 2-bit fields at bits 2n  ->  bits 4n, 4n + 1     (0x33333333 lane form)
//   8 x 1-bit fields at bit  n   ->  bit  4n + 2         (0x44444444 lane form)
EQ2_HD uint32_t eq2_q3_spread2(uint32_t fields16) {
    uint32_t v = (fields16 | (fields16 << 8)) & 0x00FF00FFu;
    v = (v | (v << 4)) & 0x0F0F0F0Fu;
    return (v | (v << 2)) & kQ3LowLaneMask;
}
EQ2_HD uint32_t eq2_q3_spread1(uint32_t bits8) {
    uint32_t v = (bits8 | (bits8 << 12)) & 0x000F000Fu;
    v = (v | (v << 6)) & 0x03030303u;
    v = (v | (v << 3)) & 0x11111111u;
    return (v << 2) & kQ3MsbMergeMask;
}
EQ2_HD void eq2_expand_q3(const uint32_t* blk, uint32_t* ew) {
    VJ_EQ2_UNROLL
    for (uint32_t i = 0; i < 4u; ++i) {
        // Lane word i carries weights 8i..8i + 7 (from the low plane of word 0 for i < 2, of word 1 above).
        const uint32_t low16 = ((i < 2u) ? (blk[0] >> (16u * i)) : (blk[1] >> (16u * (i - 2u)))) & 0x0000FFFFu;
        const uint32_t lane = eq2_q3_merge(eq2_q3_spread1((blk[2] >> (8u * i)) & 0xFFu), eq2_q3_spread2(low16));
        // Four 3-bit codes per dword, low nibbles first, sign-extended to INT8.
        ew[i * 2u] = eq2_sx3(eq2_perm((lane >> 4) & 0x0F0F0F0Fu, lane & 0x0F0F0F0Fu, 0x05010400u));
        ew[i * 2u + 1u] = eq2_sx3(eq2_perm((lane >> 4) & 0x0F0F0F0Fu, lane & 0x0F0F0F0Fu, 0x07030602u));
    }
}
// Two integer dots over one expanded block: group A covers block columns 0..15 (the first four dwords), group B
// covers columns 16..31 (the last four). Because a shard starts on a quantum-16 boundary, that is exactly where a
// global 32-weight scale group can split, so each half gets its own d.
EQ2_HD void eq2_dot_flat(const uint32_t* ew, const uint32_t* act, int32_t* dp_a, int32_t* dp_b) {
    int32_t a = 0;
    int32_t b = 0;
    VJ_EQ2_UNROLL
    for (uint32_t j = 0; j < 4u; ++j) a = eq2_sdot4(ew[j], act[j], a);
    VJ_EQ2_UNROLL
    for (uint32_t j = 4u; j < 8u; ++j) b = eq2_sdot4(ew[j], act[j], b);
    *dp_a = a;
    *dp_b = b;
}

// ---------------------------------------------------------------------------------------------------------
// First-principles decode of a packed plane (bit layout only, no vector form): the oracle the register transforms
// above are checked against.
// ---------------------------------------------------------------------------------------------------------
EQ2_HD int8_t eq2_ref_q4_weight(const uint8_t* code, uint32_t row_stride, uint32_t cols, uint32_t row, uint32_t k) {
    const uint8_t* p = code + static_cast<uint64_t>(row) * row_stride;
    const uint32_t w = k & 31u;
    if ((k >> 5) < (cols >> 5)) {
        const uint32_t byte = (w < 16u) ? w : (w - 16u);
        const uint8_t b = p[static_cast<uint64_t>(k >> 5) * 16u + byte];
        const uint32_t nib = (w < 16u) ? (b & 0x0Fu) : (b >> 4);
        return static_cast<int8_t>(static_cast<int32_t>((nib < 8u) ? nib : (nib - 16u)));
    }
    const uint32_t rest = cols & 31u;                 // short group of rest weights, rest/2 bytes
    if (rest == 0u || w >= rest) return 0;
    const uint32_t half = rest / 2u;
    const uint32_t byte = (w < half) ? w : (w - half);
    const uint8_t b = p[static_cast<uint64_t>(cols >> 5) * 16u + byte];
    const uint32_t nib = (w < half) ? (b & 0x0Fu) : (b >> 4);
    return static_cast<int8_t>(static_cast<int32_t>((nib < 8u) ? nib : (nib - 16u)));
}
EQ2_HD int8_t eq2_ref_q3_weight(const uint8_t* code, uint32_t row_stride, uint32_t cols, uint32_t row, uint32_t k) {
    const uint8_t* p = code + static_cast<uint64_t>(row) * row_stride;
    const uint32_t idx = k >> 5;
    if (idx >= ((cols + 31u) >> 5) || k >= cols) return 0;
    const uint8_t* blk = p + static_cast<uint64_t>(idx) * 12u;
    uint32_t w[3];
    for (uint32_t i = 0; i < 3u; ++i) {
        w[i] = 0;
        for (uint32_t b = 0; b < 4u; ++b) w[i] |= static_cast<uint32_t>(blk[i * 4u + b]) << (8u * b);
    }
    const uint32_t e = k & 31u;
    const uint32_t low = (e < 16u) ? ((w[0] >> (2u * e)) & 3u) : ((w[1] >> (2u * (e - 16u))) & 3u);
    const uint32_t c = low | (((w[2] >> e) & 1u) << 2);
    return static_cast<int8_t>(static_cast<int32_t>((c < 4u) ? c : (c - 8u)));
}
EQ2_HD int8_t eq2_ref_weight(uint32_t q3, const uint8_t* code, uint32_t row_stride, uint32_t cols, uint32_t row,
                             uint32_t k) {
    return q3 ? eq2_ref_q3_weight(code, row_stride, cols, row, k)
              : eq2_ref_q4_weight(code, row_stride, cols, row, k);
}
EQ2_HD float eq2_ref_scale(const Eq2WeightLayout& l, const uint8_t* scale, uint32_t row, uint32_t k) {
    const uint32_t idx = eq2_scale_index(l, k);
    const uint8_t* s = scale + static_cast<uint64_t>(row) * l.scale_row_stride + static_cast<uint64_t>(idx) * 2u;
    return eq2_h2f(static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 8));
}

// ---------------------------------------------------------------------------------------------------------
// Launch arguments and the single definition of a serviceable launch
// ---------------------------------------------------------------------------------------------------------
struct Eq2GuArgs {
    const Eq2ExpertUnionPlan* plan;
    const uint8_t* g_code;    // gate plane codes
    const uint8_t* g_scale;   // gate plane FP16 scales, global 32-weight groups
    Eq2WeightLayout g_lay;
    const uint8_t* u_code;    // up plane codes
    const uint8_t* u_scale;
    Eq2WeightLayout u_lay;
    const int8_t* x_q8;       // [M][d_model] routed-token activations, INT8
    const float* x_d;         // [M][blocks(d_model)] per-32-weight activation scale
    int8_t* mid_q8;           // [n_slots][ff_local] fused SiLU(gate) * up, INT8
    float* mid_d;             // [n_slots][blocks(ff_local)] per-32-column intermediate scale
    uint32_t d_model;
    uint32_t ff_local;
};
struct Eq2DownArgs {
    const Eq2ExpertUnionPlan* plan;
    const uint8_t* w_code;
    const uint8_t* w_scale;
    Eq2WeightLayout lay;
    const float* top_w;       // [M][top_k] routing weights
    const int8_t* mid_q8;
    const float* mid_d;
    float* out;               // [M][d_model]
    uint32_t d_model;
    uint32_t ff_local;
};

// Violation clauses are returned as small integer ids rather than string pointers: the device only needs "refuse or
// not", and a returned literal would materialise a PC-relative 64-bit address per return site in the SGPR file.
enum Eq2Clause : uint32_t {
    kEq2Ok = 0u,
    kEq2NullPlan, kEq2BadM, kEq2BadTopK, kEq2BadExperts, kEq2BadSlots, kEq2BadUnion, kEq2BadTpWorld,
    kEq2BadTpRank, kEq2BadExpertId,
    kEq2BadHitCount, kEq2BadSlotCount, kEq2BadCsr, kEq2BadSharedFlag, kEq2BadHint, kEq2BadOrder, kEq2BadTieOrder,
    kEq2DuplicateExpert, kEq2BadCoverage, kEq2BadStreamed, kEq2BadToken, kEq2BadSlotIdx,
    kEq2BadLayout, kEq2BadFormat, kEq2NoKTile, kEq2BadModelWidth, kEq2BadExpertWidth,
    kEq2BadGateRows, kEq2BadGateCols, kEq2BadUpLayout, kEq2NullWeights, kEq2NullActs,
    kEq2BadDownRows, kEq2BadDownCols, kEq2NullRouting, kEq2NullData
};

EQ2_HD uint32_t eq2_plan_check(const Eq2ExpertUnionPlan* p) {
    if (p == nullptr) return kEq2NullPlan;
    if (p->M == 0u || p->M > kMaxM) return kEq2BadM;
    if (p->top_k == 0u || p->top_k > kMaxTopK) return kEq2BadTopK;
    if (p->n_experts_local == 0u || p->n_experts_local > kMaxExpertId) return kEq2BadExperts;
    if (p->n_slots != p->M * p->top_k) return kEq2BadSlots;
    if (p->n_union == 0u || p->n_union > p->n_slots) return kEq2BadUnion;
    if (p->tp_world != 1u && p->tp_world != 3u) return kEq2BadTpWorld;
    if (p->tp_rank >= p->tp_world) return kEq2BadTpRank;
    uint32_t expect = 0;
    uint32_t streamed = 0;
    for (uint32_t e = 0; e < p->n_union; ++e) {
        const ExpertEntry& x = p->experts[e];
        if (x.expert_id >= p->n_experts_local) return kEq2BadExpertId;
        if (x.hit_count == 0u) return kEq2BadHitCount;
        if (x.slot_count != x.hit_count) return kEq2BadSlotCount;
        if (x.slot_begin != expect) return kEq2BadCsr;
        if (x.is_shared > 1u) return kEq2BadSharedFlag;
        if (x.use_l2_cache != eq2_use_l2_cache_for(x.hit_count, x.is_shared)) return kEq2BadHint;
        if (x.use_l2_cache == 0u) ++streamed;
        if (e != 0u) {
            const ExpertEntry& y = p->experts[e - 1u];
            if (y.hit_count < x.hit_count) return kEq2BadOrder;
            if (y.hit_count == x.hit_count && y.expert_id > x.expert_id) return kEq2BadTieOrder;
            if (y.expert_id == x.expert_id) return kEq2DuplicateExpert;
        }
        expect += x.slot_count;
    }
    if (expect != p->n_slots) return kEq2BadCoverage;
    if (streamed != p->n_streamed) return kEq2BadStreamed;
    for (uint32_t s = 0; s < p->n_slots; ++s) {
        if (p->slots[s].token_idx >= p->M) return kEq2BadToken;
        if (p->slots[s].slot_idx >= p->top_k) return kEq2BadSlotIdx;
    }
    return kEq2Ok;
}
EQ2_HD uint32_t eq2_layout_check(const Eq2WeightLayout& l, uint32_t q3) {
    // A zero tile count is reported before the generic clause so the caller can tell "no TCC tile to stagger
    // over" from "the strides disagree"; layout_ok() rejects every other tile-count inconsistency.
    if (l.num_k_tiles == 0u) return kEq2NoKTile;
    if (!eq2_layout_ok(l)) return kEq2BadLayout;
    if (l.format != static_cast<uint32_t>(q3 ? WeightFormat::VJ_Q3_DOT8 : WeightFormat::VJ_Q4_DOT8))
        return kEq2BadFormat;
    return kEq2Ok;
}
EQ2_HD uint32_t eq2_geometry_check(uint32_t d_model, uint32_t ff_local) {
    // Quantum-16 widths: the staged activation and intermediate rows are 16-byte chunks, and every weight plane's
    // code row is a whole number of 8-weight groups (checked by eq2_layout_ok).
    if (d_model == 0u || d_model > kEq2MaxD || (d_model % 16u) != 0u) return kEq2BadModelWidth;
    if (ff_local == 0u || ff_local > kEq2MaxFf || (ff_local % 16u) != 0u) return kEq2BadExpertWidth;
    return kEq2Ok;
}
EQ2_HD uint32_t eq2_gu_check(const Eq2GuArgs& a, uint32_t q3) {
    uint32_t r = eq2_plan_check(a.plan);
    if (r != kEq2Ok) return r;
    r = eq2_geometry_check(a.d_model, a.ff_local);
    if (r != kEq2Ok) return r;
    r = eq2_layout_check(a.g_lay, q3);
    if (r != kEq2Ok) return r;
    r = eq2_layout_check(a.u_lay, q3);
    if (r != kEq2Ok) return r;
    if (a.g_lay.rows != a.ff_local) return kEq2BadGateRows;
    if (a.g_lay.cols != a.d_model) return kEq2BadGateCols;
    if (a.u_lay.rows != a.g_lay.rows || a.u_lay.cols != a.g_lay.cols ||
        a.u_lay.code_row_stride != a.g_lay.code_row_stride ||
        a.u_lay.scale_row_stride != a.g_lay.scale_row_stride || a.u_lay.format != a.g_lay.format)
        return kEq2BadUpLayout;
    if (a.g_code == nullptr || a.g_scale == nullptr || a.u_code == nullptr || a.u_scale == nullptr)
        return kEq2NullWeights;
    if (a.x_q8 == nullptr || a.x_d == nullptr || a.mid_q8 == nullptr || a.mid_d == nullptr) return kEq2NullActs;
    return kEq2Ok;
}
EQ2_HD uint32_t eq2_down_check(const Eq2DownArgs& a) {
    uint32_t r = eq2_plan_check(a.plan);
    if (r != kEq2Ok) return r;
    r = eq2_geometry_check(a.d_model, a.ff_local);
    if (r != kEq2Ok) return r;
    r = eq2_layout_check(a.lay, 0u);
    if (r != kEq2Ok) return r;
    if (a.lay.rows != a.d_model) return kEq2BadDownRows;
    if (a.lay.cols != a.ff_local) return kEq2BadDownCols;
    if (a.w_code == nullptr || a.w_scale == nullptr) return kEq2NullWeights;
    if (a.top_w == nullptr || a.mid_q8 == nullptr || a.mid_d == nullptr || a.out == nullptr) return kEq2NullRouting;
    return kEq2Ok;
}
// Non-finite float data is a host-side refusal (a full data scan is not a kernel's job); a host launcher calls this
// before the launch, and the kernels additionally drop a non-finite weight scale instead of propagating it.
#if !defined(__HIP__)
inline const char* eq2_clause_text(uint32_t clause) {
    switch (clause) {
        case kEq2Ok: return nullptr;
        case kEq2NullPlan: return "moe union: null plan";
        case kEq2BadM: return "moe union: M out of range";
        case kEq2BadTopK: return "moe union: top_k out of range";
        case kEq2BadExperts: return "moe union: expert count out of range";
        case kEq2BadSlots: return "moe union: n_slots != M * top_k";
        case kEq2BadUnion: return "moe union: n_union out of range";
        case kEq2BadTpWorld: return "moe union: tp_world must be 1 or 3";
        case kEq2BadTpRank: return "moe union: tp_rank out of range";
        case kEq2BadExpertId: return "moe union: expert_id out of range";
        case kEq2BadHitCount: return "moe union: hit_count is zero";
        case kEq2BadSlotCount: return "moe union: slot_count != hit_count";
        case kEq2BadCsr: return "moe union: expert slot ranges are not contiguous";
        case kEq2BadSharedFlag: return "moe union: is_shared is not a flag";
        case kEq2BadHint: return "moe union: cache hint disagrees with hit_count";
        case kEq2BadOrder: return "moe union: experts are not sorted heaviest-first";
        case kEq2BadTieOrder: return "moe union: equal-hit experts are not in ascending id order";
        case kEq2DuplicateExpert: return "moe union: duplicate expert in union";
        case kEq2BadCoverage: return "moe union: expert ranges do not cover every slot";
        case kEq2BadStreamed: return "moe union: n_streamed disagrees with the cache hints";
        case kEq2BadToken: return "moe union: slot token_idx out of range";
        case kEq2BadSlotIdx: return "moe union: slot slot_idx out of range";
        case kEq2BadLayout: return "moe union: weight layout is not valid";
        case kEq2BadFormat: return "moe union: weight layout format does not match the kernel";
        case kEq2NoKTile: return "moe union: weight layout has no K tile";
        case kEq2BadModelWidth: return "moe union: model width out of range";
        case kEq2BadExpertWidth: return "moe union: expert width out of range";
        case kEq2BadGateRows: return "moe union: gate plane rows are not the expert width";
        case kEq2BadGateCols: return "moe union: gate plane width is not the model width";
        case kEq2BadUpLayout: return "moe union: gate and up planes do not share a layout";
        case kEq2NullWeights: return "moe union: null weight plane";
        case kEq2NullActs: return "moe union: null activation or intermediate buffer";
        case kEq2BadDownRows: return "moe union: down plane rows are not the model width";
        case kEq2BadDownCols: return "moe union: down plane width is not the expert width";
        case kEq2NullRouting: return "moe union: null routing, intermediate or output buffer";
        default: return "moe union: null data";
    }
}
inline const char* eq2_gu_violation(const Eq2GuArgs& a, uint32_t q3) { return eq2_clause_text(eq2_gu_check(a, q3)); }
inline const char* eq2_down_violation(const Eq2DownArgs& a) { return eq2_clause_text(eq2_down_check(a)); }
inline const char* eq2_data_violation(const float* v, uint32_t n, const char* what) {
    if (n != 0u && v == nullptr) return what;
    for (uint32_t i = 0; i < n; ++i)
        if (!eq2_finite(v[i])) return what;
    return nullptr;
}
#endif // !__HIP__

// ---------------------------------------------------------------------------------------------------------
// First-principles union model (scalar, same math and same reuse as the kernels, no vector transforms).
// Host only: it is a checking model, not device code, and its scalar block buffers are not register arrays.
// ---------------------------------------------------------------------------------------------------------
#if !defined(__HIP__)
void eq2_ref_gu(const Eq2GuArgs& a, uint32_t q3) {
    const Eq2ExpertUnionPlan& p = *a.plan;
    const uint32_t nblkj = eq2_blocks(a.ff_local);
    const uint32_t nbk = eq2_blocks(a.d_model);
    for (uint32_t e = 0; e < p.n_union; ++e) {
        const ExpertEntry& x = p.experts[e];
        uint32_t mask = 0;
        for (uint32_t h = 0; h < x.slot_count; ++h) mask |= 1u << p.slots[x.slot_begin + h].token_idx;
        const uint32_t erow = x.expert_id * a.g_lay.rows;
        for (uint32_t b = 0; b < nblkj; ++b) {
            const uint32_t n = (a.ff_local - b * 32u < 32u) ? (a.ff_local - b * 32u) : 32u;
            for (uint32_t t = 0; t < p.M; ++t) {
                if (((mask >> t) & 1u) == 0u) continue;
                float v[32];
                for (uint32_t c = 0; c < 32u; ++c) v[c] = 0.0f;
                for (uint32_t c = 0; c < n; ++c) {
                    const uint32_t j = b * 32u + c;
                    float ag = 0.0f, au = 0.0f;
                    for (uint32_t k = 0; k < a.d_model; ++k) {
                        const float xv = static_cast<float>(a.x_q8[static_cast<uint64_t>(t) * a.d_model + k]);
                        const float xd = a.x_d[static_cast<uint64_t>(t) * nbk + (k >> 5)];
                        const float wg = static_cast<float>(eq2_ref_weight(q3, a.g_code, a.g_lay.code_row_stride,
                                                                          a.d_model, erow + j, k)) *
                                         eq2_ref_scale(a.g_lay, a.g_scale, erow + j, k);
                        const float wu = static_cast<float>(eq2_ref_weight(q3, a.u_code, a.u_lay.code_row_stride,
                                                                          a.d_model, erow + j, k)) *
                                         eq2_ref_scale(a.u_lay, a.u_scale, erow + j, k);
                        ag += wg * xv * xd;
                        au += wu * xv * xd;
                    }
                    v[c] = eq2_silu(ag) * au;
                }
                float sc = 0.0f;
                int8_t code[32];
                eq2_quant_block(v, n, &sc, code);
                for (uint32_t h = 0; h < x.slot_count; ++h) {
                    if (p.slots[x.slot_begin + h].token_idx != t) continue;
                    const uint64_t s = x.slot_begin + h;
                    for (uint32_t c = 0; c < n; ++c) a.mid_q8[s * a.ff_local + b * 32u + c] = code[c];
                    a.mid_d[s * nblkj + b] = sc;
                }
            }
        }
    }
}
void eq2_ref_down(const Eq2DownArgs& a) {
    const Eq2ExpertUnionPlan& p = *a.plan;
    const uint32_t nblkj = eq2_blocks(a.ff_local);
    for (uint32_t t = 0; t < p.M; ++t)
        for (uint32_t r = 0; r < a.d_model; ++r) a.out[static_cast<uint64_t>(t) * a.d_model + r] = 0.0f;
    for (uint32_t e = 0; e < p.n_union; ++e) {
        const ExpertEntry& x = p.experts[e];
        const uint32_t erow = x.expert_id * a.lay.rows;
        for (uint32_t r = 0; r < a.d_model; ++r) {
            for (uint32_t h = 0; h < x.slot_count; ++h) {
                const uint32_t s = x.slot_begin + h;
                const uint32_t t = p.slots[s].token_idx;
                const float rw = a.top_w[static_cast<uint64_t>(t) * p.top_k + p.slots[s].slot_idx];
                float dp = 0.0f;
                for (uint32_t k = 0; k < a.ff_local; ++k) {
                    const float w = static_cast<float>(eq2_ref_q4_weight(a.w_code, a.lay.code_row_stride,
                                                                        a.ff_local, erow + r, k)) *
                                    eq2_ref_scale(a.lay, a.w_scale, erow + r, k);
                    const float xv = static_cast<float>(a.mid_q8[static_cast<uint64_t>(s) * a.ff_local + k]);
                    const float xd = a.mid_d[static_cast<uint64_t>(s) * nblkj + (k >> 5)];
                    dp += w * xv * xd;
                }
                a.out[static_cast<uint64_t>(t) * a.d_model + r] += rw * dp;
            }
        }
    }
}
#endif // !__HIP__

} // namespace eq2
} // namespace vegajet

// =========================================================================================================
// gfx906 device code
// =========================================================================================================
#if defined(__HIP__)

namespace vegajet {
namespace eq2 {
namespace dev {

typedef uint32_t eq2_u32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t eq2_u32x3 __attribute__((ext_vector_type(3)));

// Untyped MUBUF SRD over a global pointer: 32-bit offen, no LDS bit.
EQ2_HD __amdgpu_buffer_rsrc_t eq2_srd(const void* p) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void*>(p), static_cast<short>(0), 0x7FFFFFFFu, 0x00027000u);
}
template <uint32_t kAux>
EQ2_HD uint4 eq2_mubuf_x4(__amdgpu_buffer_rsrc_t r, uint32_t voff) {
    const eq2_u32x4 v = __builtin_amdgcn_raw_buffer_load_b128(r, voff, 0u, kAux);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
template <uint32_t kAux>
EQ2_HD uint4 eq2_mubuf_x3(__amdgpu_buffer_rsrc_t r, uint32_t voff) {
    const eq2_u32x3 v = __builtin_bit_cast(eq2_u32x3, __builtin_amdgcn_raw_buffer_load_b96(r, voff, 0u, kAux));
    return make_uint4(v[0], v[1], v[2], 0u);
}
template <uint32_t kAux>
EQ2_HD uint32_t eq2_mubuf_u32(__amdgpu_buffer_rsrc_t r, uint32_t voff) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, voff, 0u, kAux);
}
// The runtime cache hint of the current expert (mubuf_aux()): clang needs a constant aux operand, so both
// encodings exist and a wave-uniform branch picks one. Never a compile-time constant per kernel.
EQ2_HD uint4 eq2_ld_x4(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t aux) {
    if (aux == 0u) return eq2_mubuf_x4<0u>(r, voff);
    return eq2_mubuf_x4<3u>(r, voff);
}
// One 32-weight code block. A Q3 block is 12 B: a 16 B load would run past the end of the last row.
template <bool kQ3>
EQ2_HD uint4 eq2_ld_block(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t aux) {
    if (!kQ3) return eq2_ld_x4(r, voff, aux);
    if (aux == 0u) return eq2_mubuf_x3<0u>(r, voff);
    return eq2_mubuf_x3<3u>(r, voff);
}
EQ2_HD uint32_t eq2_ld_u32(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t aux) {
    if (aux == 0u) return eq2_mubuf_u32<0u>(r, voff);
    return eq2_mubuf_u32<3u>(r, voff);
}
// FP16 scale of one local scale group, read 4-byte aligned and shifted out of the dword.
EQ2_HD float eq2_ld_scale(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t aux) {
    return eq2_h2f(eq2_ld_u32(r, voff & ~3u, aux) >> (8u * (voff & 3u)));
}
// A scale that does not decode to a finite value is dropped (its block contributes 0) instead of poisoning every
// accumulator of the token with a NaN.
EQ2_HD float eq2_ld_scale_ok(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t aux) {
    const float d = eq2_ld_scale(r, voff, aux);
    return eq2_finite(d) ? d : 0.0f;
}
EQ2_HD uint32_t eq2_lds_addr(const void* p) { return static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p)); }
EQ2_HD void eq2_ds_write_b128(uint32_t lds_addr, uint4 v) {
    const eq2_u32x4 d = {v.x, v.y, v.z, v.w};
    asm volatile("ds_write_b128 %0, %1" ::"v"(lds_addr), "v"(d) : "memory");
}
EQ2_HD void eq2_ds_write_f32(uint32_t lds_addr, float v) {
    asm volatile("ds_write_b32 %0, %1" ::"v"(lds_addr), "v"(v) : "memory");
}
EQ2_HD float eq2_ds_read_f32(uint32_t lds_addr) {
    float v;
    asm volatile("ds_read_b32 %0, %1" : "=v"(v) : "v"(lds_addr) : "memory");
    return v;
}
EQ2_HD uint4 eq2_ds_read_b128(uint32_t lds_addr) {
    eq2_u32x4 d;
    asm volatile("ds_read_b128 %0, %1" : "=v"(d) : "v"(lds_addr) : "memory");
    return make_uint4(d[0], d[1], d[2], d[3]);
}
// 16-lane butterfly sum (the lane group that owns one output row or one output column).
EQ2_HD float eq2_sum16(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));
    return v;
}
EQ2_HD float eq2_max2(float a, float b) { return (a > b) ? a : b; }
// 32-lane butterfly maximum (one INT8 quantisation block per 32 lanes of a wave).
EQ2_HD float eq2_max32(float v) {
    // ds_swizzle bit-mask mode (and = 0x1F, xor = 16 / 8 / 4 / 2 / 1): a 32-lane butterfly with no lane-id VGPRs.
    // The pattern is an immediate, so the five steps are written out.
    v = eq2_max2(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F)));
    v = eq2_max2(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F)));
    v = eq2_max2(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F)));
    v = eq2_max2(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x081F)));
    v = eq2_max2(v, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x041F)));
    return v;
}
// Stages one 16 B chunk of INT8 activations from global into LDS, zero filling the bytes past the end of the row.
EQ2_HD void eq2_stage16_plain(const int8_t* base, uint64_t src_off, uint32_t valid, uint32_t lds_addr) {
    if (valid >= 16u) {
        const uint4 v = *reinterpret_cast<const uint4*>(base + src_off);
        eq2_ds_write_b128(lds_addr, v);
    } else if (valid >= 8u) {
        const uint2 v = *reinterpret_cast<const uint2*>(base + src_off);
        eq2_ds_write_b128(lds_addr, make_uint4(v.x, v.y, 0u, 0u));
    } else if (valid >= 4u) {
        const uint32_t v = *reinterpret_cast<const uint32_t*>(base + src_off);
        eq2_ds_write_b128(lds_addr, make_uint4(v, 0u, 0u, 0u));
    } else {
        eq2_ds_write_b128(lds_addr, make_uint4(0u, 0u, 0u, 0u));
    }
}
// Stages one 16 B chunk from a weight plane through the hinted MUBUF path.
EQ2_HD void eq2_stage16(__amdgpu_buffer_rsrc_t r, uint64_t src_off, uint32_t valid, uint32_t lds_addr) {
    if (valid >= 16u) {
        eq2_ds_write_b128(lds_addr, eq2_mubuf_x4<0u>(r, static_cast<uint32_t>(src_off)));
    } else if (valid >= 8u) {
        const uint4 v = eq2_mubuf_x4<0u>(r, static_cast<uint32_t>(src_off));
        eq2_ds_write_b128(lds_addr, make_uint4(v.x, v.y, 0u, 0u));
    } else if (valid >= 4u) {
        const uint4 v = eq2_mubuf_x4<0u>(r, static_cast<uint32_t>(src_off));
        eq2_ds_write_b128(lds_addr, make_uint4(v.x, 0u, 0u, 0u));
    } else {
        eq2_ds_write_b128(lds_addr, make_uint4(0u, 0u, 0u, 0u));
    }
}

// One decoded block against every routed token of the current expert: group A columns are scaled with d_lo, group B
// columns with d_hi, which is the ABI's global 32-weight scale grid. Both nibble halves are accumulated from the same
// activation read, and each unrolled token body is closed with a scheduling barrier: without it the scheduler hoists
// all kMaxM bodies' activation and dot state and the kernel cannot fit in 64 VGPRs with zero spills.
EQ2_HD void eq2_gu_tokens(const uint32_t* ew, uint32_t act_base, uint32_t blk, float d_lo, float d_hi,
                          const float* x_d, uint32_t nblk, uint32_t M, uint32_t mask, float* acc) {
    VJ_EQ2_UNROLL
    for (uint32_t t = 0; t < kMaxM; ++t) {
        if (t >= M || ((mask >> t) & 1u) == 0u) continue;
        const uint32_t ab = act_base + t * kEq2ActSlice + blk * 32u;
        const uint4 xa = eq2_ds_read_b128(ab);
        const uint4 xb = eq2_ds_read_b128(ab + 16u);
        const uint32_t act[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const float xd = x_d[static_cast<uint64_t>(t) * nblk + blk];
        const float px = eq2_finite(xd) ? xd : 0.0f;
        int32_t da, db;
        eq2_dot_flat(ew, act, &da, &db);
        acc[t] = __builtin_fmaf(d_lo * px, static_cast<float>(da), acc[t]);
        acc[t] = __builtin_fmaf(d_hi * px, static_cast<float>(db), acc[t]);
        __builtin_amdgcn_sched_barrier(0);
    }
}

// -------------------------------------------------------------------------------------------------------
// Gate+Up body, shared by the VJ_Q4_DOT8 and the zero-LUT VJ_Q3_DOT8 kernel through kQ3.
//   grid  = (ceil(ff_local / kEq2TileCols), n_union, 1), block = kEq2Threads: one union expert per workgroup, so
//   the plan's expert CSR is read once and the expert's weight rows are streamed once for every slot it serves.
//   Group gid (0..15) owns output column j0 + rd * 16 + gid; lane16 owns the 32-weight K block lane16 of each
//   16-block chunk.
//   The per-lane K partials of every routed token live in LDS (t * kEq2Threads + lane for gate, the same plus
//   kMaxM * kEq2Threads for up) instead of a register array: kMaxM unrolled register accumulators plus each body's
//   live activation block do not fit the 64 VGPR / 102 SGPR budget on gfx906, and a single copy of the chunk loop is
//   what keeps the wave-uniform address state small enough to avoid SGPR spills.
// -------------------------------------------------------------------------------------------------------
// Accumulates one decoded block against every routed token of the current expert. d_lo scales the block's group A
// columns (0..15) and d_hi group B (16..31), which is the ABI's global 32-weight scale grid.
EQ2_HD void eq2_gu_tokens(const uint32_t* ew, uint32_t act_base, uint32_t xd_base, uint32_t acc_off, uint32_t blk,
                          uint32_t tid, uint32_t M, uint32_t mask, float d_lo, float d_hi) {
    for (uint32_t t = 0; t < M; ++t) {
        if (((mask >> t) & 1u) == 0u) continue;
        const uint32_t ab = act_base + t * kEq2ActSlice + blk * 32u;
        const uint4 xa = eq2_ds_read_b128(ab);
        const uint4 xb = eq2_ds_read_b128(ab + 16u);
        const uint32_t act[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        const float xd = eq2_ds_read_f32(xd_base + t * 64u + (tid & 15u) * 4u);
        const float px = eq2_finite(xd) ? xd : 0.0f;
        int32_t da, db;
        eq2_dot_flat(ew, act, &da, &db);
        const uint32_t aoff = acc_off + (t * kEq2Threads + tid) * 4u;
        float acc = eq2_ds_read_f32(aoff);
        acc = __builtin_fmaf(d_lo * px, static_cast<float>(da), acc);
        acc = __builtin_fmaf(d_hi * px, static_cast<float>(db), acc);
        eq2_ds_write_f32(aoff, acc);
    }
}

template <bool kQ3>
__device__ __forceinline__ void eq2_gu_body(const Eq2GuArgs& a) {
    if (eq2_gu_check(a, kQ3 ? 1u : 0u) != kEq2Ok) return;  // fail closed: no store is executed
    const Eq2ExpertUnionPlan& p = *a.plan;
    const uint32_t tid = threadIdx.x & (kEq2Threads - 1u);
    const uint32_t gid = tid >> 4;
    const uint32_t lane16 = tid & 15u;
    const uint32_t j0 = blockIdx.x * kEq2TileCols;
    const uint32_t eu = blockIdx.y;
    if (j0 >= a.ff_local || eu >= p.n_union) return;

    const Eq2WeightLayout& lay = a.g_lay;   // the up plane shares it (checked)
    const ExpertEntry& ex = p.experts[eu];
    const uint32_t aux = eq2_mubuf_aux(ex.use_l2_cache);  // runtime cache hint of this expert
    const uint32_t sbeg = ex.slot_begin;
    const uint32_t scnt = ex.slot_count;
    const uint32_t rowoff = ex.expert_id * lay.rows;
    const uint32_t stride = lay.code_row_stride;
    const uint32_t sstride = lay.scale_row_stride;
    const uint32_t ff = a.ff_local;
    const uint32_t d_model = a.d_model;
    const uint32_t nblk = eq2_blocks(d_model);
    const uint32_t nfull = d_model >> 5;
    const uint32_t tail = d_model & 31u;
    const uint32_t nch = eq2_chunks(d_model);
    const uint32_t start = eq2_k_start(blockIdx.x, lay.num_k_tiles) % nch;
    const uint32_t nblkj = eq2_blocks(ff);
    const uint32_t M = p.M;
    const uint32_t cbytes = kQ3 ? 12u : 16u;   // code bytes per 32-weight block of this format
    const uint32_t nwshort = tail >> 3;        // code words of a short Q4 remainder group (1..3)

    __shared__ uint32_t sm_act[kMaxM * (kEq2ActSlice / 4u)];
    __shared__ uint32_t sm_xd[kMaxM * 16u];
    __shared__ float sm_acc[2u * kMaxM * kEq2Threads];
    __shared__ uint32_t sm_prod[kLdsTileBytes / 4u];
    const uint32_t act_base = eq2_lds_addr(sm_act);
    const uint32_t xd_base = eq2_lds_addr(sm_xd);
    const uint32_t acc_base = eq2_lds_addr(sm_acc);
    const uint32_t acc_up = acc_base + kMaxM * kEq2Threads * 4u;
    const uint32_t prod_base = eq2_lds_addr(sm_prod);

    const __amdgpu_buffer_rsrc_t rg = eq2_srd(a.g_code);
    const __amdgpu_buffer_rsrc_t ru = eq2_srd(a.u_code);
    const __amdgpu_buffer_rsrc_t rg_s = eq2_srd(a.g_scale);
    const __amdgpu_buffer_rsrc_t ru_s = eq2_srd(a.u_scale);

    uint32_t mask = 0;
    for (uint32_t h = 0; h < scnt; ++h) mask |= 1u << p.slots[sbeg + h].token_idx;

    VJ_EQ2_UNROLL_1
    for (uint32_t rd = 0; rd < kEq2TileCols / 16u; ++rd) {
        const uint32_t j = j0 + rd * 16u + gid;
        const bool jok = (j < ff);
        VJ_EQ2_UNROLL
        for (uint32_t t = 0; t < 2u * kMaxM; ++t) eq2_ds_write_f32(acc_base + (t * kEq2Threads + tid) * 4u, 0.0f);

        VJ_EQ2_UNROLL_1
        for (uint32_t ci = 0; ci < nch; ++ci) {
            const uint32_t ch = (ci + start) % nch;
            // Stage this K chunk's activation slice and activation scales for the routed tokens.
            if (tid < 32u * M) {
                const uint32_t t = tid >> 5;
                const uint32_t off = ch * kEq2ActSlice + (tid & 31u) * 16u;
                const uint32_t valid = (off < d_model) ? (d_model - off) : 0u;
                eq2_stage16_plain(a.x_q8, static_cast<uint64_t>(t) * d_model + off, valid,
                                  act_base + t * kEq2ActSlice + (tid & 31u) * 16u);
            }
            if (tid < 16u * M) {
                const uint32_t t = tid >> 4;
                const uint32_t b = ch * 16u + (tid & 15u);
                const float xd = (b < nblk) ? a.x_d[static_cast<uint64_t>(t) * nblk + b] : 0.0f;
                eq2_ds_write_f32(xd_base + t * 64u + (tid & 15u) * 4u, eq2_finite(xd) ? xd : 0.0f);
            }
            __syncthreads();

            const uint32_t blk = ch * 16u + lane16;
            // One decode path: a whole block, a short shard remainder and a Q3 block all expand to the same flat
            // INT8 form and share the same dot and token loop; only the code offset differs.
            if (jok && (blk < nfull || (blk == nfull && tail != 0u))) {
                const uint32_t gc = blk * 32u;
                const uint32_t goff = (rowoff + j) * stride + blk * cbytes;
                const uint32_t soff = (rowoff + j) * sstride;
                uint32_t ew[8];
                // Gate first, then up: each plane's codes (and its two group scales) are read, expanded and consumed
                // before the next plane is touched, so only one 16 B code block and one 8-dword INT8 block are live.
                {
                    const float dga = eq2_ld_scale_ok(rg_s, soff + eq2_scale_index(lay, gc) * 2u, aux);
                    const float dgb = eq2_ld_scale_ok(rg_s, soff + eq2_scale_index(lay, gc + 16u) * 2u, aux);
                    const uint4 cg = eq2_ld_block<kQ3>(rg, goff, aux);
                    const uint32_t bg[4] = {cg.x, cg.y, cg.z, cg.w};
                    if (kQ3) {
                        // A shard's last block is a whole 12 B block whose weights past the shard end are zero.
                        eq2_expand_q3(bg, ew);
                    } else if (blk < nfull) {
                        eq2_expand_q4_block(bg, ew);
                    } else {
                        eq2_expand_q4_short(bg, nwshort, ew);
                    }
                    eq2_gu_tokens(ew, act_base, xd_base, acc_base, blk, tid, M, mask, dga, dgb);
                }
                {
                    const float dua = eq2_ld_scale_ok(ru_s, soff + eq2_scale_index(lay, gc) * 2u, aux);
                    const float dub = eq2_ld_scale_ok(ru_s, soff + eq2_scale_index(lay, gc + 16u) * 2u, aux);
                    const uint4 cu = eq2_ld_block<kQ3>(ru, goff, aux);
                    const uint32_t bu[4] = {cu.x, cu.y, cu.z, cu.w};
                    if (kQ3) {
                        eq2_expand_q3(bu, ew);
                    } else if (blk < nfull) {
                        eq2_expand_q4_block(bu, ew);
                    } else {
                        eq2_expand_q4_short(bu, nwshort, ew);
                    }
                    eq2_gu_tokens(ew, act_base, xd_base, acc_up, blk, tid, M, mask, dua, dub);
                }
            }
            __syncthreads();
        }
        // Fuse SiLU(gate) * up: the 16-lane reduction of both K passes, staged in the ABI product tile (row = column
        // of the tile, column = token). lane16 == 0 owns the value.
        VJ_EQ2_UNROLL_1
        for (uint32_t t = 0; t < M; ++t) {
            if (((mask >> t) & 1u) == 0u) continue;
            const float g = eq2_sum16(eq2_ds_read_f32(acc_base + (t * kEq2Threads + tid) * 4u));
            const float u = eq2_sum16(eq2_ds_read_f32(acc_up + (t * kEq2Threads + tid) * 4u));
            if (lane16 == 0u && jok)
                eq2_ds_write_f32(prod_base + (rd * 16u + gid) * kLdsRowStrideBytes + t * 4u, eq2_silu(g) * u);
        }
        __syncthreads();
    }
    // Quantise and write: 32 lanes of one half wave own one 32-column block of one token.
    const uint32_t tok = tid >> 5;
    const uint32_t jl = tid & 31u;
    const uint32_t j = j0 + jl;
    const bool live = (tok < M) && (((mask >> tok) & 1u) != 0u) && (j < ff);
    const float v = live ? eq2_ds_read_f32(prod_base + jl * kLdsRowStrideBytes + tok * 4u) : 0.0f;
    const float mx = eq2_max32((v < 0.0f) ? -v : v);
    const float rcp = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    const float scale = (mx > 0.0f) ? (mx / 127.0f) : 0.0f;
    float q = eq2_rne(v * rcp);
    if (q > 127.0f) q = 127.0f;
    if (q < -127.0f) q = -127.0f;
    const int8_t code = static_cast<int8_t>(static_cast<int32_t>(q));
    if (live) {
        for (uint32_t h = 0; h < scnt; ++h) {
            if (p.slots[sbeg + h].token_idx != tok) continue;
            const uint64_t s = sbeg + h;
            a.mid_q8[s * ff + j] = code;
            if (jl == 0u) a.mid_d[s * nblkj + blockIdx.x] = scale;
        }
    }
}

// -------------------------------------------------------------------------------------------------------
// Down body: one 16-lane group per output row, runtime token accumulators, one weight pass per expert.
//   grid = (ceil(d_model / 16), 1, 1), block = kEq2Threads.
// -------------------------------------------------------------------------------------------------------
EQ2_HD void eq2_down_hits(const uint32_t* ew, uint32_t act_base, uint32_t blk, uint32_t nh, uint32_t sbeg,
                          uint32_t hg, float dwa, float dwb, const Eq2ExpertUnionPlan& p, const float* top_w,
                          const float* mid_d, uint32_t nblkj, float* acc) {
    for (uint32_t hl = 0; hl < nh; ++hl) {
        const uint32_t s = sbeg + hg + hl;
        const uint32_t t = p.slots[s].token_idx;
        const float rwg = top_w[static_cast<uint64_t>(t) * p.top_k + p.slots[s].slot_idx];
        const float px = mid_d[static_cast<uint64_t>(s) * nblkj + blk];
        const uint32_t ab = act_base + hl * kEq2ActSlice + blk * 32u;
        const uint4 xa = eq2_ds_read_b128(ab);
        const uint4 xb = eq2_ds_read_b128(ab + 16u);
        const uint32_t act[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        int32_t da, db;
        eq2_dot_flat(ew, act, &da, &db);
        const float f = (eq2_finite(rwg) && eq2_finite(px)) ? rwg * px : 0.0f;
        const float ca = f * dwa;
        const float cb = f * dwb;
        // The token index is wave-uniform; a compile-time compare keeps the accumulator in the VGPR file.
        VJ_EQ2_UNROLL
        for (uint32_t u = 0; u < kMaxM; ++u) {
            if (u == t) {
                acc[u] = __builtin_fmaf(ca, static_cast<float>(da), acc[u]);
                acc[u] = __builtin_fmaf(cb, static_cast<float>(db), acc[u]);
            }
        }
    }
}

__device__ __forceinline__ void eq2_down_body(const Eq2DownArgs& a) {
    if (eq2_down_check(a) != kEq2Ok) return;
    const Eq2ExpertUnionPlan& p = *a.plan;
    const uint32_t tid = threadIdx.x & (kEq2Threads - 1u);
    const uint32_t gid = tid >> 4;
    const uint32_t lane16 = tid & 15u;
    const uint32_t wg = blockIdx.x;
    const uint32_t row = wg * 16u + gid;
    const bool rowok = row < a.d_model;

    const uint32_t ff = a.ff_local;
    const uint32_t nfull = ff >> 5;
    const uint32_t tail = ff & 31u;
    const uint32_t nch = eq2_chunks(ff);
    const uint32_t start = eq2_k_start(wg, a.lay.num_k_tiles) % nch;
    const uint32_t nblkj = eq2_blocks(ff);
    const uint32_t M = p.M;

    __shared__ uint32_t sm_act[kEq2HitStage * (kEq2ActSlice / 4u)];
    const uint32_t act_base = eq2_lds_addr(sm_act);

    const __amdgpu_buffer_rsrc_t rw = eq2_srd(a.w_code);
    const __amdgpu_buffer_rsrc_t rw_s = eq2_srd(a.w_scale);
    const uint32_t w_stride = a.lay.code_row_stride;
    const uint32_t w_sstride = a.lay.scale_row_stride;

    float acc[kMaxM];
    VJ_EQ2_UNROLL
    for (uint32_t t = 0; t < kMaxM; ++t) acc[t] = 0.0f;

    for (uint32_t e = 0; e < p.n_union; ++e) {
        const ExpertEntry& ex = p.experts[e];
        const uint32_t aux = eq2_mubuf_aux(ex.use_l2_cache);
        const uint32_t sbeg = ex.slot_begin;
        const uint32_t scnt = ex.slot_count;
        const uint32_t erow = ex.expert_id * a.lay.rows;
        #pragma nounroll
        for (uint32_t ci = 0; ci < nch; ++ci) {
            const uint32_t ch = (ci + start) % nch;
            const uint32_t blk = ch * 16u + lane16;
            uint32_t ew[8];
            uint32_t nw = 0;
            float dwa = 0.0f, dwb = 0.0f;
            if (rowok) {
                const uint32_t voff = (erow + row) * w_stride;
                if (blk < nfull) {
                    const uint4 cw = eq2_ld_x4(rw, voff + blk * 16u, aux);
                    const uint32_t bg[4] = {cw.x, cw.y, cw.z, cw.w};
                    eq2_expand_q4_block(bg, ew);
                    nw = 4u;
                } else if (blk == nfull && tail != 0u) {
                    const uint4 cw = eq2_ld_x4(rw, voff + blk * 16u, aux);
                    const uint32_t bg[3] = {cw.x, cw.y, cw.z};
                    eq2_expand_q4_short(bg, tail >> 3, ew);
                    nw = tail >> 3;
                }
                if (nw != 0u) {
                    const uint32_t gc = blk * 32u;
                    dwa = eq2_ld_scale_ok(rw_s, (erow + row) * w_sstride + eq2_scale_index(a.lay, gc) * 2u, aux);
                    dwb = eq2_ld_scale_ok(rw_s, (erow + row) * w_sstride +
                                                     eq2_scale_index(a.lay, gc + 16u) * 2u, aux);
                }
            }
            // Stage the INT8 intermediate of up to kEq2HitStage slots for this K chunk, then dot every one of them
            // against the weight block already in registers: one weight pass per expert, no per-slot re-read.
            for (uint32_t hg = 0; hg < scnt; hg += kEq2HitStage) {
                const uint32_t nh = (scnt - hg < kEq2HitStage) ? (scnt - hg) : kEq2HitStage;
                if (tid < nh * 32u) {
                    const uint32_t hl = tid >> 5;
                    const uint32_t off = ch * kEq2ActSlice + (tid & 31u) * 16u;
                    const uint32_t valid = (off < ff) ? (ff - off) : 0u;
                    eq2_stage16_plain(a.mid_q8, static_cast<uint64_t>(sbeg + hg + hl) * ff + off, valid,
                                      act_base + hl * kEq2ActSlice + (tid & 31u) * 16u);
                }
                __syncthreads();
                if (nw != 0u) eq2_down_hits(ew, act_base, blk, nh, sbeg, hg, dwa, dwb, p, a.top_w, a.mid_d, nblkj, acc);
                __syncthreads();
            }
        }
    }
    VJ_EQ2_UNROLL
    for (uint32_t t = 0; t < kMaxM; ++t) {
        if (t >= M) continue;
        const float s = eq2_sum16(acc[t]);
        if (lane16 == 0u && rowok) a.out[static_cast<uint64_t>(t) * a.d_model + row] = s;
    }
}

} // namespace dev
} // namespace eq2
} // namespace vegajet

// =========================================================================================================
// Exported kernels (names and classes fixed by ops/kernels/hsaco_gates.txt)
// =========================================================================================================
extern "C" __global__ __launch_bounds__(vegajet::eq2::kEq2Threads) __attribute__((amdgpu_num_vgpr(64)))
void vj_moe_eq2_gu_dot8_kernel(
    const vegajet::eq2::Eq2ExpertUnionPlan* __restrict__ plan,
    const uint8_t* __restrict__ g_code, const uint8_t* __restrict__ g_scale,
    vegajet::eq2::Eq2WeightLayout g_lay,
    const uint8_t* __restrict__ u_code, const uint8_t* __restrict__ u_scale,
    vegajet::eq2::Eq2WeightLayout u_lay,
    const int8_t* __restrict__ x_q8, const float* __restrict__ x_d,
    int8_t* __restrict__ mid_q8, float* __restrict__ mid_d,
    uint32_t d_model, uint32_t ff_local) {
    const vegajet::eq2::Eq2GuArgs a{plan, g_code, g_scale, g_lay, u_code, u_scale, u_lay,
                                    x_q8, x_d, mid_q8, mid_d, d_model, ff_local};
    vegajet::eq2::dev::eq2_gu_body<false>(a);
}

extern "C" __global__ __launch_bounds__(vegajet::eq2::kEq2Threads) __attribute__((amdgpu_num_vgpr(64)))
void vj_moe_eq2_gu_q3_kernel(
    const vegajet::eq2::Eq2ExpertUnionPlan* __restrict__ plan,
    const uint8_t* __restrict__ g_code, const uint8_t* __restrict__ g_scale,
    vegajet::eq2::Eq2WeightLayout g_lay,
    const uint8_t* __restrict__ u_code, const uint8_t* __restrict__ u_scale,
    vegajet::eq2::Eq2WeightLayout u_lay,
    const int8_t* __restrict__ x_q8, const float* __restrict__ x_d,
    int8_t* __restrict__ mid_q8, float* __restrict__ mid_d,
    uint32_t d_model, uint32_t ff_local) {
    const vegajet::eq2::Eq2GuArgs a{plan, g_code, g_scale, g_lay, u_code, u_scale, u_lay,
                                    x_q8, x_d, mid_q8, mid_d, d_model, ff_local};
    vegajet::eq2::dev::eq2_gu_body<true>(a);
}

extern "C" __global__ __launch_bounds__(vegajet::eq2::kEq2Threads)
void vj_moe_eq2_down_dot8_kernel(
    const vegajet::eq2::Eq2ExpertUnionPlan* __restrict__ plan,
    const uint8_t* __restrict__ w_code, const uint8_t* __restrict__ w_scale,
    vegajet::eq2::Eq2WeightLayout lay,
    const float* __restrict__ top_w,
    const int8_t* __restrict__ mid_q8, const float* __restrict__ mid_d,
    float* __restrict__ out,
    uint32_t d_model, uint32_t ff_local) {
    const vegajet::eq2::Eq2DownArgs a{plan, w_code, w_scale, lay, top_w, mid_q8, mid_d, out, d_model, ff_local};
    vegajet::eq2::dev::eq2_down_body(a);
}

#endif // __HIP__

#undef VJ_EQ2_UNROLL
#undef VJ_EQ2_UNROLL_1

#endif // VJ_MOE_EQ2_HIP_INCLUDED
