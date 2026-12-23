// SPDX-License-Identifier: AGPL-3.0-only
// Expert-indexed GemvIqPacked for routed experts kept lossless at their disk bits (VJ_IQ_PACKED): one kernel per GGML
// type, so each carries exactly one decoder. The super-kernels refuse this shape -- four rebased planes next to six
// decoder instantiations cost 52 B of scratch there (ops/kernels/vj_universal_vm.hip, gemv_iq_packed) -- and the
// engine (core/vm_engine.cpp) launches vj_vm_moe_iq_<type> for each Kernel::MoeIq launch, by the bound tensor's type.
//
// Launch: num_ops == 1, the op is GemvIqPacked with Flag::ExpertIndexed; ptr0 -> IqGemvDesc (planes = expert 0's slab,
// x FP32, y FP32 [k][rows]), ptr1 -> VjExpertIqGemvDesc (ids u32[k] as MoeRouterTopK writes them, the three per-expert
// plane strides, x_stride bytes per selected expert: 0 = shared x for gate / up, rows of the activation for down).
// rows == 0 or cols == 0 (this rank holds no slice) is no work. Any other shape, a type that is not this kernel's, a
// missing stride or an id >= experts sets status bit 0 and writes nothing.
//
// vj_vm_moe_iq_16 also takes the fused gate + up + clamped SwiGLU launch (VEGAJET_FUSE_MOE_IQ_GU, num_ops == 4:
// [0] gate GemvIqPacked, [1] up GemvIqPacked, [2] GridBarrier, [3] ActMulF32 -> ea [k][rows]); eg / eu are not written.
//
// ---- single-launch gate + up + SwiGLU + down (opus-a-ffn, VEGAJET_FUSE_MOE_IQ_GUDI) -----------------------------
// vj_vm_moe_iq_16_22 (its own symbol: inlined next to the 1-op / 4-op paths, vj_vm_moe_iq_16 would exceed the
// 24 KiB code gate) takes num_ops == 6: [0] gate, [1] up (IQ2_XXS), [2] GridBarrier, [3] ActMulF32 -> ea,
// [4] GridBarrier, [5] down GemvIqPacked (IQ2_S, cols == gate rows == 512, x = ea, x_stride = 4 * cols) -> ed.
// There is no grid barrier: down of selected slot j reads only ea[j][*], so each workgroup waits for the slots its
// down range touches, not for the grid. Both phases split their (slot-major) two-row units contiguously over the
// grid exactly as the 4-op / 1-op launches do, so the arithmetic (and every result bit) is that of gu + di.
//   * Handoff counters live in the two GridBarrier scratch slots the engine already binds (ptr0, 128 B each):
//     done[j] = pr[2].ptr0 u32[j], ack[j] = pr[4].ptr0 u32[j] (k <= 32). Producer: after its ea stores have retired
//     (explicit s_waitcnt vmcnt(0): the stores are untracked) and an s_barrier, lane 0 adds, per slot j its gate/up
//     range touches, the number of its units in j (release, agent scope). done[j] == ceil(rows / 2) means ea[j] is
//     complete. Consumer: wave 0 polls done[j] (glc) for every j of its down range, bounded by s_memrealtime at
//     2 s (timeout: status bit 1, i.e. |= 2, and the launch finishes with undefined ed instead of hanging); then
//     s_barrier + buffer_wbinvl1_vol (acquire) in every wave before ea is read.
//   * Self-reset: after its wait each consumer adds its down-unit count of j to ack[j]; the one that completes
//     ceil(down rows / 2) is the last reader of done[j] (every other consumer of j acked after it saw done[j]
//     complete), so it zeroes done[j] and ack[j]. The barrier region is zeroed only at sequence reset; the counters
//     are back at 0 at the end of every launch, so successive layers and tokens can reuse the slots.
//   * Liveness needs every workgroup resident (as any in-kernel grid barrier): 240 WGs x 4 waves at <= 48 VGPRs /
//     12 KiB LDS fit 5 WGs per CU on 60 CUs. A workgroup only waits after it has produced all of its own ea rows.
//   * LDS: gate/up use the IQ2_XXS grid + signs + x (12 KiB); after the producer barrier the same 12 KiB are rebuilt
//     as the IQ2_S grid (8 KiB) + signs (2 KiB) while the other slots finish, so the LDS footprint is unchanged.
//
// ---- opus-c (vj_vm_moe_iq_16_22 only; every other kernel's code is byte-identical to opus-a / opus1) ----------------
// Same results bit for bit (same units, lanes, chains, butterflies); what changes is how long the launch waits:
//   * Prologue: the descriptor checks read level by level (6 op descriptors | 6 GEMV descriptors | ids, eight per
//     wait) with one branch per level, instead of ~45 dependent s_load -> s_waitcnt -> branch steps. The x staging and
//     the IQ2_S table re-carve keep all of a thread's loads in flight (opus-a: load / vmcnt(0) / write per item).
//   * Down (gudi_iq2s_stream): each quad fetches its 24 useful bytes per unit with three plane-uniform loads (one
//     register each, DPP quad_perm hands every lane its bytes; mq::dense_iq2s_*), not seven byte loads per lane.
//     That fits a 3-slot ring (two units in flight) at 48 VGPRs. Its loads are asm that SIInsertWaitcnts does not
//     track, waited by explicit vmcnt(6) per unit: with compiler loads the allocator's slot copies at the back edge
//     made the pass wait vmcnt(0) once per pass. tools/ringcheck.py proves the built ISA never touches a pending ring
//     register; tests/test_gudi_dense.cpp proves every lane decodes the same fields as iq2s_stream2.
//   * Gate / up (gudi_xxs_stream): iq2xxs_stream<2> unchanged, as a private copy (shared, its lambdas let this kernel
//     perturb vj_vm_moe_iq_16's inlining). Planes of the down matrix must be 4-byte (index, sign) / 2-byte (scale)
//     aligned, strides included; otherwise the launch is refused (status bit 0) like any other unsupported shape.
//
// ---- opus-k (vj_vm_moe_iq_16_22 only): int8 activations + v_dot4_i32_i8 -- NOT bit-exact ---------------------------
// The 6-op kernel no longer follows the bit-exact contract below; every other kernel still does (and is unchanged).
//   * Weights: read in place, same planes and bytes. Every IQ2_XXS / IQ2_S grid byte is 8, 25 or 43, so apply_signs
//     gives the exact signed int8 weight: the weight side adds no error.
//   * Activations: quantized per 32-float block (= one IQ sub-block), q = rint(x * 127 / amax), xs8 = amax / 127 / 8.
//     Gate / up: x once per workgroup into LDS (1.5 KiB int8 + 192 B scales instead of 6.75 KiB FP32). Down: ea per
//     lane at each expert switch into 4 packed registers + 2 scales (6 VGPRs instead of 16).
//   * 8 weights of a lane: two v_dot4_i32_i8, v_mul_i32_i24 by (2 s + 1), cvt, mul by xs8, v_fma_mix_f32 with the f16
//     d. One FP32 chain per lane and matrix (was two), so the row reduction is one xred32.
//   * Gate / up ring: untracked asm loads with an explicit vmcnt(12) per step, whole 3-step passes (opus-c's down-ring
//     scheme); with compiler loads the new register assignment made the waitcnt pass drain the ring once per cycle.
//   * Accuracy (tests/test_dp4a_accuracy.cpp, CPU): per GEMV cos 0.99998-0.99999, rel. L2 error 0.50-0.71 % (gaussian /
//     laplace x), ~1.1-1.2 % with outlier channels; gate -> SwiGLU -> down end to end 1.1 % / 1.8 %.
//
// ---- opus-v (vj_vm_moe_iq_16_22 only): opus-k's streams + three serial-path wins of opus-o; results bit-identical --
//   * wave_range's uint64 divisions (~100 SALU each, 12 on the serial path) replaced by mq::range_bound (32-bit, exact
//     for nwg < 16384, which is now required; status bit 0 otherwise). .text 20 920 -> 17 108 B.
//   * x staging overlaps the first two gate / up ring slots (untracked x loads, explicit vmcnt(12) in stage()).
//   * Down: opus-k's 3-slot ring, its first two units requested before the handoff wait (handoff() callback).
//   * Register-pressure fixes for 0 spills: status pointer parked in LDS (kGudiStatusSlot, every refusal reads it
//     back), k / rows laundered and gd opaque in gudi_down, uniform-base x reload (load_x16s).
//   * opus-k's gate / up stream itself is unchanged (no dense / unrolled gate / up: that cost opus-o 2.4 KB of .text).
// ---- stream paths (opus1-moe) -------------------------------------------------------------------------------------
// The per-row walk (one wave per row, 64 lanes x 4 weights per 256-block) had ~66 B of weights in flight per wave:
// latency bound at ~54 GB/s. The stream paths keep the exact arithmetic of that walk and change only who computes it:
//   * Bit-exact contract. Row r is sum over 64 "virtual lanes" L of P_L, P_L = serial fma chain (from +0.0f) over
//     k = 256c + 4L + t (c = 0..nb-1, t = 0..3) of w[k] * x[k], combined by the xor-32/16/8/4/2/1 butterfly of
//     wave_sum(). Any physical placement of the 64 chains is exact as long as each chain keeps its order and the
//     butterfly keeps its pairing (IEEE add is commutative, so x + shfl(x) is the same value in both partners).
//   * Layout: a wave covers 2 rows (q = lane >> 5); lane (q, i = (lane >> 2) & 7, l = lane & 3) owns the 8-weight
//     group (sub-block i, group l) = virtual lanes 8i + 2l (+0 / +1, held as acc[0] / acc[1]). One metadata decode
//     per 8 weights instead of per 4, per-lane unique index bytes, and 2 x 66 (IQ2_XXS) / 2 x 82 (IQ2_S) B per block.
//     Butterfly: L bit 5/4/3 = i bit 2/1/0 = lane xor 16/8/4, L bit 2/1 = l bit 1/0 = lane xor 2/1, L bit 0 in-lane.
//   * Weights: d * (0.5 + s) * 0.25 == d * fma(s, 0.25, 0.125) exactly (the 0.25 is a power of two and neither form
//     can reach the f32 subnormal range from an f16 d); w = db * float(+-g) == (db * g) * (+-1) exactly (rounding is
//     sign symmetric). Signs: per-byte (g ^ m) + (m & 0x01) negation with the ksigns parity rebuilt arithmetically
//     (ksigns[i] = i | (popc(i) & 1) << 7) into a 128 / 256-entry LDS mask table; grid via ds_read_b64.
//   * Software pipeline: non-temporal (glc slc) weight loads in a 3-slot (IQ2_XXS, 2 slots in flight: vmcnt 13/12 for
//     gate+up, 7/6 single) / 2-slot (IQ2_S) ring; prefetch_fence() keeps InstCombine from sinking a slot's loads to
//     their use. Results are parked one per lane and written 32 rows at a time by a predicated asm store
//     (store_untracked) that SIInsertWaitcnts does not see, so no store ever drains the ring (see the helper for why
//     that is safe). IQ2_S still drains once per 2 units at unit A: the structurizer turns the mid-loop exit into an
//     exec-flow edge back to the header, and every rewrite that avoids it spills at 48 VGPRs (MOE_REPORT.md).
//   * Work: units of 2 rows, contiguous per wave (balanced to ceil(units / waves)); IQ2_S down keeps the expert's
//     activation slice in registers (16 FP32 per lane for cols = 512) and reloads it only when the expert changes;
//     IQ2_XXS gate / up stage the shared activation once per workgroup in LDS (bank-skewed by 4 floats per 32).
// Every other shape takes the unchanged per-row walk below (moe_iq legacy path).
#ifndef VJ_MOE_IQ_HOST_TEST
#include <hip/hip_runtime.h>
#endif
#include <stdint.h>

#include "vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"

// ---- arithmetic shared with the host test (tests in patches/opus1-moe/test_moe_iq_stream.cpp) ----------------------
namespace vegajet::moeiq {
// byte b of the result is 0xFF when bit b of n (n < 16) is set
VJ_HD uint32_t byte_mask4(uint32_t n) {
    return ((n & 1u) ? 0x000000FFu : 0u) | ((n & 2u) ? 0x0000FF00u : 0u) | ((n & 4u) ? 0x00FF0000u : 0u) |
           ((n & 8u) ? 0xFF000000u : 0u);
}
// ggml ksigns_iq2xs[e]: the 7 stored sign bits plus the even-parity 8th
VJ_HD uint32_t ksigns(uint32_t e) { return e | ((static_cast<uint32_t>(__builtin_popcount(e)) & 1u) << 7); }
// LDS sign entry for an 8-bit sign byte: lo dword masks weights 0..3, hi dword weights 4..7
VJ_HD uint64_t sign_entry(uint32_t s8) {
    return static_cast<uint64_t>(byte_mask4(s8 & 15u)) | (static_cast<uint64_t>(byte_mask4((s8 >> 4) & 15u)) << 32);
}
// four grid bytes (each 1..127) with the masked ones negated, as int8 two's complement; no carry crosses a byte
VJ_HD uint32_t apply_signs(uint32_t g4, uint32_t sm) { return (g4 ^ sm) + (sm & 0x01010101u); }
// d * (0.5f + s) * 0.25f, bit-exact for every f16 d (see header)
VJ_HD float block_scale(float d, uint32_t s4) { return d * fmaf(static_cast<float>(s4), 0.25f, 0.125f); }
// four weights of a group half against x0..x3, in the virtual lane's FMA order
VJ_HD float fma4(float db, uint32_t sw, float x0, float x1, float x2, float x3, float acc) {
    acc = fmaf(db * static_cast<float>(static_cast<int8_t>(sw)), x0, acc);
    acc = fmaf(db * static_cast<float>(static_cast<int8_t>(sw >> 8)), x1, acc);
    acc = fmaf(db * static_cast<float>(static_cast<int8_t>(sw >> 16)), x2, acc);
    acc = fmaf(db * static_cast<float>(static_cast<int8_t>(sw >> 24)), x3, acc);
    return acc;
}
// x[k] for k < 2048 lives at s_x[k + 4 * (k >> 5)]: the 8 sub-blocks of a block land on 8 distinct 4-bank groups
VJ_HD uint32_t xpad(uint32_t k) { return k + 4u * (k >> 5); }
constexpr uint32_t kLdsXCols = 2048u;
constexpr uint32_t kLdsXFloats = kLdsXCols + kLdsXCols / 8u;
// ---- opus-c dense IQ2_S down loads: lane mapping shared by the kernel and tests/test_gudi_dense.cpp ----------------
// Lane (q, i, l) of a unit (row pair) loads three plane-uniform words; quad lane C of those words is what DPP
// quad_perm [C, C, C, C] hands every lane of the quad. Offsets are relative to the block bl = blk0 + (l & 1) of the
// loading lane, in bytes of the index (a, dword), sign (b, dword) and scale (c, short) planes of one expert.
struct DenseIq2sLane {
    uint32_t ka, kb, kc;       // load offsets: a = index[40 bl + ka], b = sign[32 bl + kb], c = scale[10 bl + kc]
    uint32_t sh_q, sh_h, sh_s; // this lane's byte in a qs / sign dword, its 2 qh bits, its scale nibble
};
VJ_HD DenseIq2sLane dense_iq2s_lane(uint32_t i, uint32_t l) {
    return {l < 2u ? 4u * i : 32u + 4u * (i >> 2), 4u * i, l < 2u ? 0u : 2u + (i & 6u),
            8u * l, 8u * (i & 3u) + 2u * l, 8u * (i & 1u) + 4u * (l >> 1)};
}
// (v >> off) & ((1 << w) - 1) as ONE v_bfe_u32: off is a per-lane shift, w is the field width. The shift / and pair
// the C form needs is two instructions; the bitfield unit is one, at full rate.
VJ_HD uint32_t bfe32(uint32_t v, uint32_t off, uint32_t w) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_ubfe(v, off, w);
#else
    return (v >> off) & ((w >= 32u) ? 0xFFFFFFFFu : ((w == 0u) ? 0u : ((1u << w) - 1u)));
#endif
}
// Block c (0 / 1) of the unit, decoded from the quad's words: qsw / sgw = a / b of quad lane c, qhw = a of quad lane
// 2 + c, scw = c of quad lane 2 + c (d is c of quad lane c, used as is). Grid index, sign byte and 4-bit scale.
// The 10-bit grid index is returned pre-scaled by 8 (the table entry size), so bfe32 + bfe32 + lshl + lshl_or is the
// whole address: four instructions, was five (shift / and for the byte, shift / and / or for the high two bits).
VJ_HD uint32_t dense_iq2s_idx8(const DenseIq2sLane& L, uint32_t qsw, uint32_t qhw) {
    return (bfe32(qsw, L.sh_q, 8u) << 3) | (bfe32(qhw, L.sh_h, 2u) << 11);
}
VJ_HD uint32_t dense_iq2s_sign(const DenseIq2sLane& L, uint32_t sgw) { return bfe32(sgw, L.sh_q, 8u); }
VJ_HD uint32_t dense_iq2s_scale(const DenseIq2sLane& L, uint32_t scw) { return bfe32(scw, L.sh_s, 4u); }
// ---- opus-o / opus-v: wave_range bound in 32-bit arithmetic (see gudi_bound; tests/test_gu_dense.cpp checks it) ----
VJ_HD uint32_t range_bound(uint32_t units, uint32_t nwg, uint32_t wv) {
    const uint32_t W = 4u * nwg, a = units / W, b = units - a * W;
    return wv * a + (wv * b) / W;
}

// ---- opus-k: int8 activations + v_dot4_i32_i8 (vj_vm_moe_iq_16_22 only; NOT bit-exact) ------------------------------
// Every IQ2_XXS / IQ2_S grid byte is 8, 25 or 43, so a signed weight +-g is an exact int8 and apply_signs() gives it
// with no carry between bytes. The activation is quantized per 32-float block (one IQ sub-block): q = rint(x / xs),
// xs = amax / 127, |q| <= 127. An 8-weight group then is d * (2 s + 1) / 8 * xs * sum(g q): the integer part is two
// v_dot4_i32_i8 and one v_mul_i32_i24 (|sum| <= 8 * 43 * 127 < 2^16, times 2 s + 1 <= 31), the float part one
// cvt, one mul and one fma (the f16 d stays f16: fma(fpext(h), ., .) is v_fma_mix_f32). The /8 lives in xs8.
VJ_HD float q8_inv(float amax) { return amax > 0.0f ? 127.0f / amax : 0.0f; }
VJ_HD float q8_scale8(float amax) { return (amax / 127.0f) * 0.125f; }
VJ_HD uint32_t q8_byte(float v, float inv) {
    const float r = fmaxf(-127.0f, fminf(127.0f, rintf(v * inv)));
    return static_cast<uint32_t>(static_cast<int32_t>(r)) & 255u;
}
VJ_HD uint32_t q8_pack4(float a, float b, float c, float d, float inv) {
    return q8_byte(a, inv) | (q8_byte(b, inv) << 8) | (q8_byte(c, inv) << 16) | (q8_byte(d, inv) << 24);
}
VJ_HD float absmax4(float a, float b, float c, float d) {
    return fmaxf(fmaxf(fabsf(a), fabsf(b)), fmaxf(fabsf(c), fabsf(d)));
}
// sum of the eight int8 products (w lo/hi dword against x lo/hi dword), as the two chained v_dot4_i32_i8
VJ_HD int32_t dot8(uint32_t wlo, uint32_t whi, uint32_t xlo, uint32_t xhi) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __builtin_amdgcn_sdot4(static_cast<int>(whi), static_cast<int>(xhi),
                                  __builtin_amdgcn_sdot4(static_cast<int>(wlo), static_cast<int>(xlo), 0, false), false);
#else
    int32_t s = 0;
    for (uint32_t b = 0; b < 32u; b += 8u)
        s += int32_t(int8_t(uint8_t(wlo >> b))) * int32_t(int8_t(uint8_t(xlo >> b)));
    for (uint32_t b = 0; b < 32u; b += 8u)
        s += int32_t(int8_t(uint8_t(whi >> b))) * int32_t(int8_t(uint8_t(xhi >> b)));
    return s;
#endif
}
// dot * (2 s4 + 1): v_mul_i32_i24 (full rate; a plain 32-bit mul of an unknown-range value is quarter-rate mul_lo)
VJ_HD int32_t mul_odd(int32_t dot, uint32_t s4) {
    const uint32_t o = (s4 << 1) | 1u;
#if defined(__HIP_DEVICE_COMPILE__)
    int32_t r;
    asm("v_mul_i32_i24 %0, %1, %2" : "=v"(r) : "v"(dot), "v"(o));
    return r;
#else
    return dot * int32_t(o);
#endif
}
VJ_HD float h2f(uint32_t h) { return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(h))); }
// acc + d * (t * xs8): one 8-weight group's contribution (t = mul_odd(dot8, s4))
VJ_HD float q8_fma(uint32_t h, int32_t t, float xs8, float acc) { return fmaf(h2f(h), static_cast<float>(t) * xs8, acc); }

// ---- delayed IQ2 rescaling (vj_vm_moe_iq_16_22) ---------------------------------------------------------------------
// The f16 d of an IQ2_XXS / IQ2_S block is one value for all of the block's 256 weights, so the float part of a
// weight's value can be applied once per block instead of once per 32-weight sub-block:
//   sum_i d * (2 s_i + 1) * xs_i * dot_i  ==  d * sum_i ((2 s_i + 1) * dot_i * xs_i)
// The int32 sum of one sub-block is the quad-merged v_dot4 result p, |p| <= 32 * 43 * 127 = 174,752, and
// |p * (2 s + 1)| <= 31 * 174,752 = 5,417,312 < 2^23 * 2, so the product is exact in int32 and in f32 (f32 holds
// every integer below 2^24). What is left per sub-block is bfe, mul_i32_i24, cvt_f32_i32 and one v_fma_f32; the
// per-block form is one v_fma_mix_f32 (h as f16) in the flush.
// The per-sub-block integer weight (2 s + 1) * dot: s is a1's bits 28..31 (a1's bits 0..27 are the four groups' 7-bit
// sign codes, so bit 27 is weight data, not spare -- (a1 >> 27) | 1 would fold it in and is wrong).
VJ_HD int32_t mul_odd_a1(int32_t dot, uint32_t a1) { return mul_odd(dot, a1 >> 28); }
}  // namespace vegajet::moeiq

#ifndef VJ_MOE_IQ_HOST_TEST
using namespace vegajet::vm;
namespace vmm = vegajet::vmmath;
namespace mq = vegajet::moeiq;

namespace {

constexpr uint32_t kThreads = 256;

__device__ __forceinline__ float wave_sum(float x) {
    x += __shfl_xor(x, 32, 64); x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 8, 64);  x += __shfl_xor(x, 4, 64);
    x += __shfl_xor(x, 2, 64);  x += __shfl_xor(x, 1, 64);
    return x;
}

__device__ __forceinline__ void refuse(uint32_t* status, uint32_t tid) {
    if (tid == 0 && status) atomicOr(status, 1u);
}

// Weights k0..k0+3 of block `blk` (k0 % 4 == 0), each exactly as vmm::iq_weight computes it, sharing one metadata
// decode across the four (same 8-weight group). Defined for IQ2_XXS; other types keep the per-element loop.
template <uint32_t T>
__device__ __forceinline__ void block_weights4(const vmm::IqBlocks& B, uint64_t blk, uint32_t k0, float* w, const uint64_t* s_grid16) {
    namespace iqt = vegajet::ggml_tables;
    if constexpr (T == 16u) {  // IQ2_XXS
        const float d = vmm::half_to_float(B.u16(blk, 0));
        const uint32_t ib = k0 / 32, l = (k0 % 32) / 8, j0 = k0 % 8;
        const uint32_t a1 = B.u32(blk, 2 + 8 * ib + 4);
        const uint32_t gi = B.byte(blk, 2 + 8 * ib + l);
        // Keep the index byte in the converged metadata load group. Otherwise
        // gfx906 can sink it into the even-only load and add a serial VM wait.
        asm volatile("" : : "v"(gi));
        const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        const uint8_t signs = iqt::ksigns_iq2xs[(a1 >> (7 * l)) & 127];
        // Full IQ16 chunk: adjacent lanes share blk, ib and l; only j0 differs (0 or 4).
        // The even lane loads both halves; the odd lane starts with zero. After
        // reconvergence, pair-swap [1,0,3,2] supplies the odd lane's high dword.
        const uint64_t grid = j0 == 0u ? s_grid16[gi] : 0u;
        const uint32_t peer_hi = __builtin_amdgcn_mov_dpp(grid >> 32, 0xb1, 0xf, 0xf, true);
        const uint32_t half = static_cast<uint32_t>(grid) | peer_hi;
#pragma unroll
        for (uint32_t t = 0; t < 4u; ++t) {
            const uint32_t jj = j0 + t;
            const uint8_t gv = static_cast<uint8_t>(half >> (8 * t));
            w[t] = db * static_cast<float>(gv) * ((signs & iqt::kmask_iq2xs[jj]) ? -1.0f : 1.0f);
        }
    } else {
        (void)B; (void)blk; (void)k0; (void)w;  // unused: other types never take the chunked path
    }
}

template <typename U>
using GPtr = const U __attribute__((address_space(1)))*;
// global (not flat) stores: a FLAT store also counts in lgkmcnt and forces vmcnt(0) before the next LDS read
using GOut = float __attribute__((address_space(1)))*;

// Result store the waitcnt pass does not see. SIInsertWaitcnts tracks a pending store next to pending loads as
// "mixed events" on gfx9's single vmcnt and then waits vmcnt(0) for every ring slot. An untracked store can only make
// its vmcnt(N) waits stricter, never unsafe: loads retire in order, so <= N outstanding operations still means the
// awaited loads have returned. A dword store has no store-data VGPR hazard, and s_endpgm needs no drain.
// x reload for iq2s_stream2 (rare: once per expert switch), done in asm so the waitcnt pass sees neither the loads nor
// a join with x pending; the asm drains vmcnt itself before the values are used.
using v4f = float __attribute__((ext_vector_type(4)));
__device__ __forceinline__ void load_x16(uint64_t va, v4f& a, v4f& b, v4f& c, v4f& d) {
    asm volatile(
        "global_load_dwordx4 %0, %4, off\n\t"
        "global_load_dwordx4 %1, %4, off offset:16\n\t"
        "global_load_dwordx4 %2, %4, off offset:1024\n\t"
        "global_load_dwordx4 %3, %4, off offset:1040\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(a), "=&v"(b), "=&v"(c), "=&v"(d)
        : "v"(va)
        : "memory");
}

__device__ __forceinline__ void store_untracked(GOut p, float v, bool pred) {
    // the exec mask switch lives inside the asm too, so the ring loop has no divergent branch for the structurizer
    uint64_t saved;
    asm volatile(
        "v_cmp_ne_u32 vcc, 0, %3\n\t"
        "s_and_saveexec_b64 %0, vcc\n\t"
        "global_store_dword %1, %2, off\n\t"
        "s_or_b64 exec, exec, %0"
        : "=&s"(saved)
        : "v"(p), "v"(v), "v"(uint32_t(pred))
        : "vcc", "scc", "memory");
}

// IQ2_S's packed planes: 2 scale bytes + 8 nibbled-scale bytes, 32 sign bytes,
// and 32 grid low bytes + 8 grid high bytes. Scale bytes need not be aligned.
struct Iq2sMeta {
    uint32_t d, sc, qh, qs, sign;
};

struct Iq2sPackedMeta {
    uint32_t scales, codes;
};

__device__ __forceinline__ Iq2sPackedMeta iq2s_pack(Iq2sMeta m) {
    return {m.d | (m.sc << 16), m.qs | (m.qh << 8) | (m.sign << 16)};
}

__device__ __forceinline__ Iq2sMeta iq2s_meta(GPtr<uint8_t> scale, GPtr<uint8_t> sign, GPtr<uint8_t> index,
                                           uint32_t c, uint32_t lane) {
    // c is bounded by the uint32_t column count / 256, so every row-local offset fits in 32 bits.
    return {static_cast<uint16_t>(scale[c * 10u] | (scale[c * 10u + 1u] << 8)),
            scale[c * 10u + 2u + lane / 8u], index[c * 40u + 32u + lane / 8u],
            index[c * 40u + lane / 2u], sign[c * 32u + lane / 2u]};
}

__device__ __forceinline__ void iq2s_weights4(Iq2sPackedMeta meta, uint32_t k0, float* w, const uint64_t* s_grid22) {
    namespace iqt = vegajet::ggml_tables;
    const uint32_t l = (k0 % 32) / 8, j0 = k0 % 8;
    const float d = vmm::half_to_float(static_cast<uint16_t>(meta.scales));
    const float db = d * (0.5f + static_cast<float>((meta.scales >> (l < 2 ? 16u : 20u)) & 0xfu)) * 0.25f;
    const uint32_t idx = (meta.codes & 255u) | ((meta.codes >> (2u * l)) & 0x300u);
    const uint32_t signs = meta.codes >> (16u + j0);
    const uint64_t grid = s_grid22[idx];
#pragma unroll
    for (uint32_t t = 0; t < 4u; ++t) {
        const uint32_t jj = j0 + t;
        const uint8_t gv = static_cast<uint8_t>(grid >> (8 * jj));
        w[t] = db * static_cast<float>(gv) * ((signs & (1u << t)) ? -1.0f : 1.0f);
    }
}

// ---- stream-path helpers ---------------------------------------------------------------------------------------------
template <typename U>
__device__ __forceinline__ uint32_t nt_load(GPtr<U> p) {
    return static_cast<uint32_t>(__builtin_nontemporal_load(p));
}

// 32-bit row-block address math in v_mad_u32_u24 (the stream guards keep every block index below 2^24). A plain 32-bit
// mul-add becomes v_mad_u64_u32 with an arbitrary register as the addend's high half; when that register is a pending
// prefetch, the read forces a vmcnt wait that drains the ring.
// (asm, because InstCombine turns __umul24 with small known operands back into a plain mul).
__device__ __forceinline__ uint32_t mad24(uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r;
    asm("v_mad_u32_u24 %0, %1, %2, %3" : "=v"(r) : "v"(a), "s"(b), "v"(c));
    return r;
}
__device__ __forceinline__ uint32_t mul24(uint32_t a, uint32_t b) {
    uint32_t r;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(r) : "s"(b), "v"(a));
    return r;
}

// Pins a slot's prefetch where it is issued. Without it InstCombine folds the ring's phi-of-loads into a load of a
// phi of addresses placed right before the use (foldPHIArgLoadIntoPHI), i.e. it un-pipelines the stream; a
// may-write-memory instruction after the loads blocks that fold. It reads no register, so it costs no wait.
__device__ __forceinline__ void prefetch_fence() { asm volatile("" ::: "memory"); }

__device__ __forceinline__ float f16_bits_to_float(uint32_t h) {
    // fpext f16 -> f32 is exact (every f16 is an f32); equal to vmm::half_to_float for every non-NaN input.
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(h)));
}


// v + v[lane ^ 16 / 8 / 4] inside the 32-lane half (ds_swizzle bit mode: and 0x1f, xor m), then ^2 / ^1 by quad DPP.
// Same pairing order as wave_sum's 32 / 16 / 8 / 4 / 2 for the virtual-lane mapping in the header.
__device__ __forceinline__ float xred32(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));  // lane ^ 16  (L ^ 32)
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x201F));  // lane ^ 8   (L ^ 16)
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x101F));  // lane ^ 4   (L ^ 8)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x4E, 0xF, 0xF, true));  // lane ^ 2 (L ^ 4)
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0xB1, 0xF, 0xF, true));  // lane ^ 1 (L ^ 2)
    return v;
}

// v of quad lane c (0 or 1), for every lane of the quad
__device__ __forceinline__ float xred8(float v) {  // opus-x: lane ^ 16, ^ 8, ^ 4 only (quad already summed)
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x128, 0xF, 0xF, true));  // row_ror:8
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x124, 0xF, 0xF, true));  // row_ror:4
    return v;
}
// xred32 with only one ds_swizzle: the ^16 step crosses a 16-lane row, so it needs the swizzle (DS), but ^8 and ^4
// stay inside it and DPP row_ror does them in the VALU pipe -- and DPP results are not tracked by lgkmcnt, so the
// three LDS waits of the ds_swizzle chain collapse into one. Reduction order is unchanged (^16, ^8, ^4, ^2, ^1).
__device__ __forceinline__ float xred32r(float v) {
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401F));                    // lane ^ 16
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x128, 0xF, 0xF, true));   // row_ror:8
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x124, 0xF, 0xF, true));   // row_ror:4
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x04E, 0xF, 0xF, true));   // lane ^ 2
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x0B1, 0xF, 0xF, true));   // lane ^ 1
    return v;
}

__device__ __forceinline__ uint32_t quad_lane(uint32_t v, uint32_t c) {
    return c ? static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x55, 0xF, 0xF, true))
             : static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), 0x00, 0xF, 0xF, true));
}

// row total from the two in-lane chains (L even / L odd): their butterflies, then the L ^ 1 step
__device__ __forceinline__ float row_total(float a0, float a1) { return xred32(a0) + xred32(a1); }

// activation_f32 of ops/kernels/vj_universal_vm.hip (the ActMulF32 the fused launch replaces), operand for operand
__device__ __forceinline__ float act_mul_f32(float g, float u, uint32_t flags, float eps) {
    if (flags & SwigluClamp) { g = fminf(g, eps); u = fmaxf(-eps, fminf(u, eps)); }
    const float a = (flags & GeGluActivation) ? 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)))
                                              : g / (1.0f + __expf(-g));
    return a * u;
}

// Descriptor fields arrive through generic loads; pin them to SGPRs so the plane walk stays scalar.
__device__ __forceinline__ uint32_t sgpr(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ __forceinline__ uint64_t sgpr(uint64_t v) {
    return uint64_t(sgpr(static_cast<uint32_t>(v))) | (uint64_t(sgpr(static_cast<uint32_t>(v >> 32))) << 32);
}
__device__ __forceinline__ float sgpr(float v) { return __int_as_float(sgpr(static_cast<uint32_t>(__float_as_int(v)))); }

// Read-only launch data (descriptors, router ids) seen through the constant address space: uniform reads become
// s_load (the scalar cache is invalidated at dispatch; nothing in this launch writes them).
template <typename U>
using CPtr = const U __attribute__((address_space(4)))*;

struct Mat {  // one matrix of the launch
    CPtr<IqGemvDesc> g;
    CPtr<VjExpertIqGemvDesc> e;
};

// The descriptor behind p, re-read where it is used: the empty asm hides the pointer's origin, so the s_loads are
// neither hoisted out of the stream loop nor CSE'd into SGPRs that would stay live across it.
template <typename U>
__device__ __forceinline__ CPtr<U> opaque(CPtr<U> p) {
    uint64_t v = reinterpret_cast<uint64_t>(p);
    asm volatile("" : "+s"(v));
    return reinterpret_cast<CPtr<U>>(v);
}

// This wave's contiguous unit range [ub, ue) of the k * ceil(rows / 2) two-row units (expert-major).
struct WaveRange {
    uint32_t ub, ue;
};

__device__ __forceinline__ WaveRange wave_range(uint32_t units, uint32_t wg, uint32_t nwg, uint32_t wave) {
    const uint64_t W = uint64_t(nwg) * 4u, wv = uint64_t(wg) * 4u + wave;
    return {static_cast<uint32_t>(wv * units / W), static_cast<uint32_t>((wv + 1u) * units / W)};
}

// ---- IQ2_XXS stream: M = 1 (gate or up alone) or M = 2 (fused gate + up + ActMulF32); x shared, staged in LDS ------
// Positions (unit, block c) are walked with a 3-slot register ring: while block p decodes, p + 1 and p + 2 are in
// flight. nb >= 3, so at most one row pair finishes per ring cycle; its reduction, epilogue and store run once per
// cycle (flush), after the cycle's first prefetch has been issued.
template <uint32_t M>
__device__ __forceinline__ void iq2xxs_stream(const Mat* mats, CPtr<uint32_t> ids, uint32_t k, uint32_t rows,
                                              uint32_t nb, const float* s_x, const uint2* s_grid, const uint2* s_sgn,
                                              GOut y, uint32_t aflags, float aeps, uint32_t tid, uint32_t wg,
                                              uint32_t nwg) {
    const uint32_t lane = tid & 63u, q = lane >> 5, i = (lane >> 2) & 7u, l = lane & 3u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t upe = (rows + 1u) >> 1, units = k * upe;
    const WaveRange R = wave_range(units, wg, nwg, wave);
    if (R.ub >= R.ue) return;
    const uint32_t total = (R.ue - R.ub) * nb;  // (unit, block) positions of this wave
    const uint32_t lsub = 4u * i + l, l7 = 7u * l, xl = 36u * i + 8u * l;

    // load cursor (uniform) + this lane's row-block base
    uint32_t lj = R.ub / upe, lrp = R.ub - lj * upe, lc = 0u, lrem = total;
    GPtr<uint8_t> lsc[M], lsg[M], lix[M];
    auto load_expert = [&](uint32_t j) {
        const uint64_t id = ids[j];
#pragma unroll
        for (uint32_t m = 0; m < M; ++m) {
            const CPtr<IqGemvDesc> g = opaque(mats[m].g);
            const CPtr<VjExpertIqGemvDesc> e = opaque(mats[m].e);
            lsc[m] = reinterpret_cast<GPtr<uint8_t>>(g->scale_plane + id * e->scale_stride);
            lsg[m] = reinterpret_cast<GPtr<uint8_t>>(g->sign_plane + id * e->sign_stride);
            lix[m] = reinterpret_cast<GPtr<uint8_t>>(g->index_plane + id * e->index_stride);
        }
    };
    load_expert(lj);
    uint32_t lrow = mul24(min(2u * lrp + q, rows - 1u), nb);

    struct Slot { uint32_t gi[M], a1[M], h[M]; };
    auto load = [&](Slot& s) {
        const uint32_t blk = lrow + lc;
#pragma unroll
        for (uint32_t m = 0; m < M; ++m) {
            s.gi[m] = nt_load(lix[m] + (blk * 32u + lsub));
            s.a1[m] = nt_load(reinterpret_cast<GPtr<uint32_t>>(lsg[m] + (blk * 32u + 4u * i)));
            s.h[m] = nt_load(reinterpret_cast<GPtr<uint16_t>>(lsc[m] + blk * 2u));
        }
        prefetch_fence();
        if (lrem > 1u) {  // else the cursor stays put: trailing prefetches re-read the last block (never consumed)
            --lrem;
            if (++lc == nb) {
                lc = 0u;
                if (++lrp == upe) { lrp = 0u; load_expert(++lj); }
                lrow = mul24(min(2u * lrp + q, rows - 1u), nb);
            }
        }
    };

    // compute cursor (uniform)
    uint32_t cc = 0u;
    float acc[M][2], bat[M];
#pragma unroll
    for (uint32_t m = 0; m < M; ++m) acc[m][0] = acc[m][1] = bat[m] = 0.0f;
    // Finished rows are parked in lanes (unit n of the batch -> lane n of each 32-lane half) and stored 32 units at a
    // time: on gfx9 a store pending next to loads makes every later vmcnt wait a vmcnt(0), so none sit in the ring.
    uint32_t nbat = 0u, bu0 = R.ub;  // uniform: rows parked, first unit of the batch
    auto store_batch = [&]() {
        const uint32_t n = lane & 31u;
        const uint32_t u = bu0 + n, j = u / upe, r = 2u * (u - j * upe) + q;
        const bool ok = n < nbat && r < rows;
        if constexpr (M == 2u) store_untracked(y + (j * rows + r), act_mul_f32(bat[0], bat[1], aflags, aeps), ok);
        else store_untracked(y + (j * rows + r), bat[0], ok);
        bu0 += nbat;
        nbat = 0u;
    };
    auto step = [&](const Slot& s) {
        const float4* xp = reinterpret_cast<const float4*>(s_x + (cc * 288u + xl));
        const float4 xa = xp[0], xb = xp[1];
#pragma unroll
        for (uint32_t m = 0; m < M; ++m) {
            const float db = mq::block_scale(f16_bits_to_float(s.h[m]), s.a1[m] >> 28);
            const uint2 gr = s_grid[s.gi[m]];
            const uint2 sm = s_sgn[__builtin_amdgcn_ubfe(s.a1[m], l7, 7u)];
            acc[m][0] = mq::fma4(db, mq::apply_signs(gr.x, sm.x), xa.x, xa.y, xa.z, xa.w, acc[m][0]);
            acc[m][1] = mq::fma4(db, mq::apply_signs(gr.y, sm.y), xb.x, xb.y, xb.z, xb.w, acc[m][1]);
        }
        if (++cc == nb) {
            const bool mine = (lane & 31u) == nbat;
#pragma unroll
            for (uint32_t m = 0; m < M; ++m) {
                const float v = row_total(acc[m][0], acc[m][1]);
                bat[m] = mine ? v : bat[m];
                acc[m][0] = acc[m][1] = 0.0f;
            }
            ++nbat;
            cc = 0u;
        }
    };

    Slot s0, s1, s2;
    load(s0);
    load(s1);
    uint32_t todo = total;
    for (;;) {
        // nb >= 3: at most one row pair finishes per ring cycle, so nbat <= 32 at this check
        load(s2); if (nbat == 32u) store_batch(); step(s0); if (--todo == 0u) break;
        load(s0); step(s1); if (--todo == 0u) break;
        load(s1); step(s2); if (--todo == 0u) break;
    }
    store_batch();
}

// ---- IQ2_S down stream: cols == 512 (2 blocks), x of the current expert in registers ---------------------------------
// Units (row pair, both blocks) alternate between two register slots: one unit in flight while the other decodes.
__device__ __forceinline__ void iq2s_stream2(Mat mat, CPtr<uint32_t> ids, uint32_t k, uint32_t rows,
                                             uint64_t xbase, uint64_t x_stride, const uint2* s_grid,
                                             const uint2* s_sgn, GOut y, uint32_t tid, uint32_t wg, uint32_t nwg) {
    const uint32_t lane = tid & 63u, q = lane >> 5, i = (lane >> 2) & 7u, l = lane & 3u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t upe = (rows + 1u) >> 1, units = k * upe;
    const WaveRange R = wave_range(units, wg, nwg, wave);
    if (R.ub >= R.ue) return;
    const uint32_t lsub = 4u * i + l, qh_sh = 8u - 2u * l, sc_sh = 4u * (l >> 1), xl = 32u * i + 8u * l;

    uint32_t lj = R.ub / upe, lrp = R.ub - lj * upe, lrem = R.ue - R.ub;
    GPtr<uint8_t> lsc, lsg, lix;
    auto load_expert = [&](uint32_t j) {
        const uint64_t id = ids[j];
        const CPtr<IqGemvDesc> g = opaque(mat.g);
        const CPtr<VjExpertIqGemvDesc> e = opaque(mat.e);
        lsc = reinterpret_cast<GPtr<uint8_t>>(g->scale_plane + id * e->scale_stride);
        lsg = reinterpret_cast<GPtr<uint8_t>>(g->sign_plane + id * e->sign_stride);
        lix = reinterpret_cast<GPtr<uint8_t>>(g->index_plane + id * e->index_stride);
    };
    load_expert(lj);

    // qs / signs are per lane; qh, the nibbled scale and d are shared by the quad (same sub-block i), so lane l only
    // fetches block (l & 1)'s copy and the decode takes it from quad lane 0 (block 0) or 1 (block 1) by DPP.
    struct Slot { uint32_t qs[2], sg[2], qh, sc, h; };
    auto load = [&](Slot& s) {
        const uint32_t blk0 = 2u * min(2u * lrp + q, rows - 1u), bl = blk0 + (l & 1u);
#pragma unroll
        for (uint32_t c = 0; c < 2u; ++c) {
            const uint32_t b = blk0 + c;
            s.qs[c] = nt_load(lix + mad24(b, 40u, lsub));
            s.sg[c] = nt_load(lsg + (b * 32u + lsub));
        }
        s.qh = nt_load(lix + mad24(bl, 40u, 32u + i));
        s.sc = nt_load(lsc + mad24(bl, 10u, 2u + i));
        s.h = nt_load(reinterpret_cast<GPtr<uint16_t>>(lsc + mul24(bl, 10u)));
        prefetch_fence();
        if (lrem > 1u) {
            --lrem;
            if (++lrp == upe) { lrp = 0u; load_expert(++lj); }
        }
    };

    uint32_t cj = lj, crp = lrp, xj = ~0u;
    v4f x0a, x0b, x1a, x1b;  // x[256c + 32i + 8l + 0..7], c = 0, 1
    // finished rows parked in lanes and stored 32 units at a time (see iq2xxs_stream)
    float bat = 0.0f;
    uint32_t nbat = 0u, bu0 = R.ub;
    auto store_batch = [&]() {
        const uint32_t n = lane & 31u;
        const uint32_t u = bu0 + n, j = u / upe, r = 2u * (u - j * upe) + q;
        store_untracked(y + (j * rows + r), bat, n < nbat && r < rows);
        bu0 += nbat;
        nbat = 0u;
    };
    auto unit = [&](const Slot& s) {
        if (cj != xj && (xj == ~0u || x_stride != 0u)) {
            load_x16(xbase + uint64_t(cj) * x_stride + 4u * xl, x0a, x0b, x1a, x1b);
        }
        xj = cj;
        float a0 = 0.0f, a1 = 0.0f;
#pragma unroll
        for (uint32_t c = 0; c < 2u; ++c) {
            const uint32_t h = quad_lane(s.h, c), sc = quad_lane(s.sc, c), qh = quad_lane(s.qh, c);
            const float db = mq::block_scale(f16_bits_to_float(h), __builtin_amdgcn_ubfe(sc, sc_sh, 4u));
            const uint32_t idx = s.qs[c] | ((qh << qh_sh) & 0x300u);
            const uint2 gr = s_grid[idx];
            const uint2 sm = s_sgn[s.sg[c]];
            const v4f xa = c ? x1a : x0a, xb = c ? x1b : x0b;
            a0 = mq::fma4(db, mq::apply_signs(gr.x, sm.x), xa.x, xa.y, xa.z, xa.w, a0);
            a1 = mq::fma4(db, mq::apply_signs(gr.y, sm.y), xb.x, xb.y, xb.z, xb.w, a1);
        }
        const float v = row_total(a0, a1);
        bat = (lane & 31u) == nbat ? v : bat;
        ++nbat;
        if (++crp == upe) { crp = 0u; ++cj; }
    };

    Slot A, B;
    load(A);
    load(B);
    uint32_t todo = R.ue - R.ub;
    for (;;) {
        if (nbat >= 31u) store_batch();  // two units per pass: keep nbat <= 32
        unit(A); if (--todo == 0u) break; load(A);
        unit(B); if (--todo == 0u) break; load(B);
    }
    store_batch();
}

template <typename U>
__device__ __forceinline__ CPtr<U> cptr(uint64_t va) { return reinterpret_cast<CPtr<U>>(va); }

// Fused gate + up + ActMulF32 (IQ2_XXS only). Every descriptor read is scalar (constant address space), so the
// checks are SCC branches and no exec mask stays live around the stream.
__device__ __forceinline__ void moe_iq16_fused(CPtr<VjVmOpDesc> pr, uint32_t* status, const uint64_t* s_grid,
                                               const uint64_t* s_sgn, float* s_x) {
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    if (pr[0].opcode != GemvIqPacked || pr[1].opcode != GemvIqPacked || pr[2].opcode != GridBarrier ||
        pr[3].opcode != ActMulF32 || !(pr[0].flags & ExpertIndexed) || !(pr[1].flags & ExpertIndexed)) {
        refuse(status, tid);
        return;
    }
    const CPtr<IqGemvDesc> g0 = cptr<IqGemvDesc>(pr[0].ptr0), g1 = cptr<IqGemvDesc>(pr[1].ptr0);
    const CPtr<VjExpertIqGemvDesc> e0 = cptr<VjExpertIqGemvDesc>(pr[0].ptr1), e1 = cptr<VjExpertIqGemvDesc>(pr[1].ptr1);
    const uint32_t rows = g0->rows, cols = g0->cols, k = e0->k;
    if (rows == 0u || cols == 0u) return;
    if (g0->type != 16u || g1->type != 16u || g1->rows != rows || g1->cols != cols || (cols & 255u) != 0u ||
        k == 0u || e1->k != k || e1->ids != e0->ids || e0->scale_stride == 0u || e0->sign_stride == 0u ||
        e0->index_stride == 0u || e1->scale_stride == 0u || e1->sign_stride == 0u || e1->index_stride == 0u) {
        refuse(status, tid);
        return;
    }
    const CPtr<uint32_t> ids = cptr<uint32_t>(e0->ids);
    const uint32_t experts = e0->experts;
    for (uint32_t j = 0; j < k; ++j)
        if (ids[j] >= experts) { refuse(status, tid); return; }
    const uint64_t out_va = pr[3].ptr2;
    const uint32_t aflags = pr[3].flags;
    const float aeps = pr[3].eps;
    const uint32_t nb = cols / 256u;
    if (cols <= mq::kLdsXCols && nb >= 3u && uint64_t(rows) * nb < (1u << 24) && e0->x_stride == 0u &&
        e1->x_stride == 0u && g1->x == g0->x) {
        const auto* x = reinterpret_cast<const float*>(g0->x);
        for (uint32_t c = tid; c < cols; c += kThreads) s_x[mq::xpad(c)] = x[c];
        __syncthreads();
        const Mat mats[2] = {{g0, e0}, {g1, e1}};
        iq2xxs_stream<2u>(mats, ids, k, rows, nb, s_x, reinterpret_cast<const uint2*>(s_grid),
                          reinterpret_cast<const uint2*>(s_sgn), reinterpret_cast<GOut>(out_va), aflags, aeps, tid, wg, nwg);
        return;
    }
    // any other activation layout: the per-row walk for both matrices, then the epilogue
    const uint32_t lane = tid & 63u, wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    vmm::IqDims D{};
    vmm::iq_dims(16u, D);
    for (uint64_t gr = uint64_t(wg) * 4u + wave; gr < uint64_t(k) * rows; gr += uint64_t(nwg) * 4u) {
        const uint32_t j = static_cast<uint32_t>(gr / rows), r = static_cast<uint32_t>(gr % rows);
        const uint64_t id = ids[j];
        float v[2];
#pragma unroll 1
        for (uint32_t m = 0; m < 2u; ++m) {
            const CPtr<IqGemvDesc> g = opaque(m ? g1 : g0);
            const CPtr<VjExpertIqGemvDesc> e = opaque(m ? e1 : e0);
            const vmm::IqBlocks B{{reinterpret_cast<const uint8_t*>(g->scale_plane + id * e->scale_stride),
                                   reinterpret_cast<const uint8_t*>(g->sign_plane + id * e->sign_stride),
                                   reinterpret_cast<const uint8_t*>(g->index_plane + id * e->index_stride)},
                                  16u, D};
            const float4* x4 = reinterpret_cast<const float4*>(g->x + uint64_t(j) * e->x_stride);
            float acc = 0.0f;
#pragma unroll 1
            for (uint32_t c = 0; c < nb; ++c) {
                float w[4];
                block_weights4<16u>(B, uint64_t(r) * nb + c, 4u * lane, w, s_grid);
                const float4 act = x4[64u * c + lane];
                acc = fmaf(w[0], act.x, acc);
                acc = fmaf(w[1], act.y, acc);
                acc = fmaf(w[2], act.z, acc);
                acc = fmaf(w[3], act.w, acc);
            }
            v[m] = wave_sum(acc);
        }
        if (lane == 0u) reinterpret_cast<GOut>(out_va)[uint64_t(j) * rows + r] = act_mul_f32(v[0], v[1], aflags, aeps);
    }
}

// One wave per (selected expert, row); lanes stride the columns and decode each weight from the expert's planes.
template <uint32_t T>
__device__ void moe_iq(const VjVmOpDesc* program, uint32_t num_ops, uint32_t* status) {
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    __shared__ uint64_t s_grid[T == 22u ? 1024u : (T == 16u ? 256u : 1u)];
    __shared__ uint64_t s_sgn[T == 22u ? 256u : (T == 16u ? 128u : 1u)];
    __shared__ __attribute__((aligned(16))) float s_x[T == 16u ? mq::kLdsXFloats : 1u];
    if constexpr (T == 22u) {
        for (uint32_t i = tid; i < 1024u; i += kThreads) s_grid[i] = vegajet::ggml_tables::iq2s_grid[i];
        s_sgn[tid] = mq::sign_entry(tid);
        __syncthreads();
    } else if constexpr (T == 16u) {
        s_grid[tid] = vegajet::ggml_tables::iq2xxs_grid[tid];
        if (tid < 128u) s_sgn[tid] = mq::sign_entry(mq::ksigns(tid));
        __syncthreads();
    }
    const CPtr<VjVmOpDesc> pr = cptr<VjVmOpDesc>(reinterpret_cast<uint64_t>(program));
    if constexpr (T == 16u) {
        // Fused Gate + Up + SwiGLU-Clamp (num_ops == 4: [0]=Gate, [1]=Up, [2]=GridBarrier, [3]=ActMulF32).
        if (num_ops == 4u) {
            moe_iq16_fused(pr, status, s_grid, s_sgn, s_x);
            return;
        }
    }
    if (num_ops != 1) { refuse(status, tid); return; }
    if (pr->opcode != GemvIqPacked || !(pr->flags & ExpertIndexed)) { refuse(status, tid); return; }
    const IqGemvDesc g = *cptr<IqGemvDesc>(pr->ptr0);
    if (g.rows == 0u || g.cols == 0u) return;
    const VjExpertIqGemvDesc e = *cptr<VjExpertIqGemvDesc>(pr->ptr1);
    vmm::IqDims D{};
    vmm::iq_dims(T, D);
    const uint32_t E = D.block_elems;
    if (g.type != T || g.cols % E != 0u || e.k == 0u || e.scale_stride == 0u || e.index_stride == 0u ||
        (D.plane_bytes[vmm::kSign] != 0u && e.sign_stride == 0u)) {
        refuse(status, tid);
        return;
    }
    {
        const CPtr<uint32_t> cids = cptr<uint32_t>(e.ids);
        for (uint32_t j = 0; j < e.k; ++j)
            if (cids[j] >= e.experts) { refuse(status, tid); return; }
    }
    const auto* ids = reinterpret_cast<const uint32_t*>(e.ids);
    // stream paths (bit-identical to the walk below; see the header)
    if constexpr (T == 16u) {
        if (g.cols <= mq::kLdsXCols && g.cols >= 768u && uint64_t(g.rows) * (g.cols / 256u) < (1u << 24) &&
            e.x_stride == 0u) {
            const auto* x = reinterpret_cast<const float*>(g.x);
            for (uint32_t c = tid; c < g.cols; c += kThreads) s_x[mq::xpad(c)] = x[c];
            __syncthreads();
            const Mat mats[1] = {{cptr<IqGemvDesc>(pr->ptr0), cptr<VjExpertIqGemvDesc>(pr->ptr1)}};
            iq2xxs_stream<1u>(mats, cptr<uint32_t>(e.ids), e.k, g.rows, g.cols / 256u, s_x,
                              reinterpret_cast<const uint2*>(s_grid), reinterpret_cast<const uint2*>(s_sgn),
                              reinterpret_cast<GOut>(g.y), 0u, 0.0f, tid, wg, nwg);
            return;
        }
    } else if constexpr (T == 22u) {
        if (g.cols == 512u && g.rows < (1u << 22)) {
            iq2s_stream2({cptr<IqGemvDesc>(pr->ptr0), cptr<VjExpertIqGemvDesc>(pr->ptr1)}, cptr<uint32_t>(e.ids),
                         e.k, g.rows, g.x, e.x_stride, reinterpret_cast<const uint2*>(s_grid),
                         reinterpret_cast<const uint2*>(s_sgn), reinterpret_cast<GOut>(g.y), tid, wg, nwg);
            return;
        }
    }
    // the wave index is uniform: as a scalar, the (expert, row) walk and the rebased plane pointers live in SGPRs,
    // which keeps the decoder within the 48-VGPR stream class without a private segment
    const uint32_t lane = tid & 63u, nb = g.cols / E, wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    // Keep uniform geometry out of the VGPRs held by the IQ2_S pipeline.
    const uint32_t iq2s_rows = T == 22u ? __builtin_amdgcn_readfirstlane(g.rows) : 0u;
    const uint64_t total = T == 22u ? uint64_t(__builtin_amdgcn_readfirstlane(e.k)) * iq2s_rows
                                    : uint64_t(e.k) * g.rows;
    for (uint64_t gr = uint64_t(wg) * 4u + wave; gr < total; gr += uint64_t(nwg) * 4u) {
        const uint32_t rows = T == 22u ? iq2s_rows : g.rows;
        const uint32_t j = static_cast<uint32_t>(gr / rows), r = static_cast<uint32_t>(gr % rows);
        const uint64_t id = ids[j];
        const vmm::IqBlocks B{{reinterpret_cast<const uint8_t*>(g.scale_plane + id * e.scale_stride),
                               reinterpret_cast<const uint8_t*>(g.sign_plane + id * e.sign_stride),
                               reinterpret_cast<const uint8_t*>(g.index_plane + id * e.index_stride)},
                              T, D};
        const auto* x = reinterpret_cast<const float*>(g.x + uint64_t(j) * e.x_stride);
        const uint64_t first = uint64_t(r) * nb;
        float acc = 0.0f;
        if constexpr (T == 22u) {
            // Valid IQ2_S descriptors contain whole 256-column blocks (nb >= 1).
            const uint32_t blocks = __builtin_amdgcn_readfirstlane(nb);
            const auto scale = reinterpret_cast<GPtr<uint8_t>>(g.scale_plane + id * e.scale_stride + first * 10u);
            const auto sign = reinterpret_cast<GPtr<uint8_t>>(g.sign_plane + id * e.sign_stride + first * 32u);
            const auto index = reinterpret_cast<GPtr<uint8_t>>(g.index_plane + id * e.index_stride + first * 40u);
            const auto gx = reinterpret_cast<GPtr<float>>(g.x + uint64_t(j) * e.x_stride);
            const uint32_t lane4 = 4u * lane;
            Iq2sPackedMeta meta = iq2s_pack(iq2s_meta(scale, sign, index, 0, lane));
            const float4* gx4 = reinterpret_cast<const float4*>(gx);
            float4 act = gx4[lane];
#pragma unroll 1
            for (uint32_t c = 0; c < blocks; ++c) {
                float w[4];
                iq2s_weights4(meta, lane4, w, s_grid);
                Iq2sMeta next_meta;
                float4 next_act;
                const bool more = c + 1u < blocks;
                if (more) {
                    next_meta = iq2s_meta(scale, sign, index, c + 1u, lane);
                    next_act = gx4[64u * (c + 1u) + lane];
                }
                acc = fmaf(w[0], act.x, acc);
                acc = fmaf(w[1], act.y, acc);
                acc = fmaf(w[2], act.z, acc);
                acc = fmaf(w[3], act.w, acc);
                if (more) {
                    asm volatile("" : "+v"(next_meta.d), "+v"(next_meta.sc), "+v"(next_meta.qh),
                                 "+v"(next_meta.qs), "+v"(next_meta.sign) : "v"(acc) : "memory");
                    meta = iq2s_pack(next_meta);
                    act = next_act;
                }
            }
        } else {
            // IQ2_XXS still decodes 4 adjacent weights per lane and reads the LDS strip
            // back in original FMA order; the per-element loop covers its tail and other types.
            constexpr bool kChunked = T == 16u;
            const uint32_t whole = (kChunked && E <= 256u && 256u % E == 0u) ? g.cols - g.cols % 256u : 0u;
            const float4* x4 = reinterpret_cast<const float4*>(x);
#pragma unroll 1
            for (uint32_t c = 0; kChunked && c < whole; c += 256u) {
                const uint32_t k0 = c + 4u * lane;
                float w[4];
                block_weights4<T>(B, first + k0 / E, k0 % E, w, s_grid);
                const float4 act = x4[(c >> 2) + lane];
                acc = fmaf(w[0], act.x, acc);
                acc = fmaf(w[1], act.y, acc);
                acc = fmaf(w[2], act.z, acc);
                acc = fmaf(w[3], act.w, acc);
            }
#pragma unroll 1
            for (uint32_t k = whole + lane; k < g.cols; k += 64u) acc = fmaf(vmm::iq_weight(B, T, first + k / E, k % E), x[k], acc);
        }
        acc = wave_sum(acc);
        // IQ2_S already has the flat row ordinal; don't keep j/rows/r live through lookahead.
        if (lane == 0u) reinterpret_cast<float*>(g.y)[T == 22u ? gr : uint64_t(j) * g.rows + r] = acc;
    }
}

// Untracked ring loads (opus-c). SIInsertWaitcnts cannot keep a 3-slot ring of compiler loads at 48 VGPRs: the
// register allocator rotates the slot registers through copies at the loop back edge, the pass loses the issue order
// and waits vmcnt(0) at the first unit of every pass (measured in the ISA; with or without the x reload, the batched
// store or the phantom-unit branches). So the ring's loads are asm the pass does not see, and each unit waits for its
// own slot with an explicit vmcnt(N) whose "+v" operands pin the slot registers: the compiler cannot read, copy or
// reuse them between the load and the wait. tools/ringcheck.py checks the built ISA for exactly that (no access to a
// pending ring register before a wait that covers it). vmcnt(N) is exact because loads retire in issue order; the
// untracked ea stores (store_untracked) and the self-draining x reload can only make a wait stricter.
__device__ __forceinline__ uint32_t ring_load_dword(GPtr<uint8_t> base, uint32_t off) {
    uint32_t r;
    asm volatile("global_load_dword %0, %1, %2 glc slc" : "=v"(r) : "v"(off), "s"(base) : "memory");
    return r;
}
__device__ __forceinline__ uint32_t ring_load_ushort(GPtr<uint8_t> base, uint32_t off) {
    uint32_t r;
    asm volatile("global_load_ushort %0, %1, %2 glc slc" : "=v"(r) : "v"(off), "s"(base) : "memory");
    return r;
}
template <uint32_t N>
__device__ __forceinline__ void ring_wait(uint32_t& a, uint32_t& b, uint32_t& c) {
    asm volatile("s_waitcnt vmcnt(%3)" : "+v"(a), "+v"(b), "+v"(c) : "n"(N) : "memory");
}
__device__ __forceinline__ void ring_drain() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
// opus-k: the gate / up ring uses the same untracked loads (see gudi_xxs_stream)
__device__ __forceinline__ uint32_t ring_load_ubyte(GPtr<uint8_t> base, uint32_t off) {
    uint32_t r;
    asm volatile("global_load_ubyte %0, %1, %2 glc slc" : "=v"(r) : "v"(off), "s"(base) : "memory");
    return r;
}
template <uint32_t N>
__device__ __forceinline__ void ring_wait6(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t& e, uint32_t& f) {
    asm volatile("s_waitcnt vmcnt(%6)" : "+v"(a), "+v"(b), "+v"(c), "+v"(d), "+v"(e), "+v"(f) : "n"(N) : "memory");
}

// ---- opus-o / opus-v: wave_range without 64-bit division (6-op kernel only) ----------------------------------------
// wave_range's floor(wv * units / W) is a uint64 division: a ~100-instruction scalar expansion per bound, 12 of them
// on the 6-op kernel's serial path (before the first weight load, before done[j], before the first down load). Exact
// 32-bit form: units = a W + b, so floor(wv units / W) = wv a + floor(wv b / W), with wv b < W^2 < 2^32 for W < 2^16
// (moe_iq_gudi refuses nwg >= 16384). Same values as wave_range for every input it accepts.
__device__ __forceinline__ uint32_t gudi_bound(uint32_t units, uint32_t nwg, uint32_t wv) {
    return mq::range_bound(units, nwg, wv);
}
__device__ __forceinline__ WaveRange gudi_wave_range(uint32_t units, uint32_t wg, uint32_t nwg, uint32_t wave) {
    return {gudi_bound(units, nwg, 4u * wg + wave), gudi_bound(units, nwg, 4u * wg + wave + 1u)};
}

// opus-v (from opus-o): x staging load of the 6-op prologue, untracked like the ring (see stage in moe_iq_gudi)
__device__ __forceinline__ v4f ring_load_x4(GPtr<uint8_t> base, uint32_t off) {
    v4f r;
    asm volatile("global_load_dwordx4 %0, %1, %2" : "=v"(r) : "v"(off), "s"(base) : "memory");
    return r;
}

// opus-v (from opus-o): load_x16 for the 6-op down stream with a uniform SGPR base (xbase + cj * x_stride) and a 32-bit
// lane offset instead of a per-lane 64-bit address: no VGPR pair / v_mad_u64_u32 held across the down ring.
__device__ __forceinline__ void load_x16s(uint64_t base, uint32_t voff, v4f& a, v4f& b, v4f& c, v4f& d) {
    asm volatile(
        "global_load_dwordx4 %0, %4, %5\n\t"
        "global_load_dwordx4 %1, %4, %5 offset:16\n\t"
        "global_load_dwordx4 %2, %4, %5 offset:1024\n\t"
        "global_load_dwordx4 %3, %4, %5 offset:1040\n\t"
        "s_waitcnt vmcnt(0)"
        : "=&v"(a), "=&v"(b), "=&v"(c), "=&v"(d)
        : "v"(voff), "s"(base)
        : "memory");
}

// ---- opus-c: the IQ2_XXS gate + up stream of the 6-op launch ---------------------------------------------------------
// iq2xxs_stream<2> line for line, as its own function: sharing the instantiation (and its lambdas, which are not
// always_inline) with vj_vm_moe_iq_16 let the 6-op kernel change the inliner's decisions there (44 -> 46 VGPRs,
// different code); with a private copy vj_vm_moe_iq_16 is byte-identical to opus1 again.
// Positions (unit, block c) are walked with a 3-slot register ring: while block p decodes, p + 1 and p + 2 are in
// flight. nb >= 3, so at most one row pair finishes per ring cycle; its reduction, epilogue and store run once per
// cycle (flush), after the cycle's first prefetch has been issued.
// opus-v (from opus-o): stage(N) runs once per wave after the first two ring slots are issued (N = 12 loads may stay
// in flight), so the x staging of the prologue overlaps the first weight round trip instead of preceding it.
template <uint32_t M, typename Stage>
__device__ __forceinline__ void gudi_xxs_stream(const Mat* mats, CPtr<uint32_t> ids, uint32_t k, uint32_t rows,
                                              uint32_t nb, const uint2* s_xq, const float* s_xs, const uint2* s_grid, const uint2* s_sgn,
                                              GOut y, uint32_t aflags, float aeps, uint32_t tid, uint32_t wg,
                                              uint32_t nwg, Stage&& stage) {
    const uint32_t lane = tid & 63u, q = lane >> 5, i = (lane >> 2) & 7u, l = lane & 3u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t upe = (rows + 1u) >> 1, units = k * upe;
    const WaveRange R = gudi_wave_range(units, wg, nwg, wave);
    // opus-v: no early return for a wave without units -- stage() must have a single call site (two inlined copies of
    // its pinned wait let the allocator copy pending x registers). Such a wave fetches two slots of a clamped valid
    // row (never consumed) and runs no pass; with 4096 units over 960 waves it does not occur for the real shape.
    const uint32_t total = R.ub < R.ue ? (R.ue - R.ub) * nb : 0u;  // (unit, block) positions of this wave
    const uint32_t lsub = 4u * i + l, l7 = 7u * l;
    const bool odd = (l & 1u) != 0u;  // opus-x probe 1

    // load cursor (uniform) + this lane's row-block base
    const uint32_t ub = min(R.ub, units - 1u);
    uint32_t lj = ub / upe, lrp = ub - lj * upe, lc = 0u, lrem = total;
    GPtr<uint8_t> lsc[M], lsg[M], lix[M];
    auto load_expert = [&](uint32_t j) {
        const uint64_t id = ids[j];
#pragma unroll
        for (uint32_t m = 0; m < M; ++m) {
            const CPtr<IqGemvDesc> g = opaque(mats[m].g);
            const CPtr<VjExpertIqGemvDesc> e = opaque(mats[m].e);
            lsc[m] = reinterpret_cast<GPtr<uint8_t>>(g->scale_plane + id * e->scale_stride);
            lsg[m] = reinterpret_cast<GPtr<uint8_t>>(g->sign_plane + id * e->sign_stride);
            lix[m] = reinterpret_cast<GPtr<uint8_t>>(g->index_plane + id * e->index_stride);
        }
    };
    load_expert(lj);
    uint32_t lrow = mul24(min(2u * lrp + q, rows - 1u), nb);

    struct Slot { uint32_t gi[M], a1[M], h[M]; };
    auto load = [&](Slot& s) {
        const uint32_t blk = lrow + lc;
#pragma unroll
        for (uint32_t m = 0; m < M; ++m) {
            s.gi[m] = ring_load_ubyte(lix[m], blk * 32u + lsub);
            s.a1[m] = ring_load_dword(lsg[m], blk * 32u + 4u * i);
            s.h[m] = ring_load_ushort(lsc[m], blk * 2u);
        }
        if (lrem > 1u) {  // else the cursor stays put: trailing prefetches re-read the last block (never consumed)
            --lrem;
            if (++lc == nb) {
                lc = 0u;
                if (++lrp == upe) { lrp = 0u; load_expert(++lj); }
                lrow = mul24(min(2u * lrp + q, rows - 1u), nb);
            }
        }
    };

    // compute cursor (uniform)
    uint32_t cc = 0u;
    float acc[M], bat[M];
#pragma unroll
    for (uint32_t m = 0; m < M; ++m) acc[m] = bat[m] = 0.0f;
    // Finished rows are parked in lanes (unit n of the batch -> lane n of each 32-lane half) and stored 32 units at a
    // time: on gfx9 a store pending next to loads makes every later vmcnt wait a vmcnt(0), so none sit in the ring.
    uint32_t nbat = 0u, bu0 = R.ub;  // uniform: rows parked, first unit of the batch
    auto store_batch = [&]() {
        const uint32_t n = lane & 31u;
        const uint32_t u = bu0 + n, j = u / upe, r = 2u * (u - j * upe) + q;
        const bool ok = n < nbat && r < rows;
        if constexpr (M == 2u) store_untracked(y + (j * rows + r), act_mul_f32(bat[0], bat[1], aflags, aeps), ok);
        else store_untracked(y + (j * rows + r), bat[0], ok);
        bu0 += nbat;
        nbat = 0u;
    };
    // opus-k: untracked ring (opus-c's down-ring scheme). With compiler loads the structurizer's exec-flow back edge
    // plus the new register assignment made SIInsertWaitcnts drain the ring (vmcnt(0)) once per cycle. Before a
    // slot is used, the two younger slots (6 loads each) may stay in flight; the "+v" operands pin its registers.
    // The wait is unconditional (also for a phantom step), so no CFG path leaves a slot pending into the next pass.
    static_assert(M == 2u, "the explicit ring wait counts 6 loads per slot");
    auto wait = [&](Slot& s) { ring_wait6<12u>(s.gi[0], s.gi[1], s.a1[0], s.a1[1], s.h[0], s.h[1]); };
    auto step = [&](const Slot& s) {
        // opus-k: this lane's 8 int8 activations (sub-block i, group l of block cc) and their block scale
        const uint2 xq = s_xq[cc * 32u + lsub];
        const float xs = s_xs[cc * 8u + i];
// opus-x probe 1 (quad-merged delayed rescale): the quad's 4 groups share d, ls and xs, so their int32 dots are
        // summed exactly; even lanes then carry gate, odd lanes up: ONE scale chain per lane instead of two.
        {
            // the four table reads are issued as one batch (the compiler can then cover them with a single lgkmcnt
            // instead of one wait per read): grid of gate / up, then the two sign-mask pairs.
            const uint2 gr0 = s_grid[s.gi[0]];
            const uint2 sm0 = s_sgn[__builtin_amdgcn_ubfe(s.a1[0], l7, 7u)];
            const uint2 gr1 = s_grid[s.gi[1]];
            const uint2 sm1 = s_sgn[__builtin_amdgcn_ubfe(s.a1[1], l7, 7u)];
            const int32_t dg = mq::dot8(mq::apply_signs(gr0.x, sm0.x), mq::apply_signs(gr0.y, sm0.y), xq.x, xq.y);
            const int32_t du = mq::dot8(mq::apply_signs(gr1.x, sm1.x), mq::apply_signs(gr1.y, sm1.y), xq.x, xq.y);
            int32_t p = odd ? du : dg;
            const int32_t r = odd ? dg : du;
            p += __builtin_amdgcn_update_dpp(0, r, 0xB1, 0xF, 0xF, false);  // lane ^ 1: own matrix, partner group
            p += __builtin_amdgcn_update_dpp(0, p, 0x4E, 0xF, 0xF, false);  // lane ^ 2: whole 32-weight sub-block
            // The block's f16 d cannot be deferred to the flush: acc spans every block of the row pair (nb steps,
            // one step per block), and each block carries its own d. (The 32-weight int32 sum, which *is* shared by
            // one d, is the quad merge above: 4 lanes -> one (2 s + 1) * dot chain per sub-block.)
            const uint32_t a1 = odd ? s.a1[1] : s.a1[0], h = odd ? s.h[1] : s.h[0];
            acc[0] = mq::q8_fma(h, mq::mul_odd_a1(p, a1), xs, acc[0]);
        }
        if (++cc == nb) {
            const bool mine = (lane & 31u) == nbat;
            const float v = xred8(acc[0]);  // lanes 4i + {0,2}: gate row, 4i + {1,3}: up row
            const float vg = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x00, 0xF, 0xF, true));
            const float vu = __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x55, 0xF, 0xF, true));
            bat[0] = mine ? vg : bat[0];
            bat[1] = mine ? vu : bat[1];
            asm volatile("v_mov_b32 %0, 0" : "=v"(acc[0]));  // opus-x: keep the reset in the flush block
            ++nbat;
            cc = 0u;
        }
    };

    Slot s0, s1, s2;
    load(s0);
    load(s1);
    stage(std::integral_constant<uint32_t, 12u>{});  // opus-v: x staging + barrier with s0 / s1 (12 loads) in flight
    // opus-k: whole passes of three steps, phantom steps skipped by a uniform branch (opus-c's down-ring shape). With
    // an exit after every step the structurizer adds exec-flow edges back into the loop that, with untracked loads,
    // would only be safe because exec is never 0 there; without them the explicit waits are exact on every CFG path.
    for (uint32_t p = 0; p < total; p += 3u) {
        // nb >= 3: at most one row pair finishes per pass, so nbat <= 32 at this check
        load(s2); if (nbat == 32u) store_batch(); wait(s0); step(s0);
        load(s0); wait(s1); if (p + 1u < total) step(s1);
        load(s1); wait(s2); if (p + 2u < total) step(s2);
    }
    // Only s0 / s1 (the trailing prefetches) can be pending here: every pass ends with s2 waited. The drain takes the
    // final batch's inputs as operands, so nothing store_batch computes can be scheduled above it into a pending
    // register (a plain "memory" asm does not order register moves; pinning s0 / s1 instead spills 5 VGPRs).
    asm volatile("s_waitcnt vmcnt(0)" : "+s"(nbat), "+s"(bu0), "+v"(bat[0]), "+v"(bat[1]) : : "memory");
    store_batch();
}
// ---- opus-c: dense IQ2_S down stream for the 6-op launch -----------------------------------------------------------
// v of quad lane C, for every lane of the quad (DPP quad_perm [C, C, C, C])
template <uint32_t C>
__device__ __forceinline__ uint32_t quad_bcast(uint32_t v) {
    return static_cast<uint32_t>(__builtin_amdgcn_mov_dpp(static_cast<int>(v), C * 0x55u, 0xF, 0xF, true));
}


// Same units, lanes, arithmetic and FMA order as iq2s_stream2; only the loads differ. iq2s_stream2 gives every lane
// seven byte / short loads per unit (qs[2], sign[2], qh, scale, d = 7 VGPRs for 8 useful bytes), so its 2-slot ring
// fits one unit in flight and drains with vmcnt(0) at every other unit. Here the quad (q, i) fetches exactly what its
// four lanes need with three plane-uniform loads, one register each, and DPP hands every lane its bytes:
//   a (index plane, dword): lane 0 / 1 = qs bytes 4i..4i+3 of block c = 0 / 1, lane 2 / 3 = qh bytes 4(i>>2)..+3 of c
//   b (sign plane,  dword): lane l = sign bytes 4i..4i+3 of block c = l & 1
//   c (scale plane, short): lane 0 / 1 = d of block c, lane 2 / 3 = scale bytes 2 + (i & 6), 3 + (i & 6) of c
// Every lane then extracts the same qs, qh bits, sign byte, scale nibble and d that iq2s_stream2's lane loads itself,
// so the decoded weights -- and every result bit -- are unchanged (tests/test_gudi_dense.cpp emulates both). All
// offsets stay 2-byte (c) / 4-byte (a, b) aligned within a plane; moe_iq_gudi refuses planes that are not.
// 3 VGPRs per slot let a 3-slot ring keep two units in flight while the third decodes.
// opus-v: handoff() (the per-slot wait of gudi_down) runs once per wave after the first two units are requested, so
// the first down weights stream in while wave 0 polls the slot counters (opus-o's prefetch, with opus-k's 3-slot
// ring). The weights do not depend on ea; only the x reload, after the handoff's acquire, does. No early return, so
// handoff() has one call site: a wave without units requests two never-consumed units of a valid clamped row.
template <typename Handoff>
__device__ __forceinline__ void gudi_iq2s_stream(Mat mat, CPtr<uint32_t> ids, uint32_t k, uint32_t rows,
                                                 uint64_t xbase, uint64_t x_stride, const uint2* s_grid,
                                                 const uint2* s_sgn, GOut y, uint32_t tid, uint32_t wg, uint32_t nwg,
                                                 Handoff&& handoff) {
    const uint32_t lane = tid & 63u, q = lane >> 5, i = (lane >> 2) & 7u, l = lane & 3u;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t upe = (rows + 1u) >> 1, units = k * upe;
    const WaveRange R = gudi_wave_range(units, wg, nwg, wave);
    const uint32_t xl = 32u * i + 8u * l, lc = l & 1u;
    const mq::DenseIq2sLane DL = mq::dense_iq2s_lane(i, l);

    const uint32_t ub = min(R.ub, units - 1u), n = R.ub < R.ue ? R.ue - R.ub : 0u;
    uint32_t lj = ub / upe, lrp = ub - lj * upe, lrem = n;
    GPtr<uint8_t> lsc, lsg, lix;
    auto load_expert = [&](uint32_t j) {
        const uint64_t id = ids[j];
        const CPtr<IqGemvDesc> g = opaque(mat.g);
        const CPtr<VjExpertIqGemvDesc> e = opaque(mat.e);
        lsc = reinterpret_cast<GPtr<uint8_t>>(g->scale_plane + id * e->scale_stride);
        lsg = reinterpret_cast<GPtr<uint8_t>>(g->sign_plane + id * e->sign_stride);
        lix = reinterpret_cast<GPtr<uint8_t>>(g->index_plane + id * e->index_stride);
    };
    load_expert(lj);

    struct Slot { uint32_t a, b, c; };
    auto load = [&](Slot& s) {
        const uint32_t bl = 2u * min(2u * lrp + q, rows - 1u) + lc;
        s.a = ring_load_dword(lix, mad24(bl, 40u, DL.ka));
        s.b = ring_load_dword(lsg, mad24(bl, 32u, DL.kb));
        s.c = ring_load_ushort(lsc, mad24(bl, 10u, DL.kc));
        if (lrem > 1u) {  // else the cursor stays put: trailing prefetches re-read the last unit (never consumed)
            --lrem;
            if (++lrp == upe) { lrp = 0u; load_expert(++lj); }
        }
    };

    uint32_t cj = lj, crp = lrp, xj = ~0u;
    // opus-k: x[256c + 32i + 8l + 0..7] as int8 (xq[c][0] = weights 0..3, xq[c][1] = 4..7) and the scale xs[c] of
    // its 32-float block (sub-block i of block c = the quad's 4 lanes): 6 VGPRs instead of 16 FP32
    uint32_t xq[2][2];
    float xs[2];
    auto quant8 = [&](const v4f& a, const v4f& b, uint32_t c) {
        float m = fmaxf(mq::absmax4(a.x, a.y, a.z, a.w), mq::absmax4(b.x, b.y, b.z, b.w));
        m = fmaxf(m, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(m), 0xB1, 0xF, 0xF, true)));  // lane ^ 1
        m = fmaxf(m, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(m), 0x4E, 0xF, 0xF, true)));  // lane ^ 2
        const float inv = mq::q8_inv(m);
        xs[c] = mq::q8_scale8(m);
        xq[c][0] = mq::q8_pack4(a.x, a.y, a.z, a.w, inv);
        xq[c][1] = mq::q8_pack4(b.x, b.y, b.z, b.w, inv);
    };
    float bat = 0.0f;
    uint32_t nbat = 0u, bu0 = R.ub;
    auto store_batch = [&]() {
        const uint32_t n = lane & 31u;
        const uint32_t u = bu0 + n, j = u / upe, r = 2u * (u - j * upe) + q;
        store_untracked(y + (j * rows + r), bat, n < nbat && r < rows);
        bu0 += nbat;
        nbat = 0u;
    };
    auto half = [&](const Slot& s, auto cc, float& acc) {
        constexpr uint32_t c = decltype(cc)::value;
        const uint32_t qsw = quad_bcast<c>(s.a), qhw = quad_bcast<2u + c>(s.a), sgw = quad_bcast<c>(s.b);
        const uint32_t h = quad_bcast<c>(s.c), scw = quad_bcast<2u + c>(s.c);
        // one v_bfe_u32 per field (index byte + its two high bits pre-scaled to the 8-byte grid entry, sign byte,
        // 4-bit scale): five shift / and instructions fewer per unit than the shift + and form.
        const uint2 gr = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint8_t*>(s_grid) +
                                                        mq::dense_iq2s_idx8(DL, qsw, qhw));
        const uint2 sm = s_sgn[mq::dense_iq2s_sign(DL, sgw)];
        const int32_t dot = mq::dot8(mq::apply_signs(gr.x, sm.x), mq::apply_signs(gr.y, sm.y), xq[c][0], xq[c][1]);
        acc = mq::q8_fma(h, mq::mul_odd(dot, mq::dense_iq2s_scale(DL, scw)), xs[c], acc);
    };
    auto unit = [&](Slot& s) {
        ring_wait<6u>(s.a, s.b, s.c);  // the two younger slots (3 loads each) may stay in flight
        if (cj != xj && (xj == ~0u || x_stride != 0u)) {
            v4f x0a, x0b, x1a, x1b;
            load_x16s(sgpr(xbase + uint64_t(cj) * x_stride), 32u * (lane & 31u), x0a, x0b, x1a, x1b);  // 4 xl = 32 (lane & 31)

            quant8(x0a, x0b, 0u);
            quant8(x1a, x1b, 1u);
        }
        xj = cj;
        float acc = 0.0f;
        half(s, std::integral_constant<uint32_t, 0u>{}, acc);
        half(s, std::integral_constant<uint32_t, 1u>{}, acc);
        const float v = xred32r(acc);  // one ds_swizzle + four DPP adds: one lgkmcnt drain per unit, not three
        bat = (lane & 31u) == nbat ? v : bat;
        ++nbat;
        if (++crp == upe) { crp = 0u; ++cj; }
    };

    // Whole passes of three units and no exit inside a pass: with a mid-pass exit the structurizer routes the loop
    // through an exec-flow block and SIInsertWaitcnts waits vmcnt(0) at the first unit (opus1 / opus-a: one drain per
    // pass). Units past the range are skipped by a uniform branch; their prefetches re-read the last unit.
    Slot A, B, C;
    load(A);
    load(B);
    handoff();  // opus-v: units A / B (6 loads) in flight across the slot-counter wait
    for (uint32_t u = 0; u < n; u += 3u) {
        if (nbat > 29u) store_batch();  // three units per pass: keep nbat <= 32
        load(C); unit(A);
        load(A); if (u + 1u < n) unit(B);
        load(B); if (u + 2u < n) unit(C);
    }
    ring_drain();  // the trailing prefetches (and a skipped phantom slot) land before their registers are reused
    store_batch();
}
#define GUDI_UP_STREAM gudi_xxs_stream<2u>
#define GUDI_DOWN_STREAM gudi_iq2s_stream
// ---- single-launch gate + up + SwiGLU + down (num_ops == 6; see the header) -----------------------------------------
constexpr uint32_t kGudiMaxK = 32u;                     // u32 counters per 128 B GridBarrier scratch slot
constexpr uint64_t kGudiTimeoutTicks = 200000000ull;   // s_memrealtime runs at 100 MHz on gfx906: 2 s
// opus-v: the status pointer lives in the last LDS qword (free in both phases: gate / up use s_lds[0, 672), down
// s_lds[0, 1280)). Every thread writes it at the kernel entry (the same value), so every wave reads back its own
// write (LDS is in order within a wave) and no barrier is needed. The read is volatile so it is not forwarded from the
// store. A refusal is status |= 1, idempotent, so it is done by every wave without a tid == 0 test (opus-k: thread 0
// only; same result). The structurizer merges every refusal into one exit block after the down stream, so whatever
// a refusal needs stays live to the end of the kernel: the status pointer (2 SGPRs) or the tid == 0 lane mask (2
// SGPRs), each 2 SGPR spills once the down units are prefetched before the handoff. This way it needs neither.
constexpr uint32_t kGudiStatusSlot = 1535u;
__device__ __forceinline__ uint32_t* gudi_status(const uint64_t* s_lds) {
    // the read is a flat load (generic pointer): retire this wave's ds_write of the slot first (DS and FLAT are not
    // ordered with each other); refusal / timeout paths only
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    return reinterpret_cast<uint32_t*>(sgpr(*static_cast<const volatile uint64_t*>(s_lds + kGudiStatusSlot)));
}
__device__ __forceinline__ void gudi_refuse(const uint64_t* s_lds) {
    uint32_t* const st = gudi_status(s_lds);
    if (st) atomicOr(st, 1u);
}

// expert-major unit range of the whole workgroup: the union of its four wave_range()s (opus-v: gudi_bound, 2 bounds)
__device__ __forceinline__ WaveRange wg_range(uint32_t units, uint32_t wg, uint32_t nwg) {
    return {gudi_bound(units, nwg, 4u * wg), gudi_bound(units, nwg, 4u * wg + 4u)};
}

// units of slot j (upe units each) inside [r.ub, r.ue)
__device__ __forceinline__ uint32_t units_in(WaveRange r, uint32_t j, uint32_t upe) {
    return min(r.ue, (j + 1u) * upe) - max(r.ub, j * upe);
}

template <typename U>
__device__ __forceinline__ GPtr<U> gptr(uint64_t va) { return reinterpret_cast<GPtr<U>>(va); }

// After the gate/up stream: per-slot release / bounded acquire, then the IQ2_S down stream from the same workgroup.
__device__ __forceinline__ void gudi_down(CPtr<VjVmOpDesc> pr0, uint64_t* s_lds, CPtr<uint32_t> ids,
                                          uint32_t k, uint32_t rows) {
    // opus-v (from opus-o): the prologue's checks prove kd == k, xsd == 4 rows, ...; GVN's equality propagation then
    // rewrote this function's uses of k / 4 rows to the prologue's level-2 loads and kept those live across the gate /
    // up stream (SGPR spills). Fresh SSA values stop that.
    asm volatile("" : "+s"(k), "+s"(rows));
    // re-read, not CSE'd with the prologue's loads: those SGPRs would otherwise stay live across the gate/up stream
    const CPtr<VjVmOpDesc> pr = opaque(pr0);
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    // IQ2_S grid for the LDS re-carve: all four loads in flight at once (opus-a issued load / wait / write four times),
    // overlapping the store drain and the barrier below.
    uint64_t g2[4];
#pragma unroll
    for (uint32_t u = 0; u < 4u; ++u) g2[u] = vegajet::ggml_tables::iq2s_grid[tid + kThreads * u];
    // The ea stores are invisible to SIInsertWaitcnts (store_untracked), which could therefore drop a compiler-placed
    // wait as redundant: retire them by hand. On gfx9 a retired store has reached L2 (L1 is write-through).
    asm volatile("s_waitcnt vmcnt(0)" ::: "memory");
    __syncthreads();  // every wave's ea rows are in L2; every wave is done with the IQ2_XXS tables and s_x

    // opus-v (from opus-o): opaque, so gd->rows / ->x / ->y are read here (under the ea store drain) instead of being
    // CSE'd with the prologue's level-2 loads and kept live across the gate / up stream (SGPR spills)
    const CPtr<IqGemvDesc> gd = opaque(cptr<IqGemvDesc>(pr[5].ptr0));
    const uint32_t drows = gd->rows;

    auto* done = reinterpret_cast<uint32_t*>(pr[2].ptr0);
    auto* ack = reinterpret_cast<uint32_t*>(pr[4].ptr0);
    const uint32_t upg = (rows + 1u) >> 1, upd = (drows + 1u) >> 1;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const WaveRange P = wg_range(k * upg, wg, nwg), C = wg_range(k * upd, wg, nwg);
    if (tid == 0u && P.ub < P.ue) {
        for (uint32_t j = P.ub / upg; j <= (P.ue - 1u) / upg; ++j)
            __hip_atomic_fetch_add(done + j, units_in(P, j, upg), __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // LDS: rebuild as the IQ2_S tables while the other slots finish
#pragma unroll
    for (uint32_t u = 0; u < 4u; ++u) s_lds[tid + kThreads * u] = g2[u];
    s_lds[1024u + tid] = mq::sign_entry(tid);

    // opus-v: the down stream requests its first two units, then runs this (one call site per wave)
    auto handoff = [&]() {
    // per-slot handoff: wave 0 waits for every slot of this workgroup's down range, bounded at 2 s
    if (wave == 0u && C.ub < C.ue) {
        const uint64_t t0 = __builtin_amdgcn_s_memrealtime();
        bool late = false;
        for (uint32_t j = C.ub / upd; j <= (C.ue - 1u) / upd && !late; ++j) {
            while (__builtin_amdgcn_readfirstlane(__hip_atomic_load(done + j, __ATOMIC_RELAXED,
                                                                    __HIP_MEMORY_SCOPE_AGENT)) < upg) {
                if (__builtin_amdgcn_s_memrealtime() - t0 > kGudiTimeoutTicks) { late = true; break; }
                __builtin_amdgcn_s_sleep(1);
            }
        }
        if (late && (tid & 63u) == 0u)  // opus-v: status parked in LDS by the prologue (see kGudiStatusSlot)
            atomicOr(gudi_status(s_lds), 2u);
    }
    __syncthreads();  // the slots are complete (or timed out) and the IQ2_S tables are in LDS
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");  // buffer_wbinvl1_vol: no stale ea line in this CU's L1
    if (tid == 0u && C.ub < C.ue) {
        for (uint32_t j = C.ub / upd; j <= (C.ue - 1u) / upd; ++j) {
            const uint32_t n = units_in(C, j, upd);
            if (__hip_atomic_fetch_add(ack + j, n, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) + n == upd) {
                // last reader of done[j]: every other consumer of slot j acked after it saw done[j] complete
                __hip_atomic_store(done + j, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(ack + j, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            }
        }
    }
    };
    GUDI_DOWN_STREAM({gd, cptr<VjExpertIqGemvDesc>(pr[5].ptr1)}, ids, k, drows, gd->x, 4ull * rows,
                     reinterpret_cast<const uint2*>(s_lds), reinterpret_cast<const uint2*>(s_lds + 1024u),
                     reinterpret_cast<GOut>(gd->y), tid, wg, nwg, handoff);

}

// The whole 6-op launch. Every check is uniform over the grid (descriptors and ids only): either every workgroup
// refuses or none does, so no workgroup can wait on a producer that returned. Shapes outside both stream paths are
// refused (status bit 0) -- the engine only emits this launch for IQ2_XXS gate/up + IQ2_S down with 512-wide ea.
//
// opus-c: the checks are the same as opus-a's, with the same outcome for every program (refuse / silent return for
// an empty slice / run), but the descriptors are read level by level -- the six op descriptors, then the six GEMV
// descriptors they point at, then the ids -- with every load of a level in flight at once and one branch per level.
// opus-a's short-circuit chain waited on ~45 dependent s_loads one by one before the first weight byte was requested.
// A level-2 pointer of an op whose opcode / flags do not match yet is replaced by a level-2 pointer that is known to be
// readable (pr[0]'s), so nothing is dereferenced that opus-a would not have dereferenced on its way to a refusal.
__device__ __forceinline__ void moe_iq_gudi(CPtr<VjVmOpDesc> pr, uint64_t* s_lds, uint64_t grid16) {
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    // level 1: the op descriptors
    const uint32_t op0 = pr[0].opcode, op1 = pr[1].opcode, op2 = pr[2].opcode, op3 = pr[3].opcode;
    const uint32_t op4 = pr[4].opcode, op5 = pr[5].opcode;
    const uint32_t f0 = pr[0].flags, f1 = pr[1].flags, f5 = pr[5].flags, aflags = pr[3].flags;
    const uint64_t p00 = pr[0].ptr0, p01 = pr[0].ptr1, p10 = pr[1].ptr0, p11 = pr[1].ptr1;
    const uint64_t bar2 = pr[2].ptr0, bar4 = pr[4].ptr0, ea = pr[3].ptr2, p50 = pr[5].ptr0, p51 = pr[5].ptr1;
    const float aeps = pr[3].eps;
    if (!((op0 == GemvIqPacked) & (op1 == GemvIqPacked) & (op2 == GridBarrier) & (op3 == ActMulF32) &
          ((f0 & ExpertIndexed) != 0u) & ((f1 & ExpertIndexed) != 0u) & (p00 != 0u) & (p01 != 0u) & (p10 != 0u) &
          (p11 != 0u))) {
        gudi_refuse(s_lds);
        return;
    }
    const bool ok5 = (op4 == GridBarrier) & (op5 == GemvIqPacked) & ((f5 & ExpertIndexed) != 0u) & (bar2 != 0u) &
                     (bar4 != 0u) & (p50 != 0u) & (p51 != 0u);
    asm volatile("" ::"s"(uint32_t(ok5)));  // every level-1 load before the first branch (no sinking past it)
    // level 2: the GEMV descriptors (down's only once pr[4] / pr[5] are what they must be)
    const CPtr<IqGemvDesc> g0 = cptr<IqGemvDesc>(p00), g1 = cptr<IqGemvDesc>(p10);
    const CPtr<VjExpertIqGemvDesc> e0 = cptr<VjExpertIqGemvDesc>(p01), e1 = cptr<VjExpertIqGemvDesc>(p11);
    const CPtr<IqGemvDesc> gd = cptr<IqGemvDesc>(ok5 ? p50 : p00);
    const CPtr<VjExpertIqGemvDesc> ed = cptr<VjExpertIqGemvDesc>(ok5 ? p51 : p01);
    const uint32_t rows = g0->rows, cols = g0->cols, k = e0->k;
    const uint32_t t0 = g0->type, t1 = g1->type, r1 = g1->rows, c1 = g1->cols, k1 = e1->k;
    const uint64_t x0 = g0->x, x1 = g1->x, ids0 = e0->ids, ids1 = e1->ids;
    const uint32_t experts = e0->experts;
    const uint64_t s00 = e0->scale_stride, s01 = e0->sign_stride, s02 = e0->index_stride, xs0 = e0->x_stride;
    const uint64_t s10 = e1->scale_stride, s11 = e1->sign_stride, s12 = e1->index_stride, xs1 = e1->x_stride;
    const uint32_t td = gd->type, cd = gd->cols, rd = gd->rows, kd = ed->k, exd = ed->experts;
    const uint64_t xd = gd->x, idsd = ed->ids, xsd = ed->x_stride;
    const uint64_t sd0 = ed->scale_stride, sd1 = ed->sign_stride, sd2 = ed->index_stride;
    // the dense down loads read dwords (index, sign) and shorts (scale) at block offsets: 4- / 2-byte aligned planes
    const bool aligned = (((gd->index_plane | gd->sign_plane | sd2 | sd1) & 3u) | ((gd->scale_plane | sd0) & 1u)) == 0u;
    const uint32_t nb = cols / 256u;
    const bool ok = (t0 == 16u) & (t1 == 16u) & (r1 == rows) & (c1 == cols) & ((cols & 255u) == 0u) & (k != 0u) &
                    (k1 == k) & (ids1 == ids0) & (s00 != 0u) & (s01 != 0u) & (s02 != 0u) & (s10 != 0u) & (s11 != 0u) &
                    (s12 != 0u) & (cols <= mq::kLdsXCols) & (nb >= 3u) & (uint64_t(rows) * nb < (1u << 24)) &
                    (xs0 == 0u) & (xs1 == 0u) & (x1 == x0) & ((x0 & 15u) == 0u) &  // opus-k: float4 x loads
                    // gudi_ok of opus-a: the down side
                    ok5 & (k <= kGudiMaxK) & (rows == 512u) & (td == 22u) & (cd == rows) & (rd < (1u << 22)) &
                    (xd == ea) & (kd == k) & (idsd == ids0) & (exd == experts) & (xsd == 4ull * rows) & (sd0 != 0u) &
                    (sd1 != 0u) & (sd2 != 0u) & aligned & (nwg < 16384u);  // opus-v: gudi_bound's 32-bit range

    asm volatile("" ::"s"(uint32_t(ok)));  // every level-2 load before the first branch
    if (rows == 0u || cols == 0u) return;  // no slice on this rank (uniform: nobody signals, nobody waits)
    if (!ok) {
        gudi_refuse(s_lds);
        return;
    }
    // level 3: the ids, eight loads per wait
    const CPtr<uint32_t> ids = cptr<uint32_t>(ids0);
    bool bad = false;
#pragma unroll 8
    for (uint32_t j = 0; j < k; ++j) bad |= ids[j] >= experts;
    if (bad) { gudi_refuse(s_lds); return; }
    // gate + up + clamped SwiGLU -> ea. x: every load of this thread in flight at once (opus-a: load / wait / write
    // per 256 columns), one barrier for x and the tables written by the kernel entry.
    // opus-k: x as int8 per 32-column block. Thread tid quantizes float4 f = tid + 256 u (cols <= 2048: u = 0, 1);
    // a block is 8 consecutive threads, its |max| reduced by quad DPP (lane ^ 1, ^ 2) and ds_swizzle (lane ^ 4).
    // LDS: xq bytes [cols] at s_lds + 384 (k-th byte = x[k]), xs8 floats [cols / 32] at s_lds + 640.
    auto* s_xq = reinterpret_cast<uint32_t*>(s_lds + 384u);
    auto* s_xs = reinterpret_cast<float*>(s_lds + 640u);
    const uint32_t nf = cols / 4u;
    s_lds[tid] = grid16;  // (its wait is the only compiler vmcnt here: before the untracked loads below are issued)
    if (tid < 128u) s_lds[256u + tid] = mq::sign_entry(mq::ksigns(tid));
    // opus-v (from opus-o): x is fetched by untracked loads (unconditional, clamped: the surplus ones are never
    // written) and quantized in stage(), which the stream calls after it has issued its first two ring slots -- the
    // x round trip and the first weight round trip overlap instead of following each other across the barrier.
    v4f xv[2];
#pragma unroll
    for (uint32_t u = 0; u < 2u; ++u) xv[u] = ring_load_x4(gptr<uint8_t>(x0), 16u * min(tid + kThreads * u, nf - 1u));
    auto stage = [&](auto cN) {
        asm volatile("s_waitcnt vmcnt(%2)" : "+v"(xv[0]), "+v"(xv[1]) : "n"(decltype(cN)::value) : "memory");
#pragma unroll
        for (uint32_t u = 0; u < 2u; ++u) {
            const v4f v = xv[u];
            float m = mq::absmax4(v.x, v.y, v.z, v.w);
            m = fmaxf(m, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(m), 0xB1, 0xF, 0xF, true)));  // lane ^ 1
            m = fmaxf(m, __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(m), 0x4E, 0xF, 0xF, true)));  // lane ^ 2
            m = fmaxf(m, __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(m), 0x101F)));          // lane ^ 4
            const uint32_t f = tid + kThreads * u;
            if (f < nf) {
                s_xq[f] = mq::q8_pack4(v.x, v.y, v.z, v.w, mq::q8_inv(m));
                if ((tid & 7u) == 0u) s_xs[f >> 3] = mq::q8_scale8(m);
            }
        }
        __syncthreads();
    };
    const Mat mats[2] = {{g0, e0}, {g1, e1}};
    GUDI_UP_STREAM(mats, ids, k, rows, nb, reinterpret_cast<const uint2*>(s_xq), s_xs,
                   reinterpret_cast<const uint2*>(s_lds), reinterpret_cast<const uint2*>(s_lds + 256u),
                   reinterpret_cast<GOut>(ea), aflags, aeps, tid, wg, nwg, stage);

    // per-slot handoff + IQ2_S down
    gudi_down(pr, s_lds, ids, k, rows);

}

}  // namespace

// Waves per SIMD: 5 (the 48-VGPR stream class) where the decoder fits; IQ3_XXS / IQ4_XS run at 4 (64 VGPRs, 0 B
// scratch) under a ratchet waiver in ops/kernels/hsaco_gates.txt until a hand-tuned decoder fits the class.
#define VJ_MOE_IQ_KERNEL(T, WAVES)                                                                                   \
    extern "C" __global__ __launch_bounds__(kThreads, WAVES) void vj_vm_moe_iq_##T(                                  \
        const VjVmOpDesc* __restrict__ program, uint32_t num_ops, uint32_t cache_policy, uint32_t* __restrict__ status) { \
        (void)cache_policy;                                                                                          \
        moe_iq<T##u>(program, num_ops, status);                                                                      \
    }
VJ_MOE_IQ_KERNEL(16, 5)  // IQ2_XXS (+ fused gate/up/ActMulF32)
VJ_MOE_IQ_KERNEL(18, 4)  // IQ3_XXS
VJ_MOE_IQ_KERNEL(20, 5)  // IQ4_NL
VJ_MOE_IQ_KERNEL(22, 5)  // IQ2_S
VJ_MOE_IQ_KERNEL(23, 4)  // IQ4_XS
VJ_MOE_IQ_KERNEL(42, 5)  // Q2_0
#undef VJ_MOE_IQ_KERNEL

// Single launch gate + up + SwiGLU + IQ2_S down (num_ops == 6, VEGAJET_FUSE_MOE_IQ_GUDI; see the header). One 12 KiB
// LDS block: IQ2_XXS grid (256) + signs (128) + x (kLdsXFloats) for gate / up, re-carved as the IQ2_S grid (1024) +
// signs (256) for down.
extern "C" __global__ __launch_bounds__(kThreads, 5) void vj_vm_moe_iq_16_22(
    const VjVmOpDesc* __restrict__ program, uint32_t num_ops, uint32_t cache_policy, uint32_t* __restrict__ status) {
    (void)cache_policy;
    __shared__ __attribute__((aligned(16))) uint64_t s_lds[384u + mq::kLdsXFloats / 2u];
    const uint32_t tid = threadIdx.x;
    if (num_ops != 6u) { refuse(status, tid); return; }
    s_lds[kGudiStatusSlot] = reinterpret_cast<uint64_t>(status);  // opus-v: every thread, see gudi_status
    // IQ2_XXS grid: requested first, written to LDS by moe_iq_gudi next to x, so its latency overlaps the descriptor reads
    const uint64_t grid16 = vegajet::ggml_tables::iq2xxs_grid[tid];
    moe_iq_gudi(cptr<VjVmOpDesc>(reinterpret_cast<uint64_t>(program)), s_lds, grid16);
}
#endif  // VJ_MOE_IQ_HOST_TEST
