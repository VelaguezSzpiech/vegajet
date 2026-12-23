// SPDX-License-Identifier: AGPL-3.0-only
// CPU interpreter for the universal VM op stream (ops/kernels/vj_vm_desc.hpp, ops/kernels/vj_universal_vm.hip).
//
// One descriptor is one step, executed sequentially on the host against a Memory map of device virtual addresses.
// Every supported opcode mirrors the gfx906 kernel op by op: the same operand slots (ptr0..ptr4), the same per-block
// scale geometry, the same activation and epilogue arithmetic. The goal is a reference a rig run can be diffed
// against, not a second algorithm, so an opcode without a faithful host translation returns false and names itself
// instead of approximating. Only the reduction order differs from the device (sequential here, wave shuffles there),
// which is float rounding, not semantics.
#pragma once

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "ops/kernels/vj_vm_desc.hpp"

namespace vegajet::vminterp {

// Device VA space -> host byte buffers. Regions never overlap and keep their storage once added, so a pointer
// returned by add_region or ptr<T> stays valid while more regions are mapped.
class Memory {
  public:
    // Maps [va, va+bytes) to a fresh zeroed host buffer and returns it. Throws std::invalid_argument on a zero
    // size, a duplicate base, or an overlap with an existing region.
    uint8_t* add_region(uint64_t va, size_t bytes);

    // Bounds-checked byte range. Throws std::out_of_range naming the requested VA when it is unmapped or runs past
    // the end of the region that holds it (a descriptor pointing at the wrong slot is a launch bug, not a value).
    uint8_t* raw(uint64_t va, uint64_t bytes);
    const uint8_t* raw(uint64_t va, uint64_t bytes) const;

    // 'count' objects of T starting at 'va'; same bounds check as raw().
    template <class T>
    T* ptr(uint64_t va, uint64_t count = 1) {
        return reinterpret_cast<T*>(raw(va, sizeof(T) * count));
    }
    template <class T>
    const T* ptr(uint64_t va, uint64_t count = 1) const {
        return reinterpret_cast<const T*>(raw(va, sizeof(T) * count));
    }

    bool contains(uint64_t va, uint64_t bytes) const;
    size_t region_count() const { return regions_.size(); }
    void clear() { regions_.clear(); }

  private:
    struct Region {
        uint64_t va;
        std::vector<uint8_t> bytes;
    };
    std::vector<Region> regions_;  // ascending va, non-overlapping
};

// Opcode label for reports (the enum spelling in vj_vm_desc.hpp); unknown ids come back as "?".
const char* opcode_name(uint32_t opcode);

// ---------------------------------------------------------------- opcode contracts
// Operand slots are the kernel's (ops/kernels/vj_universal_vm.hip); per-element math is the shared
// ops/kernels/vj_vm_math.hpp (vmm::*) exactly where the kernel calls it, so host and device agree on rounding.
//
// GEMVs: ptr0 weights, ptr1 FP16 row scales [rows,ceil(cols/32)], ptr2 activations, ptr3 FP32 per-32 scales,
//   ptr4 FP32 y[rows]. GemvQ3Dot8/GemvQ2Dot8 read ptr3 as a per-32 float2{x_scale, zero_sum} and require
//   zero_sum == x_scale * sum(a) over that block -- the binder stores the *scaled* sum, not the raw sum, and the
//   host applies x_scale * dot - zero * zero_sum as the kernel's FP32 epilogue does. Fed a raw sum, the zero point
//   is scaled twice and every row drifts. That is what this interpreter implements; it never recomputes the pair.
// Routed experts (GemvQ8Dp4a, GemvQ4A8, GemvQ4Dot8, GemvQ3Dot8, GemvQ2Dot8): Flag::ExpertIndexed moves ptr3 to a
//   VjExpertGemvDesc holding the u32[k] ids, the activation-scale plane, the per-expert byte strides of the weight
//   and row-scale planes, k and the expert count. Expert j (selection order) then reads slab ids[j] of every plane
//   and writes y[j * rows + r], so a gate/up GEMV produces [k, ff] and a down GEMV [k, d].
//   Flag::ExpertSplitAct gives each expert its own activation slice and scales (the down projection: x + j * act
//   bytes, scales + j * scale bytes); without it the k experts share one vector (gate/up).
// Producers (ArResRmsQ8, ActMulQ8, QuantizeF32) with Flag::Sub4Activation write the sub-4-bit activation layout
//   instead of the Q8 one, in the same slots: signed int4 codes two per byte (cols / 2 bytes, low nibble first) and
//   a float2{scale, scale * sum(codes)} pair per 32 columns (2 * nb floats), which is exactly what GemvQ3Dot8 /
//   GemvQ2Dot8 consume -- so a sub-4-bit FFN needs no repack op between the producer and the GEMV.
// ArResRmsQ8: one FP32 vector, cols wide (rows is unused, the kernel owns a single token): ptr0 x, ptr1 residual
//   in/out, ptr2 norm weights, ptr3 int8 Q8 out, ptr4 FP32 scale per 32, eps.
// ActMulQ8: one FP32 vector, cols wide: ptr0 gate, ptr1 up, ptr2 int8 Q8 out, ptr3 FP32 scale per 32;
//   GeGluActivation selects tanh-approximate GELU, otherwise SiLU.
// QkNormRopeKv: rows=heads, cols=head dim: ptr0 FP32 vectors, ptr1 FP32 norm weights, ptr2 optional FP32 output
//   (ptr2 == 0 normalises in place), ptr3 optional FP32 inverse-frequency table [rot/2], ptr4 rotary dims
//   (0 = the whole head), aux0 = position, eps = RMS epsilon, SkipRms = RoPE without the norm.
// FlashDecodeGqa: ptr0 -> VjVmFlashDesc, ptr1 optional -> AttnMaskDesc (sinks, window). Paged FP16 K/V cache,
//   GQA groups, one query token, streaming softmax; the sparse indexer bitmap (AttnMaskDesc::sel) is refused.
// GatedNorm: ptr0 x [rows,cols], ptr1 w [cols], ptr2 z [rows,cols], ptr3 out [rows,cols]; rms(x)*w*act(z) through
//   vmm::gated_norm_elem, act = SiLU under SiluGate else sigmoid; GateOnly = x*sigmoid(z) with no norm.
// RmsF32: ptr0 input, ptr1 FP32 weights [cols], ptr2 output, [rows,cols]; eps.
// GridBarrier: no-op. Sequential host execution already orders everything after it, so a program runs straight
//   through a barrier instead of being split at one.
// Everything else (MlaAbsorb, LatentAttention, the Hc/Gdn/Indexer/KPool/Ple/Engram families, ...) has no host
// translation: run_op refuses it by name and unsupported() lists it.

// Runs one descriptor. true on success; false with a non-empty *why when the opcode has no host implementation or
// its geometry cannot be honoured. An operand outside the mapped regions throws std::out_of_range from Memory.
bool run_op(Memory& mem, const vm::VjVmOpDesc& op, std::string* why);

// The token backend supplies the exact IoBlock::next VA; standalone run_op writes only the token.
bool run_token_argmax(Memory& mem, const vm::VjVmOpDesc& op, uint64_t expected_next, std::string* why);

// Sequential single-threaded execution of 'program'. On failure *why names the failing step index and opcode.
// GridBarrier steps are no-ops here, so a program written for the device's launch splitting runs unmodified.
bool run_program(Memory& mem, const std::vector<vm::VjVmOpDesc>& program, std::string* why);

// Labels of the opcodes in 'program' that run_op cannot execute, one per distinct opcode in first-appearance
// order (an unknown id comes back as "? (opcode N)"). Empty when the whole program is replayable; a report helper,
// it executes nothing and touches no memory.
std::vector<std::string> unsupported(const std::vector<vm::VjVmOpDesc>& program);

}  // namespace vegajet::vminterp
