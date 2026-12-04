// SPDX-License-Identifier: AGPL-3.0-only
// Universal support gate: every model/quant decision that has to be settled BEFORE a device
// allocation is taken here, so `vegajet run` and `vegajet serve` refuse an artifact by naming the
// exact tensor, op and shape instead of failing in the middle of an upload.
//
// Format policy by tensor role (gfx906 measurements):
//   dense projections / shared expert / MTP draft / LM head -> VJ_Q8_DP4A (v_dot4_i32_i8)
//   routed MoE experts -> ONE decision for the whole routed set: VJ_Q4_DOT8 (v_dot8_i32_i4) when
//   that set fits the per-GPU budget, otherwise VJ_IQ_PACKED. Per-layer mixed formats would fork
//   the descriptor ABI, so the choice is global.
// No odd-256B row padding: it measured 6-9 % slower than the plain 128-bit stride.
#pragma once

#include "core/quant_repacker.hpp"
#include "ops/layer_plan.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::universal {

// TensorSpec.disk_type for "not read from a GGUF header": the decoder check is skipped and the tensor is
// sized from its native format alone, which is exact for VJ_Q8_DP4A / VJ_Q4_DOT8 and impossible for
// VJ_IQ_PACKED (whose footprint comes from the disk row). This is a caller assertion, so a path that
// needs the disk type refuses an unspecified one by tensor name rather than guessing a footprint.
constexpr uint32_t kDiskUnspecified = 0xFFFFFFFFu;

// One projection tensor of the artifact, as read from GGUF metadata.
struct TensorSpec {
    std::string name;
    quant::TensorRole role = quant::TensorRole::Other;
    std::vector<uint64_t> shape;  // GGUF ne dims, fastest-varying first
    uint32_t disk_type = kDiskUnspecified;
    bool present = true;
};

struct Refusal {
    std::string tensor, op, reason;
    std::vector<uint64_t> shape;
    std::string describe() const;
};

// Device footprint of one tensor held entirely by this GPU, in the given native format.
uint64_t tensor_bytes(quant::NativeFormat fmt, uint32_t disk_type, uint64_t rows, uint64_t cols);

// Disk-quant support exactly as the loader sees it.
bool disk_supported(uint32_t disk_type);

// One global format decision plus a cumulative budget check for a single GPU.
struct FormatDecision {
    quant::NativeFormat dense = quant::NativeFormat::VJ_Q8_DP4A;
    quant::NativeFormat expert = quant::NativeFormat::VJ_Q4_DOT8;
    uint64_t dense_bytes = 0;   // held by this GPU
    uint64_t expert_bytes = 0;  // held by this GPU
    uint64_t total_bytes = 0;
    uint64_t budget_bytes = 0;
    // Bytes this shard is charged for whole-row rounding beyond its exact fractional share. Shards are
    // rounded UP per tensor, so they never under-count and their sum can exceed the model slightly; a
    // nominal fair share (budget = model/3) can therefore be refused by a few rows' worth. Non-zero here
    // explains that refusal instead of leaving it looking arbitrary.
    uint64_t slack_bytes = 0;
    uint32_t n_tensors = 0;
    // Empty when the routed experts stay at VJ_Q4_DOT8. Otherwise names every tier that was tried, its
    // footprint, and why it was passed over, so a downgrade is never silent.
    std::string expert_note;
};

// The sub-4-bit routed-expert tiers (VJ_Q3_DOT8 3.5 bpw, VJ_Q2_DOT8 2.5 bpw) are admitted because the CPU
// layout oracle (tests/test_sub4_dot8.cpp) and the offline gfx906 gate of ops/kernels/vj_sub4_dot8.hip both
// pass. Setting this back to false closes the chain to VJ_Q4_DOT8 -> VJ_IQ_PACKED, with a note saying the
// sub-4-bit tiers were not admitted. Admission is a CPU-side statement: GPU numerical parity of these kernels
// is unverified until a rig run checks them against the same oracle.
inline constexpr bool kSub4ExpertTiersAdmitted = true;

struct FormatPolicy {
    bool admit_sub4 = kSub4ExpertTiersAdmitted;
    // Lossless-first: a sub-4-bit tier narrower than the experts' own disk precision is a lossy downward
    // requant. By default it is never taken; with this flag it is taken only when VJ_IQ_PACKED (lossless)
    // does not fit. Up-packs and same-class requants (target within 1/16 of the source footprint, e.g.
    // IQ2_S / Q2_K -> VJ_Q2_DOT8) are not gated by it.
    bool allow_lossy_requant = false;
};

// `shard_fraction` is the share of every projection tensor this GPU holds (1.0 = it holds them all).
// Must be finite and within [0,1]; an out-of-range or NaN value is a refusal, never a clamp, because
// clamping NaN to 0 would silently price the shard as empty.
// Returns false and fills `first` on the first refusal: an incomplete descriptor, a tensor missing from
// the artifact or listed twice, a shape whose element count overflows 64 bits, columns that are not a
// whole number of quant blocks or GGML disk rows, an unsupported disk quant, a VJ_IQ_PACKED footprint
// that cannot be sized, an enumeration that yielded no projection tensors, or a budget overrun. `out` is
// cleared on entry, so a refused call never leaves a previous artifact's numbers readable.
//
// Routed experts take the first tier at which dense + experts fits the per-GPU budget:
//   VJ_Q4_DOT8 -> VJ_Q3_DOT8 (3.5 bpw) -> VJ_Q2_DOT8 (2.5 bpw) -> VJ_IQ_PACKED (disk bpw)
// A dense part that overruns the budget on its own leaves the experts at VJ_Q4_DOT8 and is refused against
// the dense tensor. A sub-4-bit tier whose footprint is more than 1/16 below the set's VJ_IQ_PACKED
// footprint is lossy: it is skipped whenever VJ_IQ_PACKED fits, and otherwise only taken under
// policy.allow_lossy_requant. The note says which rule skipped it.
// The two sub-4-bit tiers need policy.admit_sub4, every expert row a multiple of 64 values, and a GGML
// disk type with a CPU decoder to repack from; a set that fails any of these skips both, and the note
// says which tensor blocked them.
bool choose_formats(const ops::ModelDesc& m, const std::vector<TensorSpec>& tensors,
                    uint64_t vram_budget_per_gpu, double shard_fraction, const FormatPolicy& policy,
                    FormatDecision* out, Refusal* first);
// Same, under the default policy.
bool choose_formats(const ops::ModelDesc& m, const std::vector<TensorSpec>& tensors,
                    uint64_t vram_budget_per_gpu, double shard_fraction, FormatDecision* out,
                    Refusal* first);

// Op name a role/format pair binds to, for refusal messages.
const char* role_op(quant::TensorRole role, quant::NativeFormat fmt);

} // namespace vegajet::universal
