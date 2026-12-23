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
    // Converted-pack metadata (zero/empty for GGUF artifacts):
    uint32_t experts = 0;            // explicit per-tensor routed-expert count (heterogeneous pack banks)
    std::string scale_name;          // companion UE8M0 scale grid of a verbatim block-FP8 tensor
    uint32_t scale_block_rows = 0, scale_block_cols = 0;
    bool bf16_weight_image = false;  // this FP8-block projection is uploaded as a bf16 [rows][cols] image
    // this FP8-block projection (grouped wo_a) stays native in VRAM: E4M3 codes [rows][cols] ++ the UE8M0 scale grid
    // [ceil(rows/br)][ceil(cols/bc)] (half the bf16 image). Mutually exclusive with bf16_weight_image.
    bool fp8_native_weight = false;
    // VJ_DS41_WOA_W4=1: the native-FP8 grouped wo_a is transcoded at upload time to the two-plane VJ_Q4_DOT8
    // image (signed nibbles + FP16 group-32 scales) and dispatched through olora_wo_a_w4_kernel. Requires
    // fp8_native_weight; default 0 leaves the verbatim native-FP8 image and kernel untouched.
    bool woa_w4_weight = false;
    // VJ_DS41_QKV_W4=1: the verbatim FP8-block attn_q_a / attn_kv projection (backbone or mtp block) is transcoded at
    // upload time to the same two-plane VJ_Q4_DOT8 image and read as W4A8 (GemvQ4A8 / trunk kW4A8). The source FP8
    // image is not retained in VRAM. The VJ_DS41_TRUNK_ALL_W4=1 umbrella also sets this for layers.1.engram.wkv and
    // mtp.0.main_proj (keeping layers.14.engram.wkv FP8). Default 0 leaves the FP8->Q8 image and kernel untouched.
    bool qkv_w4_weight = false;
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
    // The architecture's lowering runs routed experts stored as Q4_K / Q5_K / Q6_K / Q8_0 / Q4_0 IN PLACE from their
    // GGUF blocks (VJ_IQ_PACKED stream, bailingmoe3: the vj_ling_kq_* standalone kernels). Then VJ_IQ_PACKED is
    // lossless AND runnable for such experts, so it beats every lossy repack: neither the VEGAJET_FAST_DOT8 K-quant
    // -> VJ_Q4_DOT8 promotion nor a lossy fallback may take a set it fits. Set by the executor from the description.
    bool native_kquant_experts = false;
    // Crossover law inputs. I* is the roofline ridge in VALU instructions per byte (0 = 4.25, the repo default
    // with no profile); hbm_gbs the card's sustained streaming bandwidth (0 = 800). format_bw_gbs holds measured
    // per-format M=1 bandwidths from hw_profile.json ("VJ_Q4_DOT8", "VJ_IQ_PACKED/<ggml type id>", ...), which
    // replace the roofline estimate for that format.
    double i_star = 0.0;
    double hbm_gbs = 0.0;
    std::vector<std::pair<std::string, double>> format_bw_gbs;
};

// Effective M=1 streaming bandwidth (GB/s of stored bytes) of format `f` decoding disk type `disk` under `p`.
double format_bw_gbs(const FormatPolicy& p, quant::NativeFormat f, uint32_t disk);

// `shard_fraction` is the share of every projection tensor this GPU holds (1.0 = it holds them all).
// Must be finite and within [0,1]; an out-of-range or NaN value is a refusal, never a clamp, because
// clamping NaN to 0 would silently price the shard as empty.
// Returns false and fills `first` on the first refusal: an incomplete descriptor, a tensor missing from
// the artifact or listed twice, a shape whose element count overflows 64 bits, columns that are not a
// whole number of quant blocks or GGML disk rows, an unsupported disk quant, a VJ_IQ_PACKED footprint
// that cannot be sized, an enumeration that yielded no projection tensors, or a budget overrun. `out` is
// cleared on entry, so a refused call never leaves a previous artifact's numbers readable.
//
// Routed experts: one format for the whole set, chosen on dense + experts against the per-GPU budget from
//   VJ_Q4_DOT8 (4.5 bpw), VJ_Q3_DOT8 (3.5), VJ_Q2_DOT8 (2.5), VJ_IQ_PACKED (the disk bits, no repack)
// 1. Lossless first. A format is lossy when it stores any expert at fewer bits per weight than that expert's
//    GGML disk type (exact comparison of payload bpw). Lossy formats are never taken while a lossless one fits;
//    with none fitting, only policy.allow_lossy_requant takes one, the widest that fits.
// 2. Crossover law. Among lossless formats that fit, the shortest modelled M=1 streaming time wins, so a wider
//    format is taken only when bw_new / bw_old > bpw_new / bpw_old. Per-format bandwidth is the profile's measured
//    value (policy.format_bw_gbs) or bw_hbm / max(1, inst_per_byte / I*). Ties keep VJ_IQ_PACKED.
// A dense part that overruns the budget on its own leaves the experts at VJ_Q4_DOT8 and is refused against the
// dense tensor. The sub-4-bit tiers also need policy.admit_sub4, 64-aligned rows and a CPU decoder for every expert
// disk type. expert_note lists every candidate (bytes, modelled time, fit, lossy) whenever the result is not a
// lossless VJ_Q4_DOT8.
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
