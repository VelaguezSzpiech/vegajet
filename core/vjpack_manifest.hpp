// SPDX-License-Identifier: AGPL-3.0-only
// Manifest of a converted pack: the descriptor every consumer reads instead of the converted bytes.
//
// A pack is a directory holding `pack.json` plus one or more payload shards. The manifest records what the
// converter decided per tensor *pattern* (identical geometry, one entry per repeated shape), the resulting
// per-format totals, the source checkpoint's own quantisation geometry, and the model constants a planner
// needs. It is small - a 300 GiB conversion yields a few hundred patterns - so inspecting or planning a pack
// never touches a payload byte.
//
// Nothing in the manifest names a checkpoint: patterns are the tensor names the source container declared
// with their numeric components folded, roles come from core/rig_planner's classifier, and formats are
// whatever the converter targeted.
#pragma once

#include "core/block_rotation.hpp"
#include "core/safetensors_reader.hpp"

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vegajet::vjpack::manifest {

// One group of tensors that share a name pattern and geometry.
struct Pattern {
    std::string pattern;    // numeric components folded to N
    std::string role;       // rig::kind_name()
    std::string src_dtype;  // storage dtype in the source container
    std::string format;     // quant::native_format_name() of the stored planes
    uint32_t group = 0;     // sub-4-bit metadata group (0 for non-sub4 formats)
    uint64_t rows = 0, cols = 0;
    uint64_t count = 0;      // how many tensors this pattern covers
    uint64_t bytes_each = 0; // stored bytes per tensor
    bool drafter = false;    // belongs to the speculative head, not the trunk
    bool rotated = false;    // the stored codes are of R W, not of W (see Manifest::rotation)
};

struct FormatTotal {
    std::string format;
    uint32_t group = 0;
    uint64_t tensors = 0, bytes = 0;
};

// Expert pruning applied while packing: for each block, the source expert ids that were kept, in the order they
// are stored. The stored bank is dense and re-indexed 0..n-1, so a consumer that needs the source identity of a
// stored expert (a router row, a score file, an evaluation key) reads it from here and nowhere else.
struct LayerKeep {
    uint32_t layer = 0;
    std::vector<uint32_t> ids;  // source expert id of stored expert 0, 1, ...
};

struct PruneInfo {
    uint64_t src_experts = 0;   // routed experts the source declared per layer
    uint64_t kept_experts = 0;  // routed experts stored per layer (0 when no block was pruned)
    std::vector<LayerKeep> layers;
    bool present() const { return !layers.empty(); }
    uint64_t kept_total() const {
        uint64_t n = 0;
        for (const auto& l : layers) n += l.ids.size();
        return n;
    }
};

// A tensor the pack deliberately does not carry: too large to be resident, so its bytes stay in the source
// shard and the manifest records where. A consumer streams it from `mirror_path` instead of an HBM2 image.
struct ExternalTensor {
    std::string name;
    std::string source_shard;   // shard file inside the source checkpoint
    std::string mirror_path;    // directory the source shard is expected to be readable from
    uint64_t shard_offset = 0;  // absolute byte offset inside that shard
    uint64_t bytes = 0;
};

// One block's structure, recovered from the projections the source carries. The plan needs this per layer:
// a hybrid stack interleaves two attention designs and only some blocks carry hyper-connections.
struct LayerInfo {
    uint8_t mixer = 0;      // ops::MixerKind value
    uint8_t hc = 0;         // non-zero when the block mixes hyper-connection streams
    uint8_t ffn = 1;        // ops::FfnKind value (1 = expert bank, 0 = dense FFN)
    uint32_t kv_lora = 0;   // latent cache width
    uint32_t compress = 0;  // tokens per cache entry (0 = one per token)
};

// Model-wide geometry the plan needs beyond the scalar summary.
struct Structure {
    uint32_t q_lora = 0, qk_nope = 0, qk_rope = 0, v_head_dim = 0;
    uint32_t o_groups = 0, index_topk = 0, index_head_dim = 0, n_index_heads = 0;
    uint32_t moe_latent = 0, moe_groups = 0, moe_group_topk = 0;
    uint32_t hc_streams = 0, hc_iters = 0;
    uint32_t multimax_parts = 0;
    std::vector<LayerInfo> layers;
    // Empty maps explicitly mean independent caches; older manifests may lack sharing evidence.
    bool sharing_recorded = false;
    std::vector<int32_t> kv_source, index_source;
};

struct Manifest {
    // Container identity.
    std::string source_dir;
    uint64_t source_shards = 0, source_tensors = 0, source_bytes = 0;

    // Optional replacement inputs, before filtering/pruning. No overlay means the legacy source alone.
    std::string overlay_dir;
    std::vector<std::string> overlay_shards;
    uint64_t overlay_tensors = 0, overlay_bytes = 0;

    // Source quantisation geometry, carried through so a consumer can check a pack against its checkpoint.
    BlockQuant block_quant;
    // The routed bank's own geometry when the checkpoint stores it in a second (lower-precision) format than the
    // trunk - a hybrid checkpoint declares the trunk's block format globally and the expert format separately.
    // `present` is false when the whole source shares one format.
    BlockQuant expert_quant;

    // The rotation the packed codes were produced under (identity when `block` is 0). A consumer must apply the
    // same transform to the activation vector of an affected projection, and derive its signs from
    // (scheme, block, seed) - never from a table this manifest does not carry.
    quant::BlockRotation rotation;

    // Expert pruning that ran while packing, and the tensors left outside the payload.
    PruneInfo prune;
    std::vector<ExternalTensor> external;

    // Model constants a planner needs, taken from the source descriptor.
    std::string arch;
    uint64_t n_layer = 0, n_embd = 0, n_head = 0, n_head_kv = 0, head_dim = 0;
    uint64_t n_ctx_train = 0, n_expert = 0, n_expert_used = 0;
    uint64_t kv_elems_per_token = 0, n_kv_layers = 0, n_compressed_kv_layers = 0;

    // Payload layout.
    std::vector<std::string> data_shards;
    uint64_t data_bytes = 0;

    Structure structure;

    std::vector<Pattern> patterns;
    std::vector<FormatTotal> formats;

    uint64_t weights_bytes() const;   // stored payload across every pattern
    uint64_t tensors() const;         // tensors covered by the patterns
    uint64_t drafter_bytes() const;   // payload of the speculative head
    uint64_t drafter_tensors() const;
    uint64_t external_bytes() const;  // bytes deliberately left in the source shards

    bool save(const std::string& dir, std::string* err = nullptr) const;
    bool load(const std::string& dir, std::string* err = nullptr);
};

// Per-tensor payload index (`pack.idx`, beside `pack.json`). The manifest keeps one entry per repeated geometry,
// which sizes and plans a pack but cannot locate a single tensor: the converter streams the payload in job order
// and a stored length is a function of the tensor's geometry, format and group alone. The converter therefore also
// records every tensor's exact byte range, after reconciling the reconstruction with the manifest it published, so
// a consumer reads a tensor by name in constant time and a shifted offset cannot reach disk unnoticed.
inline constexpr uint32_t kIndexVerbatimFormat = 0xFFFFFFFFu;  // payload is the source's own bytes
// Block-scaled FP8 plane set built by the converter from a wider source (codes plane, then the FP32 scale grid);
// `group` carries the grid's column block, the row block is the pack's block_quant (or `group` when it declares none).
inline constexpr uint32_t kIndexFp8BlockFormat = 0xFFFFFFFEu;
inline constexpr const char* kIndexFile = "pack.idx";

// vjpack profile of FITQ 1.0 packed SyAv, NOT a quant::NativeFormat / DOT8 image.
// One converted record per expert projection. group=128 marks input-only orthonormal
// H128 (all signs +1); disk_type, unused for converted weights, holds the fp32 unit bits.
// No global pack rotation. Payload: row-major 16x16 tile streams, then N LE fp16 s_row.
// No guards or per-row padding. IDs are local to pack.idx, not upstream FITQ code numbers.
enum FitqFormat : uint32_t {
    VJ_FMT_FITQ_T2  = 0x46510008u,
    VJ_FMT_FITQ_T25 = 0x4651000au,
    VJ_FMT_FITQ_T3  = 0x4651000cu,
};
inline constexpr uint32_t kFitqFwhtH128 = 128;
// Distinguish two-sided H128 from the old input-only sizing images. Sign
// planes are reproducible MT19937 words, shared across experts/projections.
inline constexpr uint32_t kFitqSigned128 = 0x10080;
inline constexpr uint32_t kFitqSeedIn = 1214, kFitqSeedOut = 1215;
inline constexpr float kFitqT3Unit = 0.02089974470436573f;
inline constexpr uint64_t fitq_t3_bytes(uint64_t rows, uint64_t cols) {
    return rows && cols && rows <= UINT32_MAX && cols <= UINT32_MAX && !(rows % 16) && !(cols % 128)
        ? rows / 16 * (cols / 16) * 96 + 2 * rows : 0;
}
static_assert(2 * fitq_t3_bytes(768, 5120) + fitq_t3_bytes(5120, 768) == 4436992);
inline constexpr uint32_t fitq_tile_bytes(uint32_t f) {
    return f == VJ_FMT_FITQ_T2 ? 64 : f == VJ_FMT_FITQ_T25 ? 80 : f == VJ_FMT_FITQ_T3 ? 96 : 0;
}
inline constexpr const char* fitq_name(uint32_t f) {
    return f == VJ_FMT_FITQ_T2 ? "VJ_FMT_FITQ_T2" : f == VJ_FMT_FITQ_T25 ? "VJ_FMT_FITQ_T25" :
           f == VJ_FMT_FITQ_T3 ? "VJ_FMT_FITQ_T3" : nullptr;
}

struct IndexEntry {
    std::string name;
    uint64_t offset = 0;  // byte offset inside the concatenated payload shards
    uint64_t bytes = 0;
    uint64_t rows = 0;    // ne[0]: the dimension the payload counts rows over
    uint64_t cols = 0;    // ne[1]
    uint32_t group = 0;   // sub-4-bit metadata group (0 when the payload is not sub4)
    uint32_t format = kIndexVerbatimFormat;
    uint32_t disk_type = kUnknownDiskType;  // ggml id of the stored bytes when the payload is verbatim
    bool drafter = false;
    bool converted = false;  // plane set built by the converter (otherwise the source's stored bytes)
};

class Index {
public:
    uint64_t data_bytes = 0;
    std::vector<IndexEntry> entries;  // payload order

    bool save(const std::string& dir, std::string* err = nullptr) const;
    bool load(const std::string& dir, std::string* err = nullptr);
    // Rebuild a virtual payload (e.g. filtered base + rebased side shards).
    // Reject duplicate names before publishing the replacement lookup table.
    bool reset_entries(std::vector<IndexEntry> replacement, uint64_t bytes) {
        decltype(by_name_) names;
        if (replacement.size() > UINT32_MAX) return false;
        for (size_t i = 0; i < replacement.size(); ++i) {
            const auto& e = replacement[i];
            if (!e.bytes || e.offset > bytes || e.bytes > bytes - e.offset ||
                !names.emplace(e.name, static_cast<uint32_t>(i)).second) return false;
        }
        entries.swap(replacement);
        by_name_.swap(names);
        data_bytes = bytes;
        return true;
    }
    const IndexEntry* find(const std::string& name) const;
    size_t index_of(const std::string& name) const;  // npos when the name is absent

private:
    std::unordered_map<std::string, uint32_t> by_name_;
};

// Fold the numeric components of a tensor name: "a.12.b.3.w" -> "a.N.b.N.w".
std::string fold_name(const std::string& name);

}  // namespace vegajet::vjpack::manifest
