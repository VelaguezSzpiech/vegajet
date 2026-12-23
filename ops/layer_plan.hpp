// SPDX-License-Identifier: AGPL-3.0-only
// Descriptor-driven step planner: ModelDesc + TpDesc + StepDesc -> per-GPU OpDesc sequence with barrier bits.
//
// Every dimension comes from ModelDesc (filled from GGUF metadata by a plugin). Sharding uses core/sharder
// (bandwidth-proportional, b=32 rows, GQA KV replication, sequence-sharded single-KV attention); GEMV split-K and
// decode split-KV come from core/launch_planner. N == 1 emits no AllReduce at all.
//
// Covered families: hybrid GDN+GQA MoE, pure MoE (shared expert optional, split-FF or whole-expert sharding),
// dense GQA. Pure data, CPU-compilable; the GPU backend binds OpKind -> kernel symbol.
#pragma once

#include "core/quant_repacker.hpp"
#include "ops/op_desc.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::ops {

// How a block mixes information across the sequence. `Hca` is a block whose cache holds one latent per
// `compress_ratio` tokens (a learned compressor replaces the per-token K/V), `Mla` one whose cache holds a
// per-token latent of `kv_lora` plus `qk_rope` elements only. Both are ordinary attention blocks from the
// planner's point of view: what changes is the cache width and the projections in front of it.
enum class MixerKind : uint8_t { Gqa = 0, Gdn = 1, Hca = 2, Mla = 3 };
enum class FfnKind : uint8_t { Dense = 0, Moe = 1 };
enum class ExpertShard : uint8_t {
    SplitFf = 0,      // every expert's FF width is split across GPUs (each token touches all GPUs)
    WholeExperts = 1, // experts are distributed whole (expert parallel)
};

struct AttnDims {
    uint32_t n_q_heads = 0, n_kv_heads = 0, head_dim = 0;
    // Latent attention: the query and KV sides are produced through a low-rank bottleneck.
    uint32_t q_lora = 0, kv_lora = 0, qk_nope = 0, qk_rope = 0, v_head_dim = 0;
    // Compressed-token attention: one latent per `compress_ratio` tokens. 0 = no compression.
    uint32_t compress_ratio = 0;
    // Output side: `o_groups` output groups (each its own projection) and the learned tables a block carries.
    uint32_t o_groups = 0;
    // Grouped low-rank output: group g projects only its own `n_q_heads / o_groups` heads through a rank-`o_lora_rank`
    // bottleneck (block-diagonal first projection, o_groups blocks), one shared projection then maps
    // o_groups * o_lora_rank -> d_model. 0 = no bottleneck (a plain `o_groups`-grouped projection).
    uint32_t o_lora_rank = 0;
    // Raw KV ring every layer keeps next to (or instead of) its compressed cache: one row per token, slot = pos % window.
    uint32_t sliding_window = 0;
    // Rotary base of the compressed-KV layers (a latent stands for `compress_ratio` tokens). 0 = same base as the rest.
    double compress_rope_theta = 0.0;
    // Two-level index selection: this layer scores blocks of `candidate_block_size` compressed positions and keeps the best
    // `candidate_topk_blocks`; later indexers score only inside those blocks. candidate_source_layer_id < 0 = off.
    int32_t candidate_source_layer_id = -1;
    uint32_t candidate_topk_blocks = 0, candidate_block_size = 0;
    // Sparse selection over the cache (an indexer): heads, head width and the number of entries kept.
    uint32_t n_index_heads = 0, index_head_dim = 0, index_topk = 0;
};
struct GdnDims { uint32_t n_k_groups = 0, n_v_heads = 0, head_k_dim = 0, head_v_dim = 0, conv_kernel = 0; };
struct MoeDims {
    uint32_t n_experts = 0, top_k = 0, expert_ff = 0, shared_ff = 0;  // shared_ff == 0: no shared expert
    ExpertShard shard = ExpertShard::SplitFf;
    // Latent bottleneck: the bank reads and writes a latent of this width through one shared down projection
    // and one shared up projection. 0 = experts act directly on the residual stream.
    uint32_t latent = 0;
    // Grouped routing: experts are partitioned into `n_groups` and only `group_topk` groups may contribute.
    uint32_t n_groups = 0, group_topk = 0;
};

// Hyper-connections: `streams` residual streams carried through every block and mixed by a learned mapping
// (normalised over the streams). streams == 0 = a single residual stream, i.e. no such op.
struct HcDims { uint32_t streams = 0, iters = 0; };

struct ModelDesc {
    std::string arch;
    uint32_t d_model = 0, vocab = 0, dense_ff = 0;
    AttnDims attn;
    GdnDims gdn;
    MoeDims moe;
    std::vector<MixerKind> mixer;  // one entry per layer
    std::vector<FfnKind> ffn;      // one entry per layer
    // Optional per-layer query-head counts (empty = attn.n_q_heads on every layer). Models such as HY4-Flash
    // alternate 32- and 64-head layers; attn.n_q_heads then holds the largest. The step planner still sizes
    // every layer from attn; this vector is what a per-layer planner will read.
    std::vector<uint32_t> attn_q_heads;
    // Per-layer latent-attention geometry, when blocks disagree (a hybrid stack). Empty = attn applies to all.
    std::vector<uint32_t> attn_kv_lora, attn_compress_ratio;
    // Cross-layer sharing. attn_kv_source_layer_id[L] is the layer whose compressed-KV cache layer L reads: L itself when L owns
    // a cache (a "source"), an earlier source otherwise, -1 when L keeps no compressed KV. A consumer allocates nothing and
    // reads at its source's `compress_ratio`. attn_index_source_layer_id is the same for the published index list.
    // Empty = every compressed layer owns its cache and runs its own indexer (no sharing).
    std::vector<int32_t> attn_kv_source_layer_id, attn_index_source_layer_id;
    HcDims hc;
    std::vector<uint8_t> hc_mask;  // one per layer: non-zero when the block carries hyper-connections
    // Output head split into independently normalised parts (>0). 0 = one plain vocab projection.
    uint32_t multimax_parts = 0;
    quant::NativeFormat fmt_dense = quant::NativeFormat::VJ_Q4_DOT8;
    quant::NativeFormat fmt_expert = quant::NativeFormat::VJ_IQ_PACKED;
    quant::NativeFormat fmt_head = quant::NativeFormat::VJ_Q8_DP4A;
    uint32_t n_layers() const { return static_cast<uint32_t>(mixer.size()); }
};

// ---- cross-layer KV sharing helpers (header-only, pure data) -------------------------------------------------------------
// Resolve "source layer" lists (config kv_source_layer_ids / index_source_layer_ids) into one source per layer. A layer with
// ratio 0 has none (-1); otherwise it reads the nearest source at or before it. A source must itself be compressed, and with
// `equal_ratio` every consumer must share its source's ratio (cache rows are indexed in units of that ratio).
inline bool assign_shared_sources(const std::vector<int64_t>& sources, const std::vector<uint32_t>& ratio,
                                  std::vector<int32_t>& out, bool equal_ratio, std::string* err) {
    out.assign(ratio.size(), -1);
    int32_t cur = -1;
    for (size_t L = 0; L < ratio.size(); ++L) {
        for (int64_t s : sources) {
            if (s != static_cast<int64_t>(L)) continue;
            if (!ratio[L]) { if (err) *err = "source layer " + std::to_string(L) + " has compress_ratio 0"; return false; }
            cur = static_cast<int32_t>(L);
        }
        if (!ratio[L]) continue;
        if (cur < 0) { if (err) *err = "layer " + std::to_string(L) + " is compressed but no source layer precedes it"; return false; }
        if (equal_ratio && ratio[static_cast<size_t>(cur)] != ratio[L]) {
            if (err) *err = "layer " + std::to_string(L) + " and its source " + std::to_string(cur) + " disagree on compress_ratio";
            return false;
        }
        out[L] = cur;
    }
    for (int64_t s : sources)
        if (s < 0 || static_cast<size_t>(s) >= ratio.size()) {
            if (err) *err = "source layer id " + std::to_string(s) + " is outside the layer range";
            return false;
        }
    return true;
}
inline int32_t kv_source_of(const ModelDesc& m, uint32_t L) {  // -1: no compressed KV
    if (!m.attn_kv_source_layer_id.empty()) return L < m.attn_kv_source_layer_id.size() ? m.attn_kv_source_layer_id[L] : -1;
    return (L < m.attn_compress_ratio.size() ? m.attn_compress_ratio[L] : m.attn.compress_ratio) ? static_cast<int32_t>(L) : -1;
}
inline bool owns_kv_cache(const ModelDesc& m, uint32_t L) { return kv_source_of(m, L) == static_cast<int32_t>(L); }

// Split `groups` output groups over ranks in proportion to `bw` (largest remainder, ties to the lower rank). Groups are the
// indivisible unit of the block-diagonal first output projection, so 8 groups over 3 equal ranks is 3/3/2.
inline std::vector<uint32_t> split_o_groups(uint32_t groups, const std::vector<double>& bw) {
    std::vector<uint32_t> n(bw.size(), 0);
    double total = 0;
    for (double b : bw) total += b;
    if (bw.empty() || total <= 0) return n;
    std::vector<double> rem(bw.size());
    uint32_t used = 0;
    for (size_t g = 0; g < bw.size(); ++g) {
        const double ideal = groups * bw[g] / total;
        n[g] = static_cast<uint32_t>(ideal);
        rem[g] = ideal - n[g];
        used += n[g];
    }
    for (; used < groups; ++used) {
        size_t best = 0;
        for (size_t g = 1; g < bw.size(); ++g)
            if (rem[g] > rem[best] + 1e-12) best = g;
        ++n[best];
        rem[best] = -1.0;
    }
    return n;
}

// Checks the sharing / grouped-output fields of a descriptor. Returns false and sets err on the first violation.
inline bool validate_kv_share(const ModelDesc& m, std::string* err) {
    auto fail = [&](const std::string& why) { if (err) *err = why; return false; };
    const uint32_t n = m.n_layers();
    const auto& a = m.attn;
    if (a.o_lora_rank && !a.o_groups) return fail("o_lora_rank needs o_groups");
    if (a.o_groups && a.n_q_heads && a.n_q_heads % a.o_groups) return fail("n_q_heads must be a multiple of o_groups");
    if (a.candidate_source_layer_id >= 0) {
        if (static_cast<uint32_t>(a.candidate_source_layer_id) >= n) return fail("candidate_source_layer_id is outside the layer range");
        if (!a.candidate_topk_blocks || !a.candidate_block_size) return fail("candidate selection needs candidate_topk_blocks and candidate_block_size");
    }
    if (!m.attn_kv_source_layer_id.empty()) {
        if (m.attn_kv_source_layer_id.size() != n) return fail("attn_kv_source_layer_id needs one entry per layer");
        for (uint32_t L = 0; L < n; ++L) {
            const int32_t s = m.attn_kv_source_layer_id[L];
            const uint32_t r = L < m.attn_compress_ratio.size() ? m.attn_compress_ratio[L] : a.compress_ratio;
            if (s < 0) { if (r) return fail("layer " + std::to_string(L) + " is compressed but has no kv source"); continue; }
            if (!r) return fail("layer " + std::to_string(L) + " has a kv source but compress_ratio 0");
            if (static_cast<uint32_t>(s) > L) return fail("layer " + std::to_string(L) + " reads a cache that a later layer writes");
            if (m.attn_kv_source_layer_id[static_cast<size_t>(s)] != s) return fail("kv source " + std::to_string(s) + " does not own its cache");
            const uint32_t rs = static_cast<size_t>(s) < m.attn_compress_ratio.size() ? m.attn_compress_ratio[static_cast<size_t>(s)] : a.compress_ratio;
            if (rs != r) return fail("layer " + std::to_string(L) + " and its kv source disagree on compress_ratio");
        }
    }
    if (!m.attn_index_source_layer_id.empty() && m.attn_index_source_layer_id.size() != n)
        return fail("attn_index_source_layer_id needs one entry per layer");
    return true;
}

struct TpDesc {
    std::vector<double> bw_gbs;   // one per GPU (sustained HBM GB/s): drives proportional sharding
    std::vector<uint32_t> n_cu;   // one per GPU: drives split-K / split-KV
    uint32_t n_gpus() const { return static_cast<uint32_t>(bw_gbs.size()); }
};

struct StepDesc {
    uint32_t m = 1;               // tokens in this step
    bool prefill = false;         // prefill uses GEMM / FlashPrefill / chunked GDN kinds
    uint32_t ctx_tokens = 4096;   // KV length seen by attention in this step
};

// AllReduce aux values.
constexpr uint32_t kArSumHidden = 0;   // sum partial hidden states (row-parallel output)
constexpr uint32_t kArFlashMerge = 1;  // merge split-sequence attention partials (max / sum-exp / weighted out)

struct PlannedOp {
    OpDesc op;
    bool barrier = true;  // wait for the previous op on the same GPU queue before starting
};

struct StepPlan {
    uint32_t n_gpus = 0;
    std::vector<PlannedOp> ops;  // global order; AllReduce has gpu = participating-rank bitmask
    OpGraph graph() const;
    uint32_t count(OpKind k) const;
    std::vector<PlannedOp> ops_for_gpu(uint32_t g) const;  // ops executed by rank g, AllReduce included
};

bool validate_model_desc(const ModelDesc& m, std::string* err);
bool validate_tp_desc(const TpDesc& tp, std::string* err);
// Returns false (and sets err) on an invalid descriptor; never asserts.
bool build_step_plan(const ModelDesc& m, const TpDesc& tp, const StepDesc& s, StepPlan& out, std::string* err);

// GEMV/GEMM kind for a native format (prefill steps always use GemmPrefill).
OpKind projection_kind(quant::NativeFormat f, bool prefill);
bool is_projection(OpKind k);

} // namespace vegajet::ops
