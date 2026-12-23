// SPDX-License-Identifier: AGPL-3.0-only
// Declarative model blueprints: GGUF metadata -> per-layer structure (mixer / FFN kind), the full expected tensor
// map with shapes, offloadable embedding tables, and a lowering to HEAD's ops::ModelDesc for the step planner.
//
//   qwen3.8-flash-next   qwen3next (llama.cpp): hybrid gated-delta-net + gated GQA, routed MoE + shared expert,
//                        optional per-layer embeddings (PLE)
//   qwen4exp             Qwen3.8-Flash-Next as its real GGUF stores it: GDN + gated GQA with a QSA indexer,
//                        4-stream hyper-connections, MoE + shared expert, an n-gram hash table (ple.*)
//   hy4-flash            hy_v4_flash, HY4-Flash as its real GGUF stores it: absorbed MLA with q-LoRA and per-head
//                        attn_k_b / attn_v_b, per-layer head counts, sliding-window layers, kpool indexer, 4-stream
//                        hyper-connections, leading dense blocks, LatentMoE (ffn_routed_down/up), Engram table
//   qwen3.8-27b          dense GQA with QK norm
//   qwen3-moe            qwen3moe (llama.cpp): GQA + routed MoE
//   flint                flint (core/flint_blueprint.cpp): gated GQA with per-head QK norm and attention sinks,
//                        leading dense blocks, routed MoE, sliding-window layers and a per-layer RoPE gate
//   ling3                bailingmoe3 (Ling-3.2): hybrid Kimi delta attention (KDA) + absorbed MLA with a per-head
//                        sigmoid gate (the layer kind from attention.head_count_kv: 0 = KDA), leading dense blocks,
//                        sigmoid router with exp_probs_b and group-limited selection, one shared expert, per-layer
//                        post-SiLU clamps, one nextn (MTP) block
//   deepseek / dflash    refused by name: no base DeepSeek GGUF has confirmed a layout; a dflash file is a draft
//                        (describe_draft), and a table-only shard is read by describe_table_shard
//
// Rules (same as agent/MODEL_TEMPLATE): no model dimension is hard-coded; every number comes from GGUF keys, and a
// structural key the blueprint needs is an error when missing (no guessing). qwen4exp and hy_v4_flash were written
// from, and are validated against, the headers of the real files (tests/test_real_gguf_headers with VJ_REAL_GGUF_*
// set; tests/fixtures/gguf_headers for CI).
#pragma once

#include "core/async_table_prefetch.hpp"
#include "core/gguf_reader.hpp"
#include "ops/layer_plan.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::blueprint {

// Kda: Kimi delta attention; its state geometry is the GDN one (Dims::gdn_* hold it, nk = nv heads, dk = dv).
enum class Mixer : uint8_t { Gdn = 0, Gqa = 1, Swa = 2, Mla = 3, Kda = 4 };
enum class Ffn : uint8_t { Dense = 0, Moe = 1, LatentMoe = 2 };
const char* mixer_name(Mixer m);
const char* ffn_name(Ffn f);

struct Dims {
    uint32_t d_model = 0, vocab = 0, n_layers = 0, nextn_layers = 0;
    uint32_t n_q_heads = 0, n_kv_heads = 0, head_dim = 0;         // full / gated GQA (n_q_heads = largest layer)
    uint32_t swa_window = 0, swa_kv_heads = 0, swa_head_dim = 0;  // sliding-window layers
    uint32_t q_lora = 0, kv_lora = 0, qk_rope = 0, qk_nope = 0, v_head_dim = 0;  // MLA
    uint32_t gdn_k_groups = 0, gdn_v_heads = 0, gdn_k_dim = 0, gdn_v_dim = 0, conv_kernel = 0;
    uint32_t dense_ff = 0, n_experts = 0, top_k = 0, expert_ff = 0, shared_ff = 0, latent = 0, leading_dense = 0;
    uint32_t ple_dim = 0;
    uint64_t engram_rows = 0;
    uint32_t engram_dim = 0, engram_ngram = 0;
    uint32_t hc_streams = 0, hc_rank = 0;                    // N-stream hyper-connections (0 = plain residual)
    uint32_t idx_heads = 0, idx_dim = 0, idx_top_k = 0, idx_kpool = 0;  // sparse attention indexer (QSA / DSA)
    uint32_t idx_kpool_tail = 0;  // HY4: the token's own (partial) pool is always kept and does not take a top-k pick
    uint32_t expert_gating = 1, expert_norm = 0;  // router: 1 softmax, 2 sigmoid; renormalize the chosen weights
    float expert_scale = 0.0f;                    // expert_weights_scale (0 / 1 = none)
    // group-limited routing (expert_group_count / expert_group_used_count): 0 / 1 = every expert eligible
    uint32_t expert_groups = 0, expert_groups_used = 0;
    // KDA safe gate g = kda_gate_lower_bound * sigmoid(ssm_a * (f + dt_bias)) (kda.gate_lower_bound, < 0 when set)
    float kda_gate_lower_bound = 0.0f;
    uint32_t ngram_lookups = 0;  // hash lookups per token into the n-gram table (heads_per_ngram x (ngram - 1))
    // RoPE, llama.cpp's own keys and defaults (llama-model.cpp hparams / llama-context.cpp):
    //   <arch>.rope.freq_base                        (default 10000)
    //   <arch>.rope.dimension_count                  (0 = every head dim rotates; less = partial rotary)
    //   <arch>.rope.scaling.type                     ("" = none, "linear", "yarn")
    //   <arch>.rope.scaling.factor                   (the angle table is divided by it)
    //   <arch>.rope.scaling.original_context_length  (0 = the train context, which the blueprint does not carry)
    //   <arch>.rope.scaling.attn_factor              (default 1)
    //   <arch>.rope.scaling.yarn_{ext_factor,attn_factor,beta_fast,beta_slow} (defaults -1 / 1 / 32 / 1)
    // A negative yarn_ext_factor means "not set": llama.cpp resolves it to 1 for yarn and 0 otherwise. The two
    // attn factors are different keys: rope.scaling.attn_factor always scales the cos/sin table, while
    // yarn_attn_factor only survives when the YaRN extrapolation mix is off (llama-context.cpp replaces it with
    // get_mscale when the mix is on).
    // <arch>.attention.layer_norm_rms_epsilon (llama.cpp f_norm_rms_eps); feeds every RMS / L2 norm descriptor.
    float rms_eps = 1e-6f;
    // Rotary pairs adjacent on disk (llama.cpp LLAMA_ROPE_TYPE_NORM: the arch's rope type) instead of split-half (NEOX).
    bool rope_interleaved = false;
    // Second RoPE base for the sliding-window layers (<arch>.rope.freq_base_swa; 0 = the same as rope_base).
    float rope_base_swa = 0.0f;
    float rope_base = 10000.0f;
    uint32_t rope_dims = 0;
    std::string rope_scaling_type;
    float rope_scale = 1.0f;
    uint32_t rope_orig_ctx = 0;
    float rope_attn_factor = 1.0f;
    float yarn_beta_fast = 32.0f, yarn_beta_slow = 1.0f;
    float yarn_ext_factor = -1.0f, yarn_attn_factor = 1.0f;
};

// HY4 Engram n-gram hash (llama.cpp hy-v4-flash.cpp engram_hash): per injecting layer e and lookup column col,
// row = (xor-rolling sum of token_map[tok] * mult[e][o]) % primes[e][col] + offsets[e][col]; the history is padded
// with token_map[pad_id]; a token outside token_map is dead (its lookups are invalid).
struct EngramHash {
    std::vector<uint64_t> mult;      // [n_layers_e * ngram]
    std::vector<uint32_t> offsets;   // [n_layers_e * lookups]
    std::vector<uint32_t> primes;    // [n_layers_e * lookups]
    std::vector<int32_t> token_map;  // token id -> compressed id
    uint32_t pad_id = 0;
    bool present() const { return !token_map.empty(); }
};

struct TensorSpec {
    std::string name;
    std::vector<std::vector<uint64_t>> shapes;  // accepted shapes (ne order); 0 = any extent
    bool required = true;
};

struct TableSpec {
    std::string tensor;
    uint64_t rows = 0;
    uint32_t row_elems = 0;
    std::string purpose;  // "ple" (row = token id) or "engram" (row = n-gram bucket)
};

struct Description {
    std::string blueprint;
    std::string arch;
    std::string tokenizer_pre;  // tokenizer.ggml.pre as stored ("" when absent)
    Dims dims;
    std::vector<Mixer> mixer;  // one per main layer (MTP / nextn layers excluded)
    std::vector<Ffn> ffn;
    std::vector<uint32_t> q_heads;     // per layer; empty = dims.n_q_heads everywhere
    std::vector<bool> sliding;         // per layer: attention restricted to dims.swa_window (empty = none)
    std::vector<bool> sparse_indexer;  // per layer: a QSA / DSA top-k indexer selects the keys (empty = none)
    std::vector<uint8_t> no_rope;      // per layer: 1 = the layer's attention skips RoPE (empty = every layer rotates)
    std::vector<uint32_t> table_layers;  // layers that read the n-gram table (PLE / Engram injection)
    // per layer: the routed-expert SwiGLU clamp (<arch>.swiglu_clamp_exp, ggml_swiglu_clamp); empty / 0 = none
    std::vector<float> swiglu_clamp_exp;
    // per layer: the shared-expert / dense-FFN clamp (<arch>.swiglu_clamp_shexp); empty / 0 = none. Which clamp form
    // applies (pre- or post-SiLU) is the lowering's business: llama.cpp picks it by architecture.
    std::vector<float> swiglu_clamp_shexp;
    EngramHash engram;                   // HY4 Engram hash parameters (empty for PLE-form tables)
    std::vector<TensorSpec> tensors;
    std::vector<TableSpec> tables;
    std::vector<std::string> notes;
    uint32_t count(Mixer m) const;
    uint32_t count(Ffn f) const;
};

// Mixer kind of an MTP / nextn block, which is not a stack entry: `Description::mixer` holds one entry per main
// layer only, so a block at index `layer` usually has no entry of its own (a blueprint that does map it may carry
// one). The block's own attention tensors are the authority -- an MLA head stores the low-rank KV pair
// (attn_kv_a_mqa) and a GQA head stores fused q/k/v (attn_q + attn_k) -- and the stack decides only when neither
// settles it (a GDN / recurrent head). Deriving the kind instead of assuming Gqa is what keeps an MLA nextn head
// lowerable: a GQA plan binds attn_q / attn_k / attn_v roles an MLA block does not store, and every one of them
// then fails to resolve.
inline Mixer mtp_mixer_for(const std::vector<Mixer>& mixer, uint32_t layer, bool block_has_kv_a_mqa,
                           bool block_has_q, bool block_has_k) {
    if (block_has_kv_a_mqa) return Mixer::Mla;
    if (block_has_q && block_has_k) return Mixer::Gqa;
    if (!mixer.empty()) return mixer[layer < mixer.size() ? layer : mixer.size() - 1];
    return Mixer::Gqa;
}

// A companion draft model (DFlash-style block drafter conditioned on target hidden states). Never run on its
// own; describe_draft() extracts what the speculative cascade needs to wire it to its target.
struct DraftDesc {
    std::string arch;
    uint32_t n_layers = 0, d_model = 0, n_experts = 0, top_k = 0, expert_ff = 0, block_size = 0;
    std::vector<uint32_t> target_layers;  // target layers whose hidden states condition the drafter
    bool confidence_head = false;
    uint32_t expert_type = 0;     // GGML type of the routed experts (one type for the whole set)
    uint64_t expert_bytes = 0;    // stored size of every routed expert tensor, summed
    uint64_t total_bytes = 0;     // stored size of every tensor in the file
};

// A file that carries only host-resident n-gram tables (an Engram / PLE shard of a larger split set).
struct HostTableShard {
    std::string tensor, source;
    uint64_t rows = 0, bytes = 0;
    uint32_t row_elems = 0, type = 0, split_no = 0, split_count = 1;
};

struct TensorCheck {
    uint32_t checked = 0, present = 0, missing_required = 0, missing_optional = 0, bad_shape = 0, unexpected = 0;
    std::vector<std::string> problems;  // bounded examples from each failure category (at most 32 total)
    bool ok() const { return missing_required == 0 && bad_shape == 0; }
};

struct Blueprint {
    const char* name;
    std::vector<std::string> archs;
    bool (*describe)(const GgufFile& f, Description& out, std::string* err);
};

const std::vector<Blueprint>& blueprints();
const Blueprint* find_by_name(const std::string& name);
const Blueprint* find_for(const GgufFile& f);  // by general.architecture

// bp == nullptr: pick by general.architecture.
bool describe(const GgufFile& f, Description& out, std::string* err, const Blueprint* bp = nullptr);
// RoPE metadata every blueprint shares: Dims::rope_* / yarn_* from llama.cpp's <arch>.rope.* keys (defaults when a
// key is absent) and Description::no_rope from <arch>.attention.rope_pattern (empty when absent). A rope_pattern
// that is shorter than block_count is ignored here; blueprints that need it validated read it themselves.
void read_rope(const GgufFile& f, Description& d);
TensorCheck check_tensors(const GgufFile& f, const Description& d);
// HEAD's ModelDesc has one attention geometry and no SWA / MLA / latent-MoE kinds; the lowering keeps what the
// planner can use and lists every approximation in `notes` (lossless = notes empty).
bool lower(const Description& d, ops::ModelDesc& out, std::vector<std::string>& notes, std::string* err);
// Row-prefetch descriptor for a 2D GGUF table tensor (F16 or Q4_0) of an open file descriptor.
bool table_desc(const GgufFile& f, const TableSpec& t, int fd, prefetch::TableDesc& out, std::string* err);

// Draft models and table-only shards are not runnable models: describe() refuses them, these read them.
bool describe_draft(const GgufFile& f, DraftDesc& out, std::string* err);
bool describe_table_shard(const GgufFile& f, HostTableShard& out, std::string* err);

} // namespace vegajet::blueprint
