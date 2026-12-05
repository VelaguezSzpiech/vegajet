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

enum class Mixer : uint8_t { Gdn = 0, Gqa = 1, Swa = 2, Mla = 3 };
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
    uint32_t ngram_lookups = 0;  // hash lookups per token into the n-gram table (heads_per_ngram x (ngram - 1))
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
    std::vector<uint32_t> table_layers;  // layers that read the n-gram table (PLE / Engram injection)
    EngramHash engram;                   // HY4 Engram hash parameters (empty for PLE-form tables)
    std::vector<TensorSpec> tensors;
    std::vector<TableSpec> tables;
    std::vector<std::string> notes;
    uint32_t count(Mixer m) const;
    uint32_t count(Ffn f) const;
};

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
    std::vector<std::string> problems;  // first 32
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
