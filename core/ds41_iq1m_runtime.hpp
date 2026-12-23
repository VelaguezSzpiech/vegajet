// SPDX-License-Identifier: AGPL-3.0-only
// Complete TP3 runtime for DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M over vegajet::ram::Tier.
//
// Features:
//   * Streams all weights directly from GGUF shards (zero repacked 100 GiB disk copy).
//   * Calls the RAM tier strictly through vegajet::ram::Tier& (works with both the Blocking
//     ram::Cache stand-in and Astra's async SDMA Links/Registered backend).
//   * Overlaps cold SDMA fetches (submitted immediately after router top-6) behind Q5_K shared
//     expert and resident routed-expert compute, then waits + runs cold experts (add_to_out=1),
//     and guarantees release() of every fetched lease (including waited errors) via RAII guard.
//   * Supports raw M=1 decode, M=2..6 batched decode/verify, chunked prefill up to 1,048,576
//     tokens, router count recording (ram::Routes), CPU-RAM embedding lookup, and implements
//     IEngine so vegajet::serve::make_engine_generate_fn() exposes it on the HTTP server directly.
#pragma once

#include "core/ds41_iq1m_loader.hpp"
#include "core/ds41_iq1m_csa.hpp"
#include "ops/kernels/vj_ds41_iq1m_prepare.hpp"
#include "core/ds41_iq1m_plan.hpp"
#include "core/engine_factory.hpp"
#include "core/engine_interface.hpp"
#include "core/offload/ram_routes.hpp"
#include "core/offload/ram_tier.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace vegajet::ds41_iq1m {

// Callback invoked before ANY write to compressed KV / indexer planes (including restores/prefill).
// Must return true only if all lent KV-tail slots covering [0, end_tokens) have been reclaimed.
using ReserveContextFn = std::function<bool(size_t end_tokens)>;

// Callback supplying per-token Engram features [n_cols * head_dim] (6144 FP32 values for DS4.1-1214)
// for a given Engram layer (layers 1 & 14). Wraps vmds41::EngramHost in production or synthetic tables in tests.
using EngramProviderFn = std::function<bool(uint32_t layer, int32_t token_id, uint32_t pos,
                                            std::vector<float>& out_features, std::string* err)>;

// Pre-uploaded dense tensor descriptor for zero-reload adoption from Astra's RamEngine/RamImage.
struct AdoptedDenseTensor {
    uint32_t ggml_type = 0;
    uint64_t handle[kTpWorld] = {0, 0, 0};     // device VA or host ptr per rank (0 if unused/CpuRam)
    uint32_t slice_off[kTpWorld] = {0, 0, 0};  // row / col / group offset per rank
    uint32_t slice_len[kTpWorld] = {0, 0, 0};  // row / col / group count per rank
    std::vector<float> host_f32;               // optional host copy for small F32 norms/biases/HC/sinks
};

// Complete preloaded model image for adopt_preloaded() — adopts all GPU handles, CPU embedding,
// placement mask, and KV reserve hook without re-uploading a single dense or expert weight.
struct AdoptedImage {
    Ds41Iq1mPlan plan;
    uint32_t embd_type = 0;
    std::vector<uint8_t> cpu_embedding;
    std::unordered_map<std::string, AdoptedDenseTensor> dense;
    ReserveContextFn reserve_context;
};

// One per-rank dense GEMV operation for parallel 3-GPU dispatch (supports grouped n_groups >= 1).
struct Tp3DenseOp {
    uint32_t rank = 0;
    uint32_t ggml_type = 0;
    uint64_t w_handle = 0;
    uint32_t rows = 0;      // rows per group
    uint32_t cols = 0;      // cols per group
    uint32_t n_groups = 1;  // 1 for ungrouped; 2 or 3 for grouped attn_output_a
    uint32_t m_tokens = 1;
    const float* x_in = nullptr;
    float* y_out = nullptr;
    bool index_pair = false; // independent Q_B and head weights, both on rank zero
};

// Pluggable per-rank compute backend (CPU TP3 reference for offline/CI verification, or 3x MI50 KFD).
struct HcWeights { uint64_t fn=0,scale=0,base=0,norm=0; };
// M1 rank-zero fanout from the attention HC normalized row. Outputs
// are contiguous in dispatch order; no compressor state is written here.
struct HcInputs {
    uint64_t weights[4]{}; // Q_A, KV (Q8_0), optional compressor value and gate (BF16)
    float data[2816];
    // Only at non-index, non-compressor sites. Without shadow the compact
    // result replaces both the raw projections and the HC normalized row.
    struct Preparation {
        uint64_t qa_weight,kv_weight;
        bool shadow;
        float cs[64];
        vjiqprep::Packed result;
    };
    Preparation* prep=nullptr;
    bool may_skip_y=false; // no reference, compressor or index projection reads it
    static constexpr unsigned offset(unsigned j) { return j ? 1280+512*(j-1) : 0; }
    unsigned count() const { return weights[3]?4:weights[2]?3:2; }
    bool contiguous_qa_kv() const {
        constexpr uint64_t bytes=1280ull*(5120/32)*34;
        return weights[0] && weights[1]>weights[0] && weights[1]-weights[0]==bytes;
    }
    bool valid() const {
        return weights[0] && weights[1] && (!weights[3] || weights[2]);
    }
};
// One pre -> producer -> next pre edge. The current pre consumes the
// previous edge before reusing mail. Shadow retains both host partials and
// an equal-input residual check. Retire restores host ownership at a break.
struct PostFlow {
    bool attention=false,consume=false,push=false,shadow=false;
    float* retire=nullptr;
    bool direct() const { return push && !shadow; }
};
struct HcSite {
    HcWeights weights;
    const float *stream,*carry;
    uint32_t iters;
    float hc_eps,norm_eps;
    float *pre,*post,*comb,*y;
    // Optional M1 continuation: BF16 [384,5120] on this site's normalized row.
    uint64_t router=0;
    float* logits=nullptr;
    HcInputs* inputs=nullptr;
    PostFlow flow{};
    // Optional CPU mirrors for lazy replica placement, borrowed for hc_pre only.
    const float *host_fn=nullptr,*host_scale=nullptr,*host_base=nullptr;
};

class ComputeBackend {
public:
    virtual ~ComputeBackend() = default;
    enum class CsaMode { host, check, device };
    virtual CsaMode csa_mode() const { return CsaMode::host; }
    virtual CsaMode chain_mode() const { return CsaMode::host; }
    virtual bool attention(const CsaFrame&) { return false; }
    virtual CsaMode hc_mode() const { return CsaMode::host; }
    virtual bool peer_post() const { return false; }
    virtual bool input_chain() const { return false; }
    virtual bool prepare_window() const { return false; }
    virtual bool ffn_chain() const { return false; }
    virtual bool hc_pre(const HcSite&) { return false; }
    virtual CsaMode index_mode() const { return CsaMode::host; }
    virtual void reset_index() {}
    virtual bool publish_keys(unsigned,unsigned,unsigned,const uint8_t*) { return false; }
    virtual bool select_keys(unsigned,unsigned,const float*,const float*,int32_t*) { return false; }

    // Upload a dense slice to rank `rank` and return an opaque rank-local handle (device VA or host ptr).
    virtual uint64_t upload_dense(uint32_t rank, const void* src, size_t bytes) = 0;

    // Upload a resident expert blob (3/3/3) to rank `rank` and return a pointer registerable in ram::Tier.
    virtual void* upload_resident_expert(uint32_t rank, const void* src, size_t bytes) = 0;

    // Allocate pinned host storage for a cold expert shard (4/2/3 or 3/2/4) registerable in ram::Tier.
    virtual void* alloc_cold_host(size_t bytes) = 0;

    // Execute one layer's FFN routed experts for one rank (M=1 or M=2..6) on already-waited leases.
    // `slots` / `tasks` contain rank-local addresses from `lease.data`.
    // When `add_to_out == true`, accumulates into `y_out` (for overlapped resident -> cold split).
    virtual bool run_routed_m1(uint32_t rank, uint32_t layer,
                               const LayerPlan& lp,
                               const float* x_in,
                               const std::vector<ds41_iq1m_abi::IqSlotDesc>& slots,
                               bool add_to_out,
                               float* y_out) = 0;

    virtual bool run_routed_batch(uint32_t rank, uint32_t layer,
                                  const LayerPlan& lp,
                                  uint32_t m_tokens,
                                  const float* x_in,        // [m_tokens][hidden]
                                  const std::vector<ds41_iq1m_abi::IqBatchTask>& tasks,
                                  bool add_to_out,
                                  float* y_out) = 0;        // [m_tokens][hidden]

    // Execute dense Q5_K / Q8_0 / BF16 projection on rank `rank` for M tokens.
    virtual bool run_dense_gemv(uint32_t rank, uint32_t ggml_type,
                                uint64_t w_handle, uint32_t rows, uint32_t cols,
                                uint32_t m_tokens, const float* x_in,
                                bool add_to_out, float* y_out) = 0;

    // Parallel 3-GPU dense GEMV (with native grouped n_groups support for attn_output_a).
    // Default implementation executes each op/group sequentially via run_dense_gemv().
    virtual bool run_dense_tp3_parallel(const Tp3DenseOp* ops, uint32_t n_ops) {
        for (uint32_t i = 0; i < n_ops; ++i) {
            const Tp3DenseOp& op = ops[i];
            const uint32_t ng = op.n_groups ? op.n_groups : 1u;
            const uint64_t grp_w_bytes = uint64_t(op.rows) * ggml_row_bytes(op.ggml_type, op.cols);
            for (uint32_t g = 0; g < ng; ++g) {
                if (!run_dense_gemv(op.rank, op.ggml_type, op.w_handle + g * grp_w_bytes,
                                    op.rows, op.cols, op.m_tokens,
                                    op.x_in + size_t(g) * op.cols, false,
                                    op.y_out + size_t(g) * op.rows))
                    return false;
            }
        }
        return true;
    }

    // Execute fused Q5_K shared expert (gate + up + clamped SwiGLU + down) on rank `rank`.
    virtual bool run_shared_expert(uint32_t rank,
                                   uint64_t gate_handle, uint64_t up_handle, uint64_t down_handle,
                                   uint32_t inter_slice, uint32_t hidden,
                                   float clamp, uint32_t m_tokens,
                                   const float* x_in, bool add_to_out, float* y_out) = 0;

    // Synchronize rank `rank` before releasing RAM-tier leases (guarantees all GPU readers retired).
    virtual bool sync_rank(uint32_t rank) = 0;

    // Optional parallel 3-GPU async FFN pipeline (zero intermediate host roundtrips, hardware AQL
    // barrier between shared+resident and cold phases, concurrent 3-link SDMA overlap).
    // Default implementation falls back to the synchronous methods for CPU / mock backends.
    virtual bool supports_async_ffn() const { return false; }
    // Consume this layer's HC activation instead of uploading it again on rank zero.
    virtual bool ffn_begin_hc() { return false; }
    virtual bool ffn_begin_async(uint32_t /*rank*/, uint32_t /*hidden*/, const float* /*x_in*/) { return false; }
    virtual bool ffn_enqueue_shared(uint32_t /*rank*/,
                                    uint64_t /*gate_handle*/, uint64_t /*up_handle*/, uint64_t /*down_handle*/,
                                    uint32_t /*inter_slice*/, uint32_t /*hidden*/, float /*clamp*/) { return false; }
    virtual bool ffn_enqueue_routed_m1(uint32_t /*rank*/, uint32_t /*layer*/, const LayerPlan& /*lp*/,
                                       const std::vector<ds41_iq1m_abi::IqSlotDesc>& /*slots*/,
                                       bool /*add_to_out*/, bool /*is_cold_phase*/) { return false; }
    virtual bool ffn_enqueue_download(uint32_t /*rank*/, uint32_t /*hidden*/) { return false; }
    virtual bool ffn_submit_async(uint32_t /*rank*/) { return false; }
    virtual bool ffn_wait_read(uint32_t /*rank*/, uint32_t /*hidden*/, float* /*y_out*/) { return false; }
};

// Bit-exact CPU TP3 compute backend (zero GPU access; executes full 3-rank sharded math on CPU
// using exact ggml decoders + Q8_32 DP4A / FP32 verification modes).
class CpuTp3Backend final : public ComputeBackend {
public:
    explicit CpuTp3Backend(bool exact_fp32_act = false) : exact_fp32_act_(exact_fp32_act) {}
    ~CpuTp3Backend() override = default;

    uint64_t upload_dense(uint32_t rank, const void* src, size_t bytes) override;
    void* upload_resident_expert(uint32_t rank, const void* src, size_t bytes) override;
    void* alloc_cold_host(size_t bytes) override;

    bool run_routed_m1(uint32_t rank, uint32_t layer, const LayerPlan& lp,
                       const float* x_in,
                       const std::vector<ds41_iq1m_abi::IqSlotDesc>& slots,
                       bool add_to_out, float* y_out) override;

    bool run_routed_batch(uint32_t rank, uint32_t layer, const LayerPlan& lp,
                          uint32_t m_tokens, const float* x_in,
                          const std::vector<ds41_iq1m_abi::IqBatchTask>& tasks,
                          bool add_to_out, float* y_out) override;

    bool run_dense_gemv(uint32_t rank, uint32_t ggml_type,
                        uint64_t w_handle, uint32_t rows, uint32_t cols,
                        uint32_t m_tokens, const float* x_in,
                        bool add_to_out, float* y_out) override;

    bool run_shared_expert(uint32_t rank,
                           uint64_t gate_handle, uint64_t up_handle, uint64_t down_handle,
                           uint32_t inter_slice, uint32_t hidden,
                           float clamp, uint32_t m_tokens,
                           const float* x_in, bool add_to_out, float* y_out) override;

    bool sync_rank(uint32_t rank) override { (void)rank; return true; }

private:
    bool exact_fp32_act_ = false;
    std::vector<std::vector<uint8_t>> arena_;
};

struct StepMetrics {
    uint64_t step = 0;
    uint32_t tokens = 0;
    uint64_t tier_requests_delta = 0;
    uint64_t tier_hits_delta = 0;
    uint64_t tier_copies_delta = 0;
    uint64_t tier_bytes_delta = 0;
    uint64_t tier_wait_ns_delta = 0;
    double   wall_ms = 0.0;
};

// Complete DS4.1 IQ1_M TP3 Engine implementing IEngine (for HTTP server & CLI) over vegajet::ram::Tier.
class Ds41Iq1mEngine final : public IEngine {
    friend struct PrefillEngine;
    friend struct RamRollback;
public:
    Ds41Iq1mEngine(ComputeBackend& backend, ram::Tier& tier);
    ~Ds41Iq1mEngine() override = default;

    // Streams all model weights from `shards` according to `plan` into VRAM (resident 3/3/3 + split dense),
    // CPU RAM (token_embd + cold 4/2/3 & 3/2/4 experts), and registers all expert blobs in `ram::Tier`.
    bool load(const GgufShardSet& shards, const Ds41Iq1mPlan& plan, std::string* err = nullptr);

    // Zero-reload adoption of an already-loaded RamEngine/RamImage (no dense or expert uploads, no Tier::add).
    // If `small_f32_shards` is non-null, tiny F32 vectors (norms, biases, sinks, HC, engram_gate) not populated in
    // `img.dense[name].host_f32` are read directly from it without touching any GPU memory.
    bool adopt_preloaded(AdoptedImage img, const GgufShardSet* small_f32_shards = nullptr, std::string* err = nullptr);

    // Install mandatory reserve_context(end_tokens) hook (e.g. RamEngine::reserve_context) before KV plane writes.
    void set_reserve_context(ReserveContextFn fn) { reserve_context_fn_ = std::move(fn); }

    // Install Engram feature provider (layers 1 & 14). Pass empty fn to disable.
    void set_engram_provider(EngramProviderFn fn) { engram_provider_fn_ = std::move(fn); }

    // Diagnostic inspection of compressed KV / indexer state (bit-exact 288 B / 68 B rows).
    uint32_t csa_compressed_count(uint32_t source_layer) const;
    const std::vector<int32_t>* csa_selected_indices(uint32_t layer) const;
    size_t max_reserved_context() const { return max_reserved_ctx_; }

    // Optional router trace file for ram_replay.py placement optimization.
    bool record_routes_to(const std::string& trace_path);
    bool save_route_counts(const std::string& counts_path);

    // Reset KV cache / sequence position for a new conversation.
    void reset_sequence();

    // Forward M=1 raw decode step at position `pos`, returning full vocab logits [vocab_size].
    bool forward_m1(int32_t token_id, uint32_t pos, std::vector<float>& logits,
                    StepMetrics* metrics = nullptr, std::string* err = nullptr);

    // Forward M=2..6 batched step (draft verify or prefill chunk), returning logits for the last token
    // (or all M tokens if `all_logits` is true: [M * vocab_size]).
    bool forward_batch(const int32_t* token_ids, uint32_t m_tokens, uint32_t pos0,
                       std::vector<float>& logits, bool all_logits = false,
                       StepMetrics* metrics = nullptr, std::string* err = nullptr);

    // Chunked prefill for arbitrarily long prompts up to max_context (1,048,576 tokens).
    bool prefill(const std::vector<int32_t>& prompt_tokens, std::vector<float>& last_logits,
                 StepMetrics* metrics = nullptr, std::string* err = nullptr);

    const Ds41Iq1mPlan& plan() const { return plan_; }
    ram::Stats tier_stats() const { return tier_.stats(); }
    uint32_t seq_pos() const { return seq_pos_; }

    // IEngine interface (direct HTTP server binding via make_engine_generate_fn!).
    ModelInfo model_info() const override;
    const BpeTokenizer& tokenizer() const override { return tok_; }
    std::string format_chat(const std::vector<ChatMessage>& messages) const override;
    void generate(const std::vector<int32_t>& prompt_tokens,
                  const GenerationParams& params,
                  const TokenCallback& on_token) override;

    // Install tokenizer loaded from GGUF or synthetic test vectors.
    BpeTokenizer& mutable_tokenizer() { return tok_; }

    // Builds the "deepseek41" GGUF serve::EngineProvider. In CPU mode (`spec.backend_name == "cpu"`),
    // creates an offline CpuTp3Backend + ram::Cache(Blocking) engine; pass `gpu_provider` for 3x MI50 KFD.
    static serve::EngineProvider make_serve_provider(serve::EngineProvider gpu_provider = nullptr);

    // Registers the "deepseek41" GGUF provider on `reg` (explicit call; never runs at static-init time
    // so EngineRegistry starts empty for CLI unit tests).
    static void register_serve_provider(serve::EngineRegistry& reg,
                                        serve::EngineProvider gpu_provider = nullptr) {
        reg.add("deepseek41", make_serve_provider(std::move(gpu_provider)));
    }

private:
    struct LayerHandles {
        // MoE FFN + Shared Expert + Router
        uint64_t shexp_gate[kTpWorld] = {0, 0, 0};
        uint64_t shexp_up[kTpWorld] = {0, 0, 0};
        uint64_t shexp_down[kTpWorld] = {0, 0, 0};
        uint64_t router_w = 0; // BF16 [hidden, n_experts] (replicated)
        std::vector<float> router_bias;
        std::vector<float> ffn_norm;
        uint32_t shexp_inter[kTpWorld] = {0, 0, 0};
        bool has_shexp = false;
        bool has_router = false;

        // 4-stream mHC Sinkhorn-Knopp (exact 1214 carried pre-mix schedule)
        HcWeights hc_a, hc_f;
        uint64_t qa_rms=0,kv_rms=0;
        std::vector<float> hc_attn_fn, hc_attn_scale, hc_attn_base;
        std::vector<float> hc_ffn_fn, hc_ffn_scale, hc_ffn_base;
        bool has_hc_attn = false;
        bool has_hc_ffn = false;

        // MLA Attention (TP3 GroupSplit323: 3/2/3 o-groups across ranks 0/1/2)
        std::vector<float> attn_norm, attn_q_a_norm, attn_kv_a_norm, attn_sinks;
        uint64_t attn_q_a = 0;                 // Q8_0 [q_lora_rank, hidden] (replicated)
        uint64_t attn_kv = 0;                  // Q8_0 [key_len, hidden] (replicated)
        uint64_t attn_q_b[kTpWorld] = {};      // Q5_K [g_r * hpg * key_len, q_lora_rank]
        uint64_t attn_o_a[kTpWorld] = {};      // Q5_K [g_r, o_lora_rank, hpg * val_len]
        uint64_t attn_o_b[kTpWorld] = {};      // Q5_K [hidden, g_r * o_lora_rank]
        uint32_t attn_groups[kTpWorld] = {};   // [3, 2, 3] for 8 o-groups
        uint32_t attn_group_off[kTpWorld] = {};// [0, 3, 5]
        uint32_t attn_q_a_type = 0, attn_kv_type = 0, attn_q_b_type = 0;
        uint32_t attn_o_a_type = 0, attn_o_b_type = 0;
        bool has_attn = false;

        // Per-layer 128-token FP8 sliding-window KV ring (528 B/row at D=512; exact E4M3 + UE8M0)
        std::vector<uint8_t> win_kv;

        // Full-1M CSA Compressor (kv_source_layers: {2, 8, 14, 20}) & Indexer ({2, 8, 14, 20, 24, 28, 32, 36})
        uint32_t compress_ratio = 0;           // 0 (layers 0-1), 2 (layers 2-19), 1 (layers 20-39)
        int32_t kv_source_layer = -1;          // last kv_source_layer <= L (or -1 if ratio==0)
        int32_t sel_source_layer = -1;         // last idx_source_layer <= L (or -1 if ratio==0)
        uint64_t comp_kv_w = 0;                // BF16 [key_len, hidden]
        uint64_t comp_gate_w = 0;              // BF16 [key_len, hidden] (ratio > 1 only)
        std::vector<float> comp_norm;          // F32 [key_len]
        uint64_t idx_k_w = 0;                  // BF16 [idx_key_len, key_len]
        std::vector<float> idx_k_norm;         // F32 [idx_key_len]
        uint64_t idx_q_b_w = 0;                // BF16 [idx_heads * idx_key_len, q_lora_rank]
        uint64_t idx_proj_w = 0;               // BF16 [idx_heads, hidden]
        uint32_t comp_kv_type = 0, comp_gate_type = 0, idx_k_type = 0, idx_q_b_type = 0, idx_proj_type = 0;
        bool has_comp = false;
        bool has_comp_gate = false;
        bool has_idx_k = false;
        bool has_idx_q = false;

        // Per-source compressed KV (288 B/row E2M1 + E4M3/16), MXFP4 ikey (68 B/row), pool state & top-512 sel
        std::vector<uint8_t> cmp_kv;           // [n_cmp_slots * 288]
        std::vector<uint8_t> cmp_ikey;         // [n_cmp_slots * 68]
        uint32_t cmp_slots_written = 0;
        std::vector<float> pool_val;           // [ratio * key_len]
        std::vector<float> pool_gate;          // [ratio * key_len]
        std::vector<int32_t> sel_indices;      // [idx_top_k] ascending, -1 padded

        // 1214 Engram residual injection (layers 1 & 14): engram_kv Q5_K ColSplitEven + engram_gate F32 [4][hidden]
        uint64_t engram_kv[kTpWorld] = {};
        uint32_t engram_col_off[kTpWorld] = {};
        uint32_t engram_col_len[kTpWorld] = {};
        uint32_t engram_kv_type = 0;
        std::vector<float> engram_gate;        // F32 [4 * hidden] (qk = q * k)
        bool has_engram = false;
    };

    void init_rope_and_csa_topology();
    bool run_layer_engram_tok(uint32_t layer, int32_t token_id, uint32_t pos,
                              std::vector<float>& hc_stream, std::string* err);
    bool run_layer_csa_compress_and_index(uint32_t layer, uint32_t pos, const float* x_norm,
                                          const float* qan, std::string* err, const HcInputs* inputs,
                                          float* tile_query=nullptr, bool defer_query=false);
    void run_hc_site(const std::vector<float>& hc_stream,
                     const std::vector<float>& fn, const std::vector<float>& scale, const std::vector<float>& base,
                     float pre_out[4], float post_out[4], float comb_out[16]) const;
    bool run_layer_attn_tok(uint32_t layer, uint32_t pos, const float* x_norm,
                            std::vector<float>& attn_out, std::string* err, const HcInputs* inputs=nullptr,
                            float* direct_sink=nullptr);
    bool run_layer_ffn_m1(uint32_t layer, uint64_t step, const float* x_norm, const float* gate,
                          std::vector<float>& ffn_out, std::string* err, float* direct_sink=nullptr);
    bool run_layer_ffn_batch(uint32_t layer, uint64_t step, uint32_t m_tokens,
                             const std::vector<float>& x_norm, std::vector<float>& ffn_out,
                             std::string* err);
    bool route_top_k(uint32_t layer, const float* x_norm, uint32_t* ids_out, float* weights_out,
                     const float* gate=nullptr);
    void issue_next_layer_guesses(uint32_t next_layer, const uint32_t* prev_ids, uint32_t k);
    bool compute_logits(const float* h_final, std::vector<float>& logits, std::string* err);

    ComputeBackend& backend_;
    ram::Tier& tier_;
    Ds41Iq1mPlan plan_;
    std::unique_ptr<ram::Routes> routes_;
    BpeTokenizer tok_;

    // CPU-RAM embedding table (0 bytes on GPUs!)
    std::vector<uint8_t> cpu_embd_;
    uint32_t embd_type_ = 0;

    // Output LM head (RowSplitEven across 3 ranks) & output norm
    uint64_t output_w_[kTpWorld] = {0, 0, 0};
    uint32_t output_rows_[kTpWorld] = {0, 0, 0};
    uint32_t output_row_off_[kTpWorld] = {0, 0, 0};
    uint32_t output_type_ = 0;
    std::vector<float> output_norm_;

    std::vector<LayerHandles> layer_h_;
    std::vector<float> sliding_inv_freq_;    // [rope_dim / 2] ratio==0 RoPE (theta=10000, no YaRN)
    std::vector<float> compressed_inv_freq_; // [rope_dim / 2] ratio>0 YaRN RoPE (theta=160000, factor=16)
    std::vector<uint8_t> cand_mask_;         // two-level indexer candidate mask from candidate_source_layer
    ReserveContextFn reserve_context_fn_;
    EngramProviderFn engram_provider_fn_;
    size_t max_reserved_ctx_ = 0;
    bool has_mhc_ = false;

    // Rolling sequence state (exact position + KV history watermark)
    uint32_t seq_pos_ = 0;
    uint64_t step_counter_ = 0;
    bool loaded_ = false;
};

} // namespace vegajet::ds41_iq1m
