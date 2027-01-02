#pragma once

#include "kfd_runtime.hpp"
#include "qwen4exp_super_desc.hpp"

#include <array>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi50 {

// GGML type codes used by Qwen3.8-Flash-Next-UD-IQ3_XXS + Q4_0 MTP draft
enum class QwenQuantType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q8_0    = 8,
    Q6_K    = 14,
    IQ3_XXS = 18,
    IQ4_NL  = 20,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    BF16    = 30,
    Q2_0    = 42,
    VJ_Q4_DOT8 = 201, // Canonical VegaJet signed 4-bit planar (8-row dwordx4 swizzled for cols=320)
};

constexpr uint32_t kGdnRingSlots = 6;   // 6-slot FP32 GDN/conv ring for O(1) speculative rollback (K <= 5)
constexpr uint32_t kMaxBatch     = 64;  // Unified batch capacity (M <= 6 MTP verify, M <= 64 prefill)

struct Qwen4ExpHparams {
    uint32_t n_layer         = 48;
    uint32_t n_embd          = 2560;
    uint32_t hc_mult         = 4;       // 4-stream Hyper-Connections
    uint32_t hc_dim          = 10240;   // 4 * 2560
    uint32_t hc_low_rank     = 320;
    uint32_t n_vocab         = 248320;
    uint32_t n_vocab_valid   = 248077;
    uint32_t n_head          = 24;
    uint32_t n_head_kv       = 2;
    uint32_t head_dim        = 256;
    uint32_t rope_dims       = 64;
    float    rope_theta      = 10000000.0f;
    float    rms_eps         = 1e-6f;
    uint32_t n_expert        = 512;
    uint32_t n_expert_used   = 10;
    uint32_t n_ff_exp        = 640;
    uint32_t n_ff_shexp      = 640;
    // GDN
    uint32_t ssm_conv_kernel = 4;
    uint32_t ssm_d_state     = 128;
    uint32_t ssm_n_k_heads   = 16;
    uint32_t ssm_n_v_heads   = 48;
    uint32_t ssm_d_inner     = 6144;
    // PLE (Layer 1 only)
    uint32_t ple_layer       = 1;
    uint32_t ple_ngram_size  = 3;
    uint32_t ple_heads_per_ngram = 8;
    uint32_t ple_n_heads     = 16;
    uint32_t ple_head_dim    = 160;
    uint32_t ple_conv_kernel = 4;
    uint32_t ple_eos_token   = 248044;
    std::array<uint64_t, 3>  ple_multipliers{};
    std::array<uint32_t, 16> ple_head_offsets{};
    std::array<uint32_t, 16> ple_head_vocab_sizes{};
    // Layer flags
    std::array<bool, 48>     is_recr{};
};

struct GpuTensorRef {
    uint64_t      va       = 0;
    uint64_t      aux_va   = 0; // Planar qh (Q6_K) or qh_sc (IQ2_S)
    uint64_t      scale_va = 0; // Planar FP16 scales (Q8_0/IQ4_NL/IQ2_S) or int8 scales (Q6_K)
    uint64_t      d_va     = 0; // Planar FP16 super-scales d (Q6_K)
    QwenQuantType type     = QwenQuantType::F32;
    uint32_t      ne0      = 0; // columns (innermost / contiguous)
    uint32_t      ne1      = 0; // rows
    uint32_t      ne2      = 1; // experts (for 3D MoE tensors)
};

// Per-GPU (rank 0 or 1 in TP=2) weights for one transformer layer
struct Qwen4ExpLayerGpu {
    bool is_recr = true;
    bool is_ple  = false;

    // Hyper-Connections (replicated per GPU: 0.33 GiB total -> eliminates 96 AllReduces/token!)
    GpuTensorRef hc_attn_norm;    // [10240] F32
    GpuTensorRef hc_attn_down;    // [10240, 320] Q8_0
    GpuTensorRef hc_attn_up;      // [320, 10240] Q8_0
    GpuTensorRef hc_attn_inject;  // [10240, 4] F32

    GpuTensorRef hc_ffn_norm;     // [10240] F32
    GpuTensorRef hc_ffn_down;     // [10240, 320] Q8_0
    GpuTensorRef hc_ffn_up;       // [320, 10240] Q8_0
    GpuTensorRef hc_ffn_inject;   // [10240, 4] F32

    // Layer-1 PLE weights (replicated on GPU 0 & 1 for layer 1 only)
    GpuTensorRef ple_key;         // [2560, 10240] Q6_K/Q8_0
    GpuTensorRef ple_value;       // [2560, 2560]
    GpuTensorRef ple_norm_key;    // [10240] F32
    GpuTensorRef ple_norm_query;  // [10240] F32
    GpuTensorRef ple_norm_conv;   // [10240] F32
    GpuTensorRef ple_conv1d;      // [4, 10240] F32

    // GDN weights (TP=2 sharded by heads: 8 K-heads / 24 V-heads per GPU!)
    // Merged attn_qkvz = [Q(1024), K(1024), V(3072), Z(3072)] = 8192 rows -> 1 GEMV launch!
    GpuTensorRef attn_qkvz;       // [2560, 8192] Q6_K or Q8_0 (planar)
    GpuTensorRef ssm_conv1d_q;    // [4, 1024] F32
    GpuTensorRef ssm_conv1d_k;    // [4, 1024] F32
    GpuTensorRef ssm_conv1d_v;    // [4, 3072] F32
    GpuTensorRef ssm_a;           // [24] F32
    GpuTensorRef ssm_dt_bias;     // [24] F32
    GpuTensorRef ssm_ab;          // [2560, 48] F32 (alpha[24] + beta[24] merged!)
    GpuTensorRef ssm_norm;        // [128] F32 (shared across heads)
    GpuTensorRef ssm_out;         // [3072, 2560] Q6_K (col-split 3072/GPU -> AllReduce!)

    // QSA Full Attention weights (TP=2 sharded: 12 Q-heads / 1 KV-head per GPU!)
    // Merged attn_qkv = [Q_full(6144), K(256), V(256)] = 6656 rows -> 1 GEMV launch!
    GpuTensorRef attn_qkv;        // [2560, 6656] Q6_K
    GpuTensorRef attn_q_norm;     // [256] F32
    GpuTensorRef attn_k_norm;     // [256] F32
    GpuTensorRef attn_output;     // [3072, 2560] Q6_K (col-split 3072/GPU -> AllReduce!)
    // QSA Lightning Indexer (replicated, BF16->FP16 for native fdot2! 39 MiB/GPU across all 12 QSA layers)
    GpuTensorRef idx_qk_proj;     // [2560, 640] F16 (merged q_proj[512] + k_proj[128])
    GpuTensorRef idx_q_norm;      // [128] F32
    GpuTensorRef idx_k_norm;      // [128] F32

    // MoE Router (replicated per GPU: merged [512+1, 2560] FP16 -> fdot2!) + Shared/Routed Experts (TP=2: 320 ffn_dim/GPU!)
    GpuTensorRef ffn_gate_inp;       // [2560, 513] F16 (rows 0..511 = experts, row 512 = shared gate!)
    GpuTensorRef ffn_gate_inp_shexp; // [2560] F32 (legacy ref, unused when merged into ffn_gate_inp)
    GpuTensorRef ffn_gate_shexp;     // [2560, 320] Q6_K (row-split)
    GpuTensorRef ffn_up_shexp;       // [2560, 320] Q6_K (row-split)
    GpuTensorRef ffn_down_shexp;     // [320, 2560] Q8_0 (col-split)

    GpuTensorRef ffn_gate_exps;      // [2560, 320, 512] IQ2_S / IQ3_XXS / IQ4_XS (row-split per expert)
    GpuTensorRef ffn_up_exps;        // [2560, 320, 512] IQ2_S / IQ3_XXS / IQ4_XS (row-split per expert)
    GpuTensorRef ffn_down_exps;      // [320, 2560, 512] IQ4_NL / Q2_0 (col-split per expert -> AllReduce!)
};

// Per-GPU (TP=2) weights for the 1-layer Q4_0 MTP draft head (blk.48.*)
struct MtpLayerGpu {
    GpuTensorRef enorm;              // [2560] F32
    GpuTensorRef hnorm;              // [10240] F32
    GpuTensorRef eh_proj;            // [5120, 2560] Q4_0 (planar)

    GpuTensorRef hc_attn_norm;       // [10240] F32
    GpuTensorRef hc_attn_down_inj;   // [10240, 324] Q4_0 (rows 0..319=down, 320..323=inject)
    GpuTensorRef hc_attn_up;         // [320, 10240] Q4_0 (transposed [2560, 4, 320])

    GpuTensorRef attn_qkv;           // [2560, 6656] Q4_0 (merged Q6144+K256+V256, TP=2)
    GpuTensorRef attn_q_norm;        // [256] F32
    GpuTensorRef attn_k_norm;        // [256] F32
    GpuTensorRef attn_output;        // [3072, 2560] Q4_0 (col-split TP=2 -> AllReduce)

    GpuTensorRef hc_ffn_norm;        // [10240] F32
    GpuTensorRef hc_ffn_down_inj;    // [10240, 324] Q4_0
    GpuTensorRef hc_ffn_up;          // [320, 10240] Q4_0 (transposed)

    GpuTensorRef ffn_gate_inp;       // [2560, 513] F16 (merged router[512] + sh_gate[1])
    GpuTensorRef ffn_gate_shexp;     // [2560, 320] Q4_0 (row-split)
    GpuTensorRef ffn_up_shexp;       // [2560, 320] Q4_0 (row-split)
    GpuTensorRef ffn_down_shexp;     // [320, 2560] Q4_0 (col-split)
    GpuTensorRef ffn_gate_exps;      // [2560, 320, 512] Q4_0 (row-split)
    GpuTensorRef ffn_up_exps;        // [2560, 320, 512] Q4_0 (row-split)
    GpuTensorRef ffn_down_exps;      // [320, 2560, 512] Q4_0 (col-split + 8-row interleaved!)

    GpuTensorRef hc_head_norm;       // [10240] F32
    GpuTensorRef hc_head_down;       // [10240, 320] Q4_0
    GpuTensorRef hc_head_up;         // [320, 10240] Q4_0 (transposed)
    uint64_t     desc_va = 0;        // MtpStepDesc in VRAM for persistent mtp_step_super_kernel
};

// Per-GPU runtime state (6-slot GDN/conv rings, Paged FP16 KV cache, MTP KV, batched scratch up to kMaxBatch=32)
struct Qwen4ExpStateGpu {
    // 6-slot FP32 GDN ring (O(1) speculative rollback: [6, 36, 24, 128, 128] = 324 MiB/GPU!)
    uint64_t gdn_state_va   = 0; // [kGdnRingSlots, 36, 24, 128, 128] FP32
    uint64_t gdn_conv_va    = 0; // [kGdnRingSlots, 36, 3, 5120] FP32
    // 6-slot Layer-1 PLE dilated conv history: [kGdnRingSlots, 9, 10240] FP32
    uint64_t ple_conv_va    = 0;
    // 12 QSA Attention layers Paged FP16 KV cache (indexed by attn_idx 0..11, page_size=32, native fdot2 Split-K!)
    uint64_t kv_k_va        = 0; // [12, max_pages, 32, 256] FP16 (1 local KV head/GPU)
    uint64_t kv_v_va        = 0; // [12, max_pages, 32, 256] FP16
    uint64_t kv_page_tbl_va = 0; // [max_pages] UINT32 page table
    // MTP 1-layer KV cache + scratch
    uint64_t mtp_kv_k_va    = 0; // [max_ctx, 256] FP16 (16 MiB/GPU)
    uint64_t mtp_kv_v_va    = 0; // [max_ctx, 256] FP16 (16 MiB/GPU)
    uint64_t mtp_h_va       = 0; // [kMaxBatch, 10240] FP32 (saved L47 res_hc for MTP h_input!)
    uint64_t mtp_eh_cat_q8  = 0; // [4, 5120] INT8 (concat(enorm, hnorm) quantized Q8_1_16)
    uint64_t mtp_eh_cat_d   = 0; // [4, 320]  FP32
    uint64_t mtp_res_hc_va  = 0; // [10240] FP32 (MTP working residual)
    // EVICT / Batched MoE Expert-Union Grouping buffers
    uint64_t moe_uniq_ids_va   = 0; // [512] INT32 (unique expert IDs in batch)
    uint64_t moe_uniq_cnt_va   = 0; // [512] UINT32 (tokens routed to each unique expert)
    uint64_t moe_uniq_off_va   = 0; // [512] UINT32 (prefix-sum offset into tok_slots)
    uint64_t moe_tok_slots_va  = 0; // [kMaxBatch * 10] UINT32 ((tok << 4) | slot)
    uint64_t moe_n_uniq_va     = 0; // [16] UINT32 ([0]=n_uniq, [1]=active_M after EVICT)
    // QSA Split-K FlashDecoding partial reduction scratch [kMaxBatch, 12, 8, 258] FP32
    uint64_t qsa_splitk_va  = 0;
    // QSA Lightning Indexer pooled key state (kpool=4, top_k=2048 -> 512 pools + tail)
    uint64_t idx_k_raw_va   = 0; // [12, 4, 128] FP32 (ring of 4 raw keys for current incomplete pool)
    uint64_t idx_k_pool_va  = 0; // [12, max_ctx/4, 128] FP16 (normed + rotated pooled keys)
    uint64_t idx_qk_buf_va  = 0; // [640] FP32 (idx_q[512] + idx_k[128])
    uint64_t idx_scores_va  = 0; // [max_ctx/4] FP32
    uint64_t idx_sel_toks_va= 0; // [2052] UINT32 (selected KV token indices when seq_len > 2048)
    uint32_t max_ctx        = 16384;
    uint32_t max_pages      = 512;

    // Scratch buffers for single-token decode (and small batch)
    uint64_t res_hc_va      = 0; // [10240] FP32 (4 streams x 2560)
    uint64_t xn_va          = 0; // [10240] FP32
    uint64_t xn_q8_va       = 0; // [10240] INT8 (Q8_1_16)
    uint64_t xn_d_va        = 0; // [640]   FP32 (Q8_1_16 scales)
    uint64_t hc_lo_va       = 0; // [320] FP32
    uint64_t hc_lo_part_va  = 0; // [960] FP32 (3-way Split-K for 240-WG super-kernels!)
    uint64_t hc_rms_part_va = 0; // [64]  FP32 (40-WG 1-pass HC Combine+RMSNorm partial sq!)
    uint64_t hc_inject_va   = 0; // [4] FP32
    uint64_t hc_bar_va      = 0; // [16] UINT32 (persistent grid barrier)
    uint64_t super_rt_desc_va  = 0; // SuperRuntimeDesc in VRAM
    uint64_t super_trace_va    = 0; // [128, 16] uint64_t hardware timestamps
    uint64_t gdn_desc_va       = 0; // LayerGdnDesc[36] in VRAM
    uint64_t qsa_desc_va       = 0; // LayerQsaDesc[12] in VRAM
    uint64_t moe_desc_va       = 0; // LayerMoeDesc[48] in VRAM
    uint64_t mixed_va       = 0; // [2560] FP32
    uint64_t mixed_f16_va   = 0; // [2560] FP16 (for fdot2 router + ssm_ab)
    uint64_t mixed_q8_va    = 0; // [2560] INT8 (Q8_1_16)
    uint64_t mixed_d_va     = 0; // [160]  FP32 (Q8_1_16 scales)
    uint64_t mixed_sum8_va  = 0; // [320]  INT16 (Q6_K -32*sum8)
    uint64_t branch_va      = 0; // [2560] FP32 (partial sum -> AllReduced in-place)

    uint64_t ple_emb_va     = 0; // [2560] FP32 (16 x 160 dequantized PLE embedding)
    uint64_t ple_emb_q8_va  = 0; // [2560] INT8
    uint64_t ple_emb_d_va   = 0; // [160]  FP32
    uint64_t ple_key_va     = 0; // [10240] FP32
    uint64_t ple_val_va     = 0; // [2560] FP32
    uint64_t ple_gated_va   = 0; // [10240] FP32

    uint64_t qkv_local_va   = 0; // [5120] FP32 (Q[1024], K[1024], V[3072])
    uint64_t z_local_va     = 0; // [3072] FP32
    uint64_t alpha_va       = 0; // [24] FP32
    uint64_t beta_va        = 0; // [24] FP32
    uint64_t qk_norm_va     = 0; // [16] FP32 (8 Q inv-norms + 8 K inv-norms)
    uint64_t gdn_out_va     = 0; // [3072] FP32
    uint64_t gdn_out_q8_va  = 0; // [3072] INT8
    uint64_t gdn_out_d_va   = 0; // [192]  FP32
    uint64_t gdn_out_sum8_va= 0; // [384]  INT16

    uint64_t q_full_va      = 0; // [6144] FP32 (12 heads x [Q256 | Gate256])
    uint64_t k_cur_va       = 0; // [256] FP32
    uint64_t v_cur_va       = 0; // [256] FP32
    uint64_t attn_out_va    = 0; // [3072] FP32
    uint64_t attn_out_q8_va = 0; // [3072] INT8
    uint64_t attn_out_d_va  = 0; // [192]  FP32
    uint64_t attn_out_sum8_va= 0;// [384]  INT16

    uint64_t router_logits_va = 0; // [513] FP32 (0..511 experts, 512 sh_gate logit!)
    uint64_t expert_ids_va    = 0; // [10] INT32
    uint64_t expert_wts_va    = 0; // [10] FP32
    uint64_t sh_gate_va       = 0; // [1] FP32
    uint64_t moe_inter_va     = 0; // [10 * 320] FP32 (local SwiGLU intermediate)
    uint64_t moe_inter_q8_va  = 0; // [10 * 320] INT8
    uint64_t moe_inter_d_va   = 0; // [10 * 20]  FP32
    uint64_t sh_inter_va      = 0; // [320] FP32
    uint64_t sh_inter_q8_va   = 0; // [320] INT8
    uint64_t sh_inter_d_va    = 0; // [20]  FP32

    uint64_t argmax_out_va    = 0; // [2] uint32 (bitcast float max_val, uint32 local_id)
};

// Multi-shard mmap'd GGUF host representation + TP=2 GPU model
class Qwen4ExpModel {
public:
    Qwen4ExpModel() = default;
    ~Qwen4ExpModel();

    bool load_shards(const std::vector<std::string>& shard_paths);
    bool upload_tp2(KfdRuntime& rt, uint32_t max_ctx = 16384, bool vocab_q8 = true);
    bool load_mtp_tp2(KfdRuntime& rt, const std::string& mtp_gguf_path);
    bool has_mtp() const { return has_mtp_; }
    const MtpLayerGpu& mtp_layer(size_t gpu) const { return mtp_layers_[gpu]; }

    // Host-side O(1) lookups (< 3 us total per token, 0 VRAM used!)
    void lookup_token_embd_f32(int32_t tok_id, float* out_2560) const;
    void lookup_ple_f32(int32_t tok_id, int32_t prev1, int32_t prev2, float* out_2560) const;
    std::string decode_token(int32_t tok_id) const;

    const Qwen4ExpHparams& hparams() const { return hp_; }
    const Qwen4ExpLayerGpu& layer(size_t gpu, size_t il) const { return layers_[gpu][il]; }
    const Qwen4ExpStateGpu& state(size_t gpu) const { return states_[gpu]; }
    const GpuTensorRef& hc_head_norm(size_t gpu) const { return hc_head_norm_[gpu]; }
    const GpuTensorRef& hc_head_down(size_t gpu) const { return hc_head_down_[gpu]; }
    const GpuTensorRef& hc_head_up(size_t gpu) const { return hc_head_up_[gpu]; }
    const GpuTensorRef& output_weight(size_t gpu) const { return output_weight_[gpu]; }
    int rec_layer_idx(size_t il) const { return rec_idx_[il]; }
    int attn_layer_idx(size_t il) const { return attn_idx_[il]; }

private:
    struct MmapShard {
        int fd = -1;
        void* base = nullptr;
        size_t size = 0;
        uint64_t data_offset = 0;
    };
    struct HostTensor {
        std::string name;
        size_t shard_idx = 0;
        uint64_t data_off = 0;
        uint32_t n_dims = 0;
        uint64_t ne[4] = {1, 1, 1, 1};
        QwenQuantType type = QwenQuantType::F32;
        const uint8_t* ptr(const std::vector<MmapShard>& shards) const {
            return reinterpret_cast<const uint8_t*>(shards[shard_idx].base) + shards[shard_idx].data_offset + data_off;
        }
    };

    Qwen4ExpHparams hp_;
    std::vector<MmapShard> shards_;
    std::unordered_map<std::string, HostTensor> tensors_;
    std::vector<std::string> vocab_;

    std::array<std::vector<Qwen4ExpLayerGpu>, 2> layers_;
    std::array<Qwen4ExpStateGpu, 2> states_;
    std::array<GpuTensorRef, 2> hc_head_norm_{};
    std::array<GpuTensorRef, 2> hc_head_down_{};
    std::array<GpuTensorRef, 2> hc_head_up_{};
    std::array<GpuTensorRef, 2> output_weight_{};
    std::array<int, 48> rec_idx_{};
    std::array<int, 48> attn_idx_{};
    bool has_mtp_ = false;
    std::array<MtpLayerGpu, 2> mtp_layers_{};
    std::vector<uint8_t> token_embd_ram_; // Pinned in RAM so weight shards can be MADV_DONTNEED'd!
    size_t token_embd_rb_ = 0;
};

} // namespace mi50
