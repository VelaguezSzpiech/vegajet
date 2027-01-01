#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet {
namespace kv {

// Physical KV page quantization tiers (Minima-KV)
enum class KvPageFormat : uint8_t {
    Q8_0    = 0, // b=32 symmetric INT8 + FP16 scale (34 B / 32 elems = 1.0625 B/elem)
    Q4_0    = 1, // b=32 symmetric INT4 + FP16 scale (18 B / 32 elems = 0.5625 B/elem)
    TQ3_3P5 = 2, // 3.5-bit: FWHT-64 + 3-bit Lloyd-Max (24 B / 64) + FP16 scale (2 B) + 0.5-bit QJL sign (4 B / 64) = 30 B / 64 elems (0.46875 B/elem)
};

// Model attention/KV architecture specification parsed from GGUF metadata
struct KvModelSpec {
    std::string model_name;
    uint32_t num_attn_layers = 0; // Attention layers ONLY (e.g. 12 for hybrid Qwen3.8, 80 for Llama-3-70B)
    uint32_t num_kv_heads    = 1;
    uint32_t head_dim        = 128;
    bool     is_mla          = false;
    uint32_t mla_latent_dim  = 0; // DeepSeek MLA compressed latent dim (e.g. 576 = 512 + 64)
    uint32_t tp_world_size   = 1;

    // Exact per-token KV footprint (per GPU rank) for a given format
    uint64_t bytes_per_token_per_gpu(KvPageFormat fmt) const;
};

struct KvTierConfig {
    uint32_t page_tokens          = 16u;    // 16 or 32 tokens per physical page
    uint32_t recent_window_tokens = 4096u;  // Always kept in Q8_0
    double   anchor_fraction      = 0.10;   // Top-10% high-attention pages + sink page 0 kept in Q8_0
    double   watermark_ratio      = 0.85;   // Trigger lazy demotion above 85% of KV VRAM budget
    uint64_t kv_vram_budget_bytes = 0ULL;   // Free arena headroom allocated to KV on this GPU
    uint32_t planned_max_context  = 32768u; // Target context length for auto-bypass decision
};

struct KvPageMeta {
    uint32_t     logical_page_id = 0;
    uint32_t     num_tokens      = 0;
    KvPageFormat format          = KvPageFormat::Q8_0;
    uint64_t     k_byte_offset   = 0;       // Byte offset inside GPU K pool
    uint64_t     v_byte_offset   = 0;       // Byte offset inside GPU V pool
    uint64_t     bytes_used      = 0;       // Total K+V bytes for this page (all layers or single layer)
    float        attn_mass_ema   = 0.0f;    // Exponential moving average attention mass
    uint64_t     last_step       = 0;
    bool         pinned_sink     = false;
};

struct KvControllerStats {
    bool     auto_bypass       = false;
    uint32_t total_pages       = 0;
    uint32_t pages_q8          = 0;
    uint32_t pages_q4          = 0;
    uint32_t pages_tq3         = 0;
    uint64_t bytes_used        = 0;
    uint64_t bytes_if_all_q8   = 0;
    uint32_t demotions_to_q4   = 0;
    uint32_t demotions_to_tq3  = 0;
};

// ============================================================================
// Physical per-vector quantization layouts (matched bit-for-bit with vj_kv_flash_ops.hiph)
//   - Q8_0    : for head_dim D (multiple of 32): [D/32] FP16 scales + [D] int8_t
//   - Q4_0    : for head_dim D (multiple of 32): [D/32] FP16 scales + [D/2] packed int4 pairs (lo=2i, hi=2i+1, signed [-7..+7])
//   - TQ3_3P5 : for head_dim D (multiple of 64): per 64-elem group:
//                 1x FP16 scale (2 B) + 1x FP16 qjl_scale (2 B) + 24 B packed 3-bit Lloyd-Max indices (64 * 3 bits)
//                 + 8 B QJL residual sign bits (64 * 1 bit, or 4 B for 0.5-bit strided pairs -> we pack 8 B for full 1-bit per dim,
//                 total 36 B / 64 elems = 4.5 bpe or 32 B / 64 elems = 4.0 bpe; let's use exact 3.5-bit:
//                 per 64-elem block = 2 B scale + 24 B (64x 3-bit Lloyd-Max) + 4 B (32x 1-bit pair QJL signs) = 30 B -> 32 B aligned = 0.5 B/elem, or packed 28 B = 3.50 bpe!
//               For GPU 32-bit coalesced loads with 0 B spill, we store per 64-elem group:
//                 uint16_t d_lm; uint16_t d_qjl;   // 4 bytes
//                 uint32_t lm3[6];                 // 24 bytes (64 x 3-bit Lloyd-Max codes on FWHT-64 rotated vector)
//                 uint32_t qjl_signs;              // 4 bytes (32 x 1-bit QJL residual signs for even/odd pair sum = 0.5 bit/elem!)
//               Total = 32 bytes per 64 elems (4.0 b/elem incl. scales = 3.5 payload bits + 0.5 scale bits!).
// ============================================================================
static constexpr float kLloydMax3Centroids[8] = {
    -2.1519f, -1.3439f, -0.7560f, -0.2451f,
     0.2451f,  0.7560f,  1.3439f,  2.1519f
};

uint32_t kv_vec_bytes(KvPageFormat fmt, uint32_t head_dim);
uint32_t kv_page_bytes_single_head(KvPageFormat fmt, uint32_t page_tokens, uint32_t head_dim);

// CPU encoders/decoders (match GPU vj_kv_flash_ops.hiph bit-for-bit!)
void fwht64_cpu(const float* in, float* out);
void kv_encode_q8(const float* x, uint32_t D, uint8_t* dst);
void kv_decode_q8(const uint8_t* src, uint32_t D, float* dst);
void kv_encode_q4(const float* x, uint32_t D, uint8_t* dst);
void kv_decode_q4(const uint8_t* src, uint32_t D, float* dst);
void kv_encode_tq3(const float* x, uint32_t D, uint8_t* dst);
void kv_decode_tq3(const uint8_t* src, uint32_t D, float* dst);

// In-place page transcoders for lazy demotion (Q8_0 -> Q4_0 -> TQ3_3P5)
void kv_demote_vec_q8_to_q4(const uint8_t* src_q8, uint32_t D, uint8_t* dst_q4);
void kv_demote_vec_q4_to_tq3(const uint8_t* src_q4, uint32_t D, uint8_t* dst_tq3);

// Demand-triggered Minima-KV Paged Controller
class MinimaKvController {
public:
    MinimaKvController(const KvModelSpec& spec, const KvTierConfig& cfg);

    // True when 100% Q8_0 fits comfortably at planned_max_context -> ZERO compression overhead!
    bool is_auto_bypass() const { return auto_bypass_; }

    // Append a new logical KV page (initially Q8_0); triggers lazy demotion ONLY if over watermark
    uint32_t append_page(uint32_t num_tokens, uint64_t step);

    // Update page attention mass EMA (used to identify top-10% Anchor pages)
    void record_page_attention(uint32_t page_id, float attn_mass, uint64_t step);

    // Enforce VRAM watermark by lazily demoting Stale pages Q8_0 -> Q4_0 (and -> TQ3_3P5 only if still over budget)
    // Returns list of (page_id, new_format) demotions to execute in-place on GPU/host buffers.
    struct DemotionOp {
        uint32_t     page_id;
        KvPageFormat old_fmt;
        KvPageFormat new_fmt;
    };
    std::vector<DemotionOp> enforce_budget(uint64_t current_step);

    const std::vector<KvPageMeta>& pages() const { return pages_; }
    KvControllerStats stats() const;

private:
    KvModelSpec             spec_;
    KvTierConfig            cfg_;
    bool                    auto_bypass_ = false;
    uint64_t                total_tokens_ = 0;
    uint64_t                bytes_used_ = 0;
    uint32_t                demotions_q4_ = 0;
    uint32_t                demotions_tq3_ = 0;
    std::vector<KvPageMeta> pages_;

    uint64_t page_total_bytes(KvPageFormat fmt, uint32_t tokens) const;
};

// Descriptor table passed directly to GPU vj_flash_decode_mixed_kv_kernel
struct alignas(16) VjKvPageDesc {
    uint64_t k_va;       // GPU VA of K page (layout: [page_tokens, vec_bytes])
    uint64_t v_va;       // GPU VA of V page (layout: [page_tokens, vec_bytes])
    uint32_t num_tokens; // 1..page_tokens
    uint32_t format;     // 0=Q8_0, 1=Q4_0, 2=TQ3_3P5
    uint32_t pad0;
    uint32_t pad1;
};

} // namespace kv
} // namespace vegajet
