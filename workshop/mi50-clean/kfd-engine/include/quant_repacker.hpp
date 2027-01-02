#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace vegajet {
namespace quant {

// ============================================================================
// Canonical Native gfx906 (Vega 20) VRAM Quantization Formats
// "Many GGUF Formats on Disk -> Only 3 Fast Native gfx906 Formats in VRAM"
// ============================================================================
enum class NativeFormat : uint32_t {
    VJ_Q8_DP4A   = 0, // ~8.5 bpw: 128-bit dwordx4 b=32 INT8 + FP16 scale (v_dot4_i32_i8, 53.6 TOPS)
    VJ_Q4_DOT8   = 1, // ~4.25 bpw: 128-bit dwordx4 b=32 signed INT4 + FP16 scale + optional FWHT-64 (v_dot8_i32_i4)
    VJ_IQ_PACKED = 2, // Sub-4-bit: 8-row dwordx4 swizzle + bank-conflict-free 64 KiB LDS codebook
};

// GGML / external on-disk quantization formats supported by the pluggable CPU unpacker registry
enum class DiskQuantType : uint32_t {
    F32       = 0,
    F16       = 1,
    Q4_0      = 2,
    Q4_1      = 3,
    Q8_0      = 8,
    Q2_K      = 10,
    Q3_K      = 11,
    Q4_K      = 12,
    Q5_K      = 13,
    Q6_K      = 14,
    IQ2_XS    = 17,
    IQ3_XXS   = 18,
    IQ4_NL    = 20,
    IQ3_XS    = 21,
    IQ2_S     = 22,
    IQ4_XS    = 23,
    BF16      = 30,
    Q2_0      = 42,
    FP8_E4M3  = 100,
    AWQ_INT4  = 101,
    GPTQ_INT4 = 102,
};

enum class TensorRole : uint32_t {
    DenseProj    = 0, // GDN/QSA projections, HC down/up
    SharedExpert = 1, // MoE shared expert gate/up/down
    VocabHead    = 2, // Output LM head
    MtpDraft     = 3, // MTP speculative draft layer
    RoutedMoE    = 4, // 512-expert routed MoE trunk
};

// Pluggable CPU row-unpacker signature: unpacks one row of `cols` elements into `dst_f32`.
using RowUnpackerFn = void (*)(const uint8_t* src_row, float* dst_f32, uint32_t cols);

struct PackedVjQ8 {
    uint32_t rows = 0;
    uint32_t cols = 0; // multiple of 32
    std::vector<int8_t>   qs; // [rows * cols] 16-byte aligned rows (dwordx4 coalesced)
    std::vector<uint16_t> ds; // [rows * (cols / 32)] FP16 scales
    size_t total_bytes() const { return qs.size() + ds.size() * sizeof(uint16_t); }
};

struct PackedVjQ4Dot8 {
    uint32_t rows = 0;
    uint32_t cols = 0; // multiple of 64 (or 32 when !fwht64)
    bool     fwht64 = false;
    // Signed 4-bit two's-complement nibbles packed 8 per uint32_t for direct v_dot8_i32_i4:
    // word k holds elements [8k .. 8k+7] in bits [0..3], [4..7], ..., [28..31] (range [-7, +7]).
    std::vector<uint32_t> qs; // [rows * (cols / 8)] 16-byte aligned rows (4 uint32 = 32 weights = 1 block!)
    std::vector<uint16_t> ds; // [rows * (cols / 32)] FP16 scales
    size_t total_bytes() const { return qs.size() * sizeof(uint32_t) + ds.size() * sizeof(uint16_t); }
};

// 8-row dwordx4 swizzled sub-4-bit pass-through descriptor (for oversized MoE trunks)
struct PackedVjIq {
    DiskQuantType orig_type = DiskQuantType::IQ3_XXS;
    uint32_t rows = 0;
    uint32_t cols = 0;
    std::vector<uint8_t> data;
    size_t total_bytes() const { return data.size(); }
};

struct TensorPlanSpec {
    std::string   name;
    DiskQuantType disk_type;
    TensorRole    role;
    uint64_t      rows;
    uint64_t      cols;
    uint64_t      experts = 1;
    double        hit_rate = 1.0;    // 1.0 for dense/shared/vocab; top_k/n_experts for MoE
    bool          prefer_w4a4 = false;
};

struct TensorPlanDecision {
    std::string  name;
    NativeFormat target_format;
    bool         use_fwht64 = false;
    uint64_t     estimated_vram_bytes = 0;
    double       expected_ms_saved = 0.0;
    double       roi_ms_per_gib = 0.0;
    bool         rejected_negative_roi = false;
};

// ============================================================================
// Priority 1: Hardware Roofline Profile (I* = (n_cu * 64 * f_sclk * eta) / BW_hbm)
// Cached in ~/.config/vegajet/hw_profile.json
// ============================================================================
struct GpuRooflineInfo {
    std::string bdf;
    uint32_t    n_cu = 60;
    double      sclk_ghz = 1.75;
    double      mclk_mhz = 1080.0;
    double      bw_hbm_gbs = 725.0;
    double      power_cap_w = 200.0;
    double      eta = 0.55; // sustained VALU issue efficiency on gfx906

    double i_star(double reuse_factor = 1.0) const {
        if (bw_hbm_gbs <= 0.0 || reuse_factor <= 0.0) return 4.25;
        return (static_cast<double>(n_cu) * 64.0 * sclk_ghz * eta) / (bw_hbm_gbs * reuse_factor);
    }
};

struct HardwareRooflineProfile {
    std::vector<GpuRooflineInfo> gpus;

    double min_i_star(double reuse_factor = 1.0) const;
    double agg_bw_gbs() const;

    static std::string default_cache_path();
    static HardwareRooflineProfile probe_from_sysfs();
    static bool load_json(const std::string& path, HardwareRooflineProfile& out);
    static bool save_json(const std::string& path, const HardwareRooflineProfile& prof);
    static HardwareRooflineProfile probe_or_load(const std::string& path = default_cache_path());
};

// ============================================================================
// Priority 1: Universal Vega 20 TCC L2 Anti-Camping Layout Policy
// (16 TCC channels x 256 B interleave = 4,096 B cycle)
// ============================================================================
enum class TccLayoutMode : uint32_t {
    NaturalOdd256  = 0, // row_bytes is already an odd multiple of 256 B (gcd(16, tiles) == 1)
    XorTileSwizzle = 1, // wide power-of-2 >= 4096 B: 0-VRAM static XOR phys_tile = k_tile ^ (row & 15)
    PadOdd256      = 2, // narrower/aligned rows: pad stride to next odd multiple of 256 B
};

struct TccRowLayout {
    TccLayoutMode mode = TccLayoutMode::NaturalOdd256;
    uint32_t      raw_row_bytes = 0;
    uint32_t      stride_bytes = 0;
    uint32_t      tiles_per_row = 0; // 256 B tiles
};

constexpr uint32_t kVega20TccChannels  = 16u;
constexpr uint32_t kVega20TccTileBytes = 256u;

TccRowLayout select_tcc_layout(uint32_t raw_row_bytes);
std::vector<uint8_t> pack_tcc_deswizzled(const uint8_t* src, uint32_t rows, const TccRowLayout& layout);
std::vector<uint8_t> unpack_tcc_deswizzled(const uint8_t* dst_swz, uint32_t rows, const TccRowLayout& layout);
// Returns count of unique TCC channels hit across row starts (or logical tile 0) over `rows >= 16` (must be 16/16!)
uint32_t tcc_channel_spread_count(uint32_t rows, const TccRowLayout& layout, uint32_t logical_tile = 0u);

// ============================================================================
// Pluggable Unpacker Registry
// Register any new format by supplying its block_size, block_bytes, and RowUnpackerFn.
// ============================================================================
class QuantRepackerRegistry {
public:
    static QuantRepackerRegistry& instance();

    struct FormatInfo {
        uint32_t      block_elems = 1;
        uint32_t      block_bytes = 4;
        RowUnpackerFn unpack_row  = nullptr;
        const char*   name        = "UNKNOWN";
    };

    void register_format(DiskQuantType type, const FormatInfo& info);
    const FormatInfo* find(DiskQuantType type) const;
    size_t row_bytes(DiskQuantType type, uint32_t cols) const;

    // Unpack any registered disk format row into FP32
    bool unpack_row_f32(DiskQuantType type, const uint8_t* src_row, float* dst_f32, uint32_t cols) const;

private:
    QuantRepackerRegistry();
    std::unordered_map<uint32_t, FormatInfo> formats_;
};

// ============================================================================
// FP16 / BF16 / FP8 / FWHT-64 Helpers
// ============================================================================
float    fp16_to_f32(uint16_t h);
uint16_t f32_to_fp16(float f);
float    bf16_to_f32(uint16_t b);
uint16_t f32_to_bf16(float f);
float    fp8_e4m3_to_f32(uint8_t b);

// In-place normalized 64-point Fast Walsh-Hadamard Transform (orthogonal: H * H^T = I)
void fwht64_inplace(float* x64);

// ============================================================================
// Core Load-Time Repackers (Disk Format -> Canonical Native gfx906 Format)
// ============================================================================
PackedVjQ8     repack_to_vj_q8(DiskQuantType src_type, const uint8_t* src_data, uint32_t rows, uint32_t cols);
PackedVjQ4Dot8 repack_to_vj_q4_dot8(DiskQuantType src_type, const uint8_t* src_data, uint32_t rows, uint32_t cols,
                                    bool apply_fwht64 = false);

// Direct FP32 -> canonical native pack (useful for fused/merged matrices & unit tests)
PackedVjQ8     pack_f32_to_vj_q8(const float* src_f32, uint32_t rows, uint32_t cols);
PackedVjQ4Dot8 pack_f32_to_vj_q4_dot8(const float* src_f32, uint32_t rows, uint32_t cols, bool apply_fwht64 = false);

// 8-row dwordx4 coalesced swizzlers for cols=320 MoE/Shared Down matrices (ZERO extra VRAM!)
// - VJ_Q4_DOT8 [experts * rows, 320]: 1280 B/group (Burst 0: 1024 B blocks 0..7; Burst 1: 256 B blocks 8..9)
// - VJ_Q8_DP4A [rows, 320]:           2560 B/group (Burst 0: 1024 B blk 0..3; Burst 1: 1024 B blk 4..7; Burst 2: 512 B blk 8..9)
std::vector<uint8_t> swizzle_8row_vj_q4_320(const PackedVjQ4Dot8& p, uint32_t rows_per_expert, uint32_t experts = 1);
std::vector<int8_t>  swizzle_8row_vj_q8_320(const PackedVjQ8& p);

// Reference CPU dequantizers (for fidelity verification & tests)
void dequantize_vj_q8(const PackedVjQ8& p, float* out_f32);
void dequantize_vj_q4_dot8(const PackedVjQ4Dot8& p, float* out_f32);

// ============================================================================
// VRAM-Aware Auto-Upgrader (Plans canonical native formats within strict VRAM cap)
// ============================================================================
class VramBudgetPlanner {
public:
    static uint64_t estimate_bytes(NativeFormat fmt, DiskQuantType disk_type, uint64_t rows, uint64_t cols, uint64_t experts = 1);
    static double   format_inst_per_byte(DiskQuantType disk_type);
    static double   native_inst_per_byte(NativeFormat fmt, DiskQuantType disk_type, bool w4a4 = false);
    static double   estimate_read_ms(uint64_t bytes, double inst_per_byte, double bw_hbm_gbs, double i_star, double hit_rate);

    // Plans per-tensor native formats to maximize gfx906 throughput inside `vram_budget_bytes` per GPU.
    static std::vector<TensorPlanDecision> plan(const std::vector<TensorPlanSpec>& specs,
                                                uint64_t vram_budget_bytes,
                                                uint64_t reserve_kv_scratch_bytes);

    // Priority 1: Roofline-guided 0/1 VRAM Knapsack solver.
    // Scores each candidate upgrade by expected_ms_saved / extra_GiB_spent using live I_star,
    // explicitly rejecting negative-ROI upgrades (e.g. bandwidth-bound IQ4_NL vocab -> VJ_Q8_DP4A).
    static std::vector<TensorPlanDecision> plan_roofline_knapsack(const std::vector<TensorPlanSpec>& specs,
                                                                  uint64_t vram_budget_bytes,
                                                                  uint64_t reserve_kv_scratch_bytes,
                                                                  const HardwareRooflineProfile& hw,
                                                                  double batch_reuse_factor = 1.0);
};

} // namespace quant
} // namespace vegajet
