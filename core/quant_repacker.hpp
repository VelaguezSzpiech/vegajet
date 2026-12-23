// SPDX-License-Identifier: AGPL-3.0-only
// Universal GGUF -> gfx906 repacker: "many formats on disk, three native formats in VRAM".
//
//  * Pluggable CPU block decoders (ggml type id -> decode to FP32), bit-exact with the ggml reference.
//  * Packers into VJ_Q8_DP4A, VJ_Q4_DOT8 (optional FWHT-64 rotation) and VJ_IQ_PACKED (lossless split planes).
//  * Roofline 0/1 VRAM knapsack that scores upgrades by ms saved per extra GiB and rejects negative ROI.
//  * TCC L2 anti-camping row layout (static XOR tile swizzle or odd-256B row padding).
#pragma once

#include "core/ggml_types.hpp"

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace vegajet::quant {

// =================================================================================================
// Formats
// =================================================================================================
enum class NativeFormat : uint32_t {
    VJ_Q8_DP4A = 0,    // ~8.5 bpw: int8 qs + FP16 scale per 32 (v_dot4_i32_i8), rows 16-byte aligned
    VJ_Q4_DOT8 = 1,    // ~4.5 bpw: 8 signed nibbles per uint32 + FP16 scale per 32 (v_dot8_i32_i4)
    VJ_IQ_PACKED = 2,  // disk bpw: lossless split-plane (scale / sign / index) re-layout of sub-4-bit blocks
    VJ_Q2_DOT8 = 4,
    VJ_Q3_DOT8 = 5,
    VJ_Q4_A8 = 3,      // ~5.0 bpw: unsigned 4-bit nibbles (low=0..15, high=16..31) + packed FP16 (d,m) per 32, TCC anti-camping on qs & dm
};
const char* native_format_name(NativeFormat f);

// Disk types are ggml type ids. Note: the llama.cpp "IQ3_XS" file type stores IQ3_S (id 21) tensors.
using DiskQuantType = GgmlType;

enum class TensorRole : uint32_t {
    DenseProj = 0,     // attention / GDN projections, dense FFN
    SharedExpert = 1,  // MoE shared expert
    VocabHead = 2,     // output projection / token embedding
    MtpDraft = 3,      // speculative draft / MTP layer
    RoutedMoE = 4,     // routed expert trunk (read rate = hit_rate)
    Other = 5,         // norms, gates, small vectors (kept F32/F16 on device)
};

// =================================================================================================
// Scalar helpers
// =================================================================================================
float fp16_to_f32(uint16_t h);
uint16_t f32_to_fp16(float f);
float bf16_to_f32(uint16_t b);
float fp8_e4m3_to_f32(uint8_t b);
void fwht64_inplace(float* x64);  // orthonormal 64-point Walsh-Hadamard (self-inverse)

// =================================================================================================
// Pluggable decoder registry
// =================================================================================================
// Decodes `n_elems` (multiple of block_elems) consecutive elements of `type` from `src` into `dst`.
using BlockDecodeFn = void (*)(const uint8_t* src, float* dst, uint64_t n_elems);

struct FormatInfo {
    uint32_t block_elems = 1;
    uint32_t block_bytes = 4;
    BlockDecodeFn decode = nullptr;
    const char* name = "UNKNOWN";
};

class DecoderRegistry {
public:
    static DecoderRegistry& instance();
    void register_format(DiskQuantType type, const FormatInfo& info);
    const FormatInfo* find(DiskQuantType type) const;
    bool supports(DiskQuantType type) const { return find(type) != nullptr; }
    std::vector<DiskQuantType> types() const;
    // Bytes of one row of `cols` elements (0 if unsupported or not block aligned).
    uint64_t row_bytes(DiskQuantType type, uint64_t cols) const;
    bool decode_row_f32(DiskQuantType type, const uint8_t* src, float* dst, uint64_t cols) const;

private:
    DecoderRegistry();
    std::unordered_map<uint32_t, FormatInfo> formats_;
};

// =================================================================================================
// Native packed tensors
// =================================================================================================
struct PackedVjQ8 {
    uint32_t rows = 0, cols = 0;   // cols multiple of 32
    std::vector<int8_t> qs;        // [rows * cols]
    std::vector<uint16_t> ds;      // [rows * cols/32] FP16
    size_t total_bytes() const { return qs.size() + ds.size() * 2; }
};

struct PackedVjQ4Dot8 {
    uint32_t rows = 0, cols = 0;   // cols multiple of 32 (64 when fwht64)
    bool fwht64 = false;
    std::vector<uint32_t> qs;      // [rows * cols/8], nibble k of word w = element 8w+k, range [-7, 7]
    std::vector<uint16_t> ds;      // [rows * cols/32] FP16
    size_t total_bytes() const { return qs.size() * 4 + ds.size() * 2; }
};

struct PackedVjQ4A8 {
    uint32_t rows = 0, cols = 0;          // cols multiple of 32
    uint32_t qs_row_stride_bytes = 0;     // odd-256B TCC stride for qs plane (bytes)
    uint32_t dm_row_stride_u32 = 0;       // odd-256B TCC stride for dm plane (uint32_t elems, bytes = *4)
    std::vector<uint8_t>  qs;             // [rows * qs_row_stride_bytes], low=0..15, high=16..31
    std::vector<uint32_t> dm;             // [rows * dm_row_stride_u32], fp16(d) | (fp16(m) << 16)
    size_t total_bytes() const { return qs.size() + dm.size() * 4; }
    size_t real_read_bytes() const { return static_cast<size_t>(rows) * (cols / 2u + (cols / 32u) * 4u); }
};

// Zero-LUT affine formats. Row-major blocks of 32; Q2: 2 words, Q3: 3 words.
// i -> low word i/16, bits 4*((i%16)/2)+2*(i%2).
// Q3 word 2: bit 4*((i%16)/2)+2*(i/16)+(i%2). Each stripe
// occupies one bit position across the eight nibbles (not a contiguous byte).
// Four zero guard words at end permit 16-byte vector loads of the final block.
// dm = fp16(scale) | fp16(zero_point)<<16, per 64/128 weights;
// dequant = scale*(unsigned_code-zero_point). Zero point is fractional.
struct PackedVjSub4 {
    NativeFormat format = NativeFormat::VJ_Q2_DOT8;
    uint32_t rows = 0, cols = 0, group = 64;
    bool tcc_xor = false; // XOR layout expands metadata to one word per block32
    std::vector<uint32_t> qs, dm;
    size_t total_bytes() const { return (qs.size()+dm.size())*4; }
};
// Typed condition: finite, well-formed weights whose per-group affine metadata (FP16 scale or zero point) is not
// representable. It is a property of the values, not of the input's validity, so a caller that rescaled the weights
// (an RMSNorm gamma fold) may treat it as "this rescaling is not representable" and fall back. Every malformed-input
// failure (no decoder, row decode, geometry, non-finite source) stays a plain std::invalid_argument. Derives from
// std::invalid_argument, so existing handlers and the message are unchanged.
class Sub4MetadataRangeError : public std::invalid_argument {
public:
    using std::invalid_argument::invalid_argument;
};
PackedVjSub4 pack_f32_to_vj_sub4(const float*, uint32_t rows, uint32_t cols,
                               NativeFormat, uint32_t group = 64);
PackedVjSub4 pack_f16_to_vj_sub4(const uint16_t*, uint32_t rows, uint32_t cols,
                               NativeFormat, uint32_t group = 64);
uint32_t sub4_code(const PackedVjSub4&, size_t index);
void dequantize_vj_sub4(const PackedVjSub4&, float*);
// Load-time sub-4 transcode (Q3_DOT8 -> Q2_DOT8, same group-64 affine layout, no rotation): decode the source
// codes back to FP32 and re-pack the target lattice. Also the planar-bank twin used by the DS41 uploader: each
// expert slab is `rows` x `cols`, code plane carries (or omits) four trailing zero guard words per expert and the
// metadata plane is rows x cols/group words; output is always the guarded planar layout the engine row-interleaves.
PackedVjSub4 transcode_vj_sub4(const PackedVjSub4& src, NativeFormat dst);
PackedVjSub4 transcode_vj_sub4_q3_to_q2(const PackedVjSub4& src);
// In-place single slab for use inside an expert loader worker. On error the image may be partially written.
bool transcode_planar_expert_q3_to_q2(std::vector<uint8_t>& image, uint64_t& meta_off, uint32_t rows,
                                      uint32_t cols, uint32_t group, std::string* why);
bool transcode_planar_bank_q3_to_q2(const uint8_t* src_codes, size_t src_codes_bytes, const uint8_t* src_meta,
                                    size_t src_meta_bytes, uint32_t experts, uint32_t rows_per_expert, uint32_t cols,
                                    uint32_t group, std::vector<uint8_t>* out_codes, std::vector<uint8_t>* out_meta,
                                    std::string* why);
// x: consecutive signed int4 codes represented as int8, scale per block32.
// Integer dot and sum, then affine epilogue. Output [M,rows].
void gemv_vj_sub4(const PackedVjSub4&, const int8_t* x, const float* scales,
                  float* y, uint32_t M = 1);

// --- VJQ3_DOT8 / VJQ2_DOT8 format plumbing (layout: docs/specs/VJQ_SUB4.md) -------------------------
// Codes: `bits` uint32 words per 32 weights (Q3: 3, Q2: 2). Metadata: one word per `group` (64 or 128)
// weights = FP16 scale | FP16 zero point << 16; with the XOR tile swizzle one word per 32 weights, because
// the permutation has to be materialisable per block. Four zero guard words close the code plane.
// These are inline so metadata-only planners can size a plan without pulling the repacker into their target.
inline uint32_t sub4_bits(NativeFormat f) {
    if (f == NativeFormat::VJ_Q2_DOT8) return 2;
    if (f == NativeFormat::VJ_Q3_DOT8) return 3;
    throw std::invalid_argument("sub4 format must be Q2/Q3 DOT8");
}
// 3.5 / 2.5 bits per weight; 4.0 / 3.0 with the per-block XOR metadata expansion.
inline double sub4_bpw(NativeFormat f, bool tcc_xor = false) {
    const double codes = sub4_bits(f) * 4.0 / 32.0;
    return 8.0 * (codes + (tcc_xor ? 4.0 / 32.0 : 4.0 / 64.0));
}
// The sub4 metadata group the engine packs with (the layout default). A 128 group is only a coarser variant
// (half the metadata, double the step), so it is never chosen automatically.
inline constexpr uint32_t kSub4Group = 64;
// kSub4Group when the row is kSub4Group-aligned; 0 = cannot be packed.
inline uint32_t sub4_group_for(uint64_t rows, uint64_t cols) {
    return rows && cols && cols % kSub4Group == 0 ? kSub4Group : 0u;
}
// K unit of a native image: the column granularity at which a K slice of a `fmt` image built from `disk`
// rows is byte-identical to the same columns of the whole-row image, so a TP K split must cut on multiples
// of it. VJ_IQ_PACKED streams disk blocks as stored; the sub4 tiers quantise per kSub4Group decoded values;
// every other repacked target quantises per 32 values. 0 = no CPU decoder for an IQ-packed source.
// The one source of K-slice and sub4 group geometry for the planner, the slice check and the repacker.
inline uint32_t native_k_unit(NativeFormat fmt, DiskQuantType disk) {
    if (fmt == NativeFormat::VJ_Q2_DOT8 || fmt == NativeFormat::VJ_Q3_DOT8) return kSub4Group;
    if (fmt == NativeFormat::VJ_IQ_PACKED) {
        const FormatInfo* fi = DecoderRegistry::instance().find(disk);
        if (!fi || !fi->block_elems) return 0;
        uint32_t a = 32, b = fi->block_elems;  // lcm(32, block) without <numeric> in this header
        while (b) { const uint32_t r = a % b; a = b; b = r; }
        return 32 / a * fi->block_elems;
    }
    return 32;
}
// Bytes of one row of codes plus its metadata share (the guard words belong to the whole tensor).
inline uint64_t sub4_row_bytes(NativeFormat f, uint64_t cols, uint32_t group = 64, bool tcc_xor = false) {
    if (!cols || (group != 64 && group != 128) || cols % group || cols % 32) return 0;
    return cols / 32 * sub4_bits(f) * 4 + (tcc_xor ? cols / 32 : cols / group) * 4;
}
// Whole packed tensor, guard words included: equals PackedVjSub4::total_bytes().
inline uint64_t sub4_tensor_bytes(NativeFormat f, uint64_t rows, uint64_t cols, uint32_t group = 64,
                                  bool tcc_xor = false) {
    const uint64_t row = sub4_row_bytes(f, cols, group, tcc_xor);
    return row && rows ? rows * row + 16 : 0; // four zero guard words after the code plane
}
// Disk types a sub-4-bit encoding can be built from: exactly the set with a CPU block decoder
// (core/quant_repacker.cpp DecoderRegistry; tests/test_sub4_quality.cpp cross-checks this list).
inline bool sub4_source_supported(DiskQuantType t) {
    switch (t) {
        case DiskQuantType::F32: case DiskQuantType::F16: case DiskQuantType::BF16:
        case DiskQuantType::F8_E4M3: case DiskQuantType::Q8_0: case DiskQuantType::Q8_1:
        case DiskQuantType::Q6_K: case DiskQuantType::Q5_0: case DiskQuantType::Q5_1:
        case DiskQuantType::Q5_K: case DiskQuantType::Q4_0: case DiskQuantType::Q4_1:
        case DiskQuantType::Q4_K: case DiskQuantType::IQ4_NL: case DiskQuantType::IQ4_XS:
        case DiskQuantType::Q3_K: case DiskQuantType::Q2_K: case DiskQuantType::Q2_0:
        case DiskQuantType::IQ3_XXS: case DiskQuantType::IQ3_S: case DiskQuantType::IQ2_XXS:
        case DiskQuantType::IQ2_XS: case DiskQuantType::IQ2_S: return true;
        case DiskQuantType::Q8_K: case DiskQuantType::IQ1_S: case DiskQuantType::IQ1_M:
        case DiskQuantType::I8: case DiskQuantType::I16: case DiskQuantType::I32:
        case DiskQuantType::I64: case DiskQuantType::F64: case DiskQuantType::TQ1_0:
        case DiskQuantType::TQ2_0: case DiskQuantType::MXFP4: case DiskQuantType::NVFP4:
        case DiskQuantType::Q1_0: case DiskQuantType::COUNT: return false;
    }
    return false;
}
// Disk rows -> FP32 (bit-exact DecoderRegistry row decode) -> sub-4-bit pack. Throws std::invalid_argument
// when the source has no CPU decoder, the row is not block aligned or `cols` is not a multiple of `group`.
PackedVjSub4 repack_to_vj_sub4(DiskQuantType, const uint8_t* src, uint32_t rows, uint32_t cols,
                               NativeFormat, uint32_t group = 64);
// FP32 reference dot product of one row against `x` (double accumulation, no activation quantization).
double dot_row_vj_sub4(const PackedVjSub4&, uint64_t row, const float* x);
// Physical block mapping is involutive; requires complete 16-block tiles.
PackedVjQ4A8 repack_tcc_xor(const PackedVjQ4A8&);
PackedVjSub4 repack_tcc_xor(const PackedVjSub4&);
uint32_t sub4_dot8_bits(); // VEGAJET_SUB4_DOT8=q2|q3, otherwise off
bool tcc_xor_enabled(); // VEGAJET_TCC_XOR=1
enum class MiloStorage { Fp16, Int3 };
struct MiloResidual {
    uint32_t rows = 0, cols = 0, rank = 0;
    MiloStorage storage = MiloStorage::Fp16;
    std::vector<uint16_t> u, v; // row-major [rows,rank], [rank,cols], fp16
    std::vector<uint32_t> u3, v3; // contiguous signed INT3, per-row scales
    std::vector<float> us, vs;
    size_t total_bytes() const { return (u.size()+v.size())*2 + (u3.size()+v3.size()+us.size()+vs.size())*4; }
};
bool milo_enabled(); // VEGAJET_MILO=1, default off; explicit offline opt-in
MiloResidual fit_milo(const float* original, const PackedVjSub4&, uint32_t rank = 16,
                      uint32_t iterations = 24, MiloStorage storage = MiloStorage::Fp16);
float milo_factor(const MiloResidual&, bool u, size_t index);
void apply_milo(const MiloResidual&, const float* x, float* y); // adds U@(V@x)

enum class IqPlane : uint8_t { Scale = 0, Sign = 1, Index = 2 };

struct IqSegment { uint16_t offset; uint16_t bytes; IqPlane plane; };

struct PackedVjIq {
    DiskQuantType orig_type = DiskQuantType::IQ3_XXS;
    uint32_t rows = 0, cols = 0;
    std::vector<uint8_t> scale_plane, sign_plane, index_plane;
    size_t total_bytes() const { return scale_plane.size() + sign_plane.size() + index_plane.size(); }
};

// Byte segments of one disk block assigned to planes (covers the block exactly once).
std::vector<IqSegment> iq_block_segments(DiskQuantType t);

PackedVjQ8 pack_f32_to_vj_q8(const float* src, uint32_t rows, uint32_t cols);
PackedVjQ4Dot8 pack_f32_to_vj_q4_dot8(const float* src, uint32_t rows, uint32_t cols, bool fwht64 = false);
PackedVjQ4A8 pack_f32_to_vj_q4_a8(const float* src, uint32_t rows, uint32_t cols, bool tcc_pad_dm = true);
// Disk rows -> native. Q8_0 -> Q8 and Q2_0 -> Q8/Q4 are lossless fast paths (no requantization).
PackedVjQ8 repack_to_vj_q8(DiskQuantType t, const uint8_t* src, uint32_t rows, uint32_t cols);
PackedVjQ4Dot8 repack_to_vj_q4_dot8(DiskQuantType t, const uint8_t* src, uint32_t rows, uint32_t cols,
                                    bool fwht64 = false);
PackedVjQ4A8 repack_to_vj_q4_a8(DiskQuantType t, const uint8_t* src, uint32_t rows, uint32_t cols,
                                bool tcc_pad_dm = true);
// One row of an already-decoded f32 window -> native planes, exactly as the frozen runner's upload code
// quantizes it (models/ornith/ornith_gpu.cpp:507-530 for q4a8, 645-656 for q8; verbatim float ops, so callers
// must build with -ffp-contract=off). `q4a8_qs_row` holds qs_stride bytes (only cols/2 are written),
// `q8_qs_row` holds qs_stride int8 codes (only cols are written); `dm` holds cols/32 words, `ds` cols/32 fp16.
void quantize_q4a8_row(const float* row, uint8_t* qs_row, uint32_t* dm, uint32_t cols);
void quantize_q8_row(const float* row, int8_t* qs_row, uint16_t* ds, uint32_t cols);

// Checked forward: exact source extent and representable nonempty shape required;
// failure leaves out unchanged. The legacy overload cannot verify source extent.
bool repack_to_vj_iq_checked(DiskQuantType t, const uint8_t* src, size_t src_bytes,
                             uint64_t rows, uint64_t cols, PackedVjIq& out);
PackedVjIq repack_to_vj_iq(DiskQuantType t, const uint8_t* src, uint32_t rows, uint32_t cols);

void dequantize_vj_q8(const PackedVjQ8& p, float* out);
void dequantize_vj_q4_dot8(const PackedVjQ4Dot8& p, float* out);
void dequantize_vj_q4_a8(const PackedVjQ4A8& p, float* out);
// Malformed or empty IQ images return an empty inverse; dequantize leaves output untouched.
// Nonempty images require complete rows and exact plane lengths for the registered disk schema.
// Checked variant requires capacity in float elements; failure leaves output untouched.
bool dequantize_vj_iq_checked(const PackedVjIq& p, float* out, size_t out_elements);
// Reconstruct once, validate before allocating decoded output, and swap only on success.
bool dequantize_vj_iq_checked(const PackedVjIq& p, std::vector<float>& out);
void dequantize_vj_iq(const PackedVjIq& p, float* out);
std::vector<uint8_t> unpack_vj_iq_to_disk(const PackedVjIq& p);  // exact inverse of repack_to_vj_iq

// =================================================================================================
// Hardware roofline + 0/1 VRAM knapsack
// =================================================================================================
struct GpuRooflineInfo {
    std::string id;              // PCI BDF or free-form device label
    std::string unique_id;       // 16-char lowercase hex hardware unique_id (optional)
    uint32_t n_cu = 60;
    double sclk_ghz = 1.725;
    double mclk_mhz = 1000.0;
    double bw_hbm_gbs = 800.0;   // sustained streaming bandwidth
    double power_cap_w = 225.0;
    double eta = 0.55;           // sustained VALU issue efficiency
    // I* = (n_cu * 64 * f_sclk * eta) / BW_hbm  [VALU instructions per byte at the roofline ridge],
    // divided by the batch reuse factor (tokens verified per weight read).
    double i_star(double reuse_factor = 1.0) const;
};

struct HardwareRooflineProfile {
    std::vector<GpuRooflineInfo> gpus;
    double min_i_star(double reuse_factor = 1.0) const;
    static std::string default_cache_path();  // $HOME/.config/vegajet/hw_profile.json
    static bool load_json(const std::string& path, HardwareRooflineProfile& out);
    static bool save_json(const std::string& path, const HardwareRooflineProfile& p);
};

struct TensorPlanSpec {
    std::string name;
    DiskQuantType disk_type = DiskQuantType::F16;
    TensorRole role = TensorRole::DenseProj;
    uint64_t rows = 0, cols = 0, experts = 1;
    double hit_rate = 1.0;   // fraction of the tensor read per token (routed MoE: k/n_expert)
    bool prefer_w4a4 = false;
};

struct TensorPlanDecision {
    std::string name;
    NativeFormat target_format = NativeFormat::VJ_IQ_PACKED;
    bool use_fwht64 = false;
    uint64_t estimated_vram_bytes = 0;
    double expected_ms_saved = 0.0;
    double roi_ms_per_gib = 0.0;
    bool rejected_negative_roi = false;
};

class VramBudgetPlanner {
public:
    static uint64_t estimate_bytes(NativeFormat fmt, DiskQuantType disk, uint64_t rows, uint64_t cols,
                                   uint64_t experts = 1);
    // Decode cost model: VALU instructions per weight byte for each disk / native format.
    static double format_inst_per_byte(DiskQuantType disk);
    static double native_inst_per_byte(NativeFormat fmt, DiskQuantType disk, bool w4a4 = false);
    // ms to stream `bytes` at bw, inflated by max(1, ipb / I*) when decode is VALU-bound, times hit rate.
    static double estimate_read_ms(uint64_t bytes, double inst_per_byte, double bw_gbs, double i_star,
                                   double hit_rate);
    // Pass 1: minimal-footprint baseline (8-bit/float disk -> Q8, Q4_0/Q4_1/Q4_K -> Q4, everything else -> IQ_PACKED).
    // Pass 2: one best positive-ROI upgrade candidate per tensor; negative ROI candidates are flagged.
    // Pass 3: 0/1 knapsack by ROI density (ms saved / extra GiB) within vram_budget - reserve.
    static std::vector<TensorPlanDecision> plan_roofline_knapsack(const std::vector<TensorPlanSpec>& specs,
                                                                  uint64_t vram_budget_bytes,
                                                                  uint64_t reserve_bytes,
                                                                  const HardwareRooflineProfile& hw,
                                                                  double batch_reuse_factor = 1.0);
};

// =================================================================================================
// Role + disk-format routing
// =================================================================================================
// ops/universal_support settles one coarse decision for the whole artifact (dense / shared expert /
// MTP / LM head -> VJ_Q8_DP4A, routed MoE -> VJ_Q4_DOT8 when the routed set fits, else
// VJ_IQ_PACKED) and sizes it with estimate_bytes. This entry point is the layer inside the repacker:
// it decides the same thing per tensor, states the rule it applied, reports what the image costs and
// REFUSES a pair it cannot represent instead of silently requantising the disk tensor.
//
// Policy, applied in this order:
//  1. the disk type needs a CPU block decoder (core DecoderRegistry) and a row that is block aligned
//     and a multiple of the 32-value quant block; otherwise the pair is refused by name;
//  2. TensorRole::Other (norms, gates, small vectors) keeps its F32/F16 form on device and has no
//     native projection format, so it is refused rather than forced into one;
//  3. dense roles bind exactly one op (GemvQ8Dp4a), so VJ_Q8_DP4A is the only candidate. RoutedMoE
//     uses VJ_Q4_DOT8 and falls back to VJ_IQ_PACKED only when the budget does not admit it: the
//     routed choice is global by contract (ops/universal_support.cpp), so this function never
//     invents a per-layer mix - a caller routing routed experts keeps one answer for all of them;
//  4. RouteRequest::require_lossless drops every candidate that would requantise the disk tensor.
//     When nothing survives, the decision is RouteStatus::Refused and `reason` names the disk type,
//     the candidate and the size, so the caller widens the budget or accepts the requantisation
//     explicitly instead of discovering it later as accuracy loss.
enum class RouteStatus : uint32_t {
    Routed = 0,
    Refused = 1,
};

struct RouteRequest {
    TensorRole role = TensorRole::DenseProj;
    DiskQuantType disk = DiskQuantType::F16;
    uint64_t rows = 0, cols = 0;
    uint64_t vram_budget_bytes = 0;  // 0 = unbounded
    bool require_lossless = false;   // refuse any candidate that requantises the disk tensor
};

struct RouteDecision {
    RouteStatus status = RouteStatus::Refused;
    NativeFormat format = NativeFormat::VJ_Q8_DP4A;
    bool lossless = false;    // target holds the disk blocks bit-exactly (no requantisation)
    uint64_t vram_bytes = 0;  // estimate_bytes(format, disk, rows, cols)
    bool fits_budget = false;
    std::string reason;       // always filled: the rule that chose the format, or why nothing fits
    bool ok() const { return status == RouteStatus::Routed; }
};

// Bit-exact transcodes only: Q8_0/Q2_0 -> VJ_Q8_DP4A and Q4_0/Q2_0 -> VJ_Q4_DOT8 (the fast paths of
// repack_to_vj_q8 / repack_to_vj_q4_dot8), and every disk type with block traits -> VJ_IQ_PACKED,
// whose scale / sign / index segments partition the block byte for byte.
bool native_represents_losslessly(NativeFormat fmt, DiskQuantType disk);

RouteDecision route_native_format(const RouteRequest& req);

// =================================================================================================
// Load-time NaN-scale guard (permanent)
// =================================================================================================
// A non-finite FP16 scale in a packed plane poisons all 32 values of its block; the NaNs then survive
// to the sampler, which drops them silently, so the failure shows up as accuracy loss far from the
// tensor that caused it. The guard scans every scale word the repacker produces, zeroes the packed
// word (a zero scale contributes nothing, exactly like an all-zero block) and reports the count with
// the exact tensor name. It runs at load time, before any upload.
//
// Reuse note: core/quant_repacker.cpp already rejects non-finite *input* weights
// (pack_f32_to_vj_sub4, "nonfinite sub4 weight") and core/fp_oracles.cpp classifies inf/NaN bit
// patterns, but neither inspects packed FP16 scale planes after a transcode, which is the failure
// guarded here. There is one guard, not two: core/quant_registry calls it from
// UnpackerRegistry::convert, and loaders call guard_native_tensor for the converted tensor.
struct ScaleGuardReport {
    std::string tensor;           // exact tensor name from the artifact
    TensorRole role = TensorRole::Other;
    uint64_t words_scanned = 0;
    uint64_t poisoned_words = 0;  // words holding at least one non-finite FP16 field
    uint64_t zeroed_words = 0;
    bool clean() const { return poisoned_words == 0; }
    std::string describe() const;
};

// Plain FP16 d plane (PackedVjQ8::ds, PackedVjQ4Dot8::ds): zeroes every non-finite word.
uint64_t guard_fp16_scales(uint16_t* words, uint64_t count, ScaleGuardReport* report);
// Interleaved word (PackedVjQ4A8::dm, PackedVjSub4::dm): fp16(scale) low half, fp16(zero) high half.
// Zeroes the whole word when either half is non-finite, so the block dequantises to zero.
uint64_t guard_fp16_scale_pairs(uint32_t* words, uint64_t count, ScaleGuardReport* report);
// Strided FP16 d plane (VJ_IQ_PACKED scale plane): the leading d word of every block sits `stride` bytes
// after the previous one, so the words are not contiguous. Zeroes every non-finite word.
uint64_t guard_fp16_scales_strided(uint8_t* base, uint64_t count, uint64_t stride, ScaleGuardReport* report);

ScaleGuardReport guard_scales(PackedVjQ8& t, TensorRole role, const std::string& tensor);
ScaleGuardReport guard_scales(PackedVjQ4Dot8& t, TensorRole role, const std::string& tensor);
ScaleGuardReport guard_scales(PackedVjQ4A8& t, TensorRole role, const std::string& tensor);
ScaleGuardReport guard_scales(PackedVjSub4& t, TensorRole role, const std::string& tensor);

// =================================================================================================
// TCC L2 anti-camping layout (16 channels x 256 B interleave)
// =================================================================================================
enum class TccLayoutMode : uint32_t {
    NaturalOdd256 = 0,   // row stride already an odd number of 256 B tiles
    XorTileSwizzle = 1,  // >= 16 tiles and a multiple of 16: phys_tile = k_tile ^ (row & 15), zero extra VRAM
    PadOdd256 = 2,       // otherwise pad the stride to the next odd tile count (gcd(16, tiles) == 1)
};

struct TccRowLayout {
    TccLayoutMode mode = TccLayoutMode::NaturalOdd256;
    uint32_t raw_row_bytes = 0;
    uint32_t stride_bytes = 0;
    uint32_t tiles_per_row = 0;
};

constexpr uint32_t kTccChannels = 16u;
constexpr uint32_t kTccTileBytes = 256u;

TccRowLayout select_tcc_layout(uint32_t raw_row_bytes);
// Odd-256B padded TCC layout (never selects XorTileSwizzle): guarantees gcd(16, tiles) == 1 (16/16 channel spread)
// for linear-addressed weight and scale planes (qs, dm, ds).
TccRowLayout select_tcc_odd256_layout(uint32_t raw_row_bytes);
std::vector<uint8_t> pack_tcc_deswizzled(const uint8_t* src, uint32_t rows, const TccRowLayout& layout);
std::vector<uint8_t> unpack_tcc_deswizzled(const uint8_t* swz, uint32_t rows, const TccRowLayout& layout);
// Distinct TCC channels hit by logical tile `logical_tile` across the first `rows` rows (16 is ideal).
uint32_t tcc_channel_spread_count(uint32_t rows, const TccRowLayout& layout, uint32_t logical_tile = 0);

} // namespace vegajet::quant
