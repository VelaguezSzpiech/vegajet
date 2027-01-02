#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet {
namespace compiler {

// ~15-op canonical declarative Micro-IR + lowered fused super-ops
enum class VjIrOpKind : uint16_t {
    // Canonical 15-op declarative IR
    Linear       = 0,
    RMSNorm      = 1,
    ResidualAdd  = 2,
    AllReduce    = 3,
    RoPE         = 4,
    Attention    = 5,
    SSM          = 6,
    MoERouter    = 7,
    MoEFFN       = 8,
    ActMul       = 9,
    Quantize     = 10,
    PagedKvWrite = 11,
    QkNorm       = 12,
    SharedExpert = 13,
    EmbedLookup  = 14,

    // Fused lowered ops emitted by load-time PassManager
    FusedArResRmsQuant   = 100, // AllReduce -> ResidualAdd -> RMSNorm -> Quantize (1 Wave64 DPP pass)
    FusedQkvQkNormRopeKv = 101, // QKV_Linear -> QK-Norm -> RoPE -> PagedKV_Write
    FusedMonoMoeBlock    = 102, // MoERouter + SharedExpert + Gate/Up -> LDS SiLU*Mul -> Down
};

enum class VjDType : uint8_t {
    F32 = 0,
    F16 = 1,
    I8  = 2,
    Q8  = 3, // VJ_Q8_DP4A
    Q4  = 4, // VJ_Q4_DOT8
};

struct VjTensorSym {
    uint32_t    id = 0;
    std::string name;
    bool        is_weight_or_io = false; // External VRAM/weight/IO buffer (not packed in workspace)
    uint32_t    dim_m_mult = 1;          // Symbolic batch multiplier (1 -> scales with M, 0 -> fixed size)
    uint32_t    cols = 0;                // Inner elements per token
    uint32_t    elem_bytes = 4;
    VjDType     dtype = VjDType::F32;

    // Filled by WorkspacePlanner (offset inside ONE static 2 MiB-aligned VRAM arena)
    uint64_t    arena_offset = 0;
    uint64_t    alloc_bytes  = 0;
    uint64_t    external_va  = 0;        // Used if is_weight_or_io == true
};

struct VjIrNode {
    uint32_t              id = 0;
    VjIrOpKind            op = VjIrOpKind::Linear;
    std::string           tag;
    std::vector<uint32_t> inputs;   // TensorSym IDs
    std::vector<uint32_t> outputs;  // TensorSym IDs
    uint32_t              rows = 0;
    uint32_t              cols = 0;
    uint32_t              aux0 = 0; // e.g. head_dim / num_experts / rope_pos
    float                 eps  = 1e-6f;
    bool                  eliminated = false;
};

struct VjIrGraph {
    std::string              name;
    std::vector<VjTensorSym> tensors;
    std::vector<VjIrNode>    nodes;

    uint32_t add_tensor(const std::string& name, bool is_ext, uint32_t m_mult, uint32_t cols, uint32_t elem_b, VjDType dt = VjDType::F32);
    uint32_t add_node(VjIrOpKind op, const std::string& tag,
                      std::vector<uint32_t> ins, std::vector<uint32_t> outs,
                      uint32_t rows = 0, uint32_t cols = 0, uint32_t aux0 = 0, float eps = 1e-6f);
};

// ============================================================================
// Persistent Bytecode VM Descriptor (64-byte aligned, generalized from qwen4exp_super_desc.hpp)
// Executed in ONE AQL dispatch by build/vegajet_megakernel_vm.hsaco!
// ============================================================================
enum VjVmOpcode : uint32_t {
    VM_OP_NOP               = 0,
    VM_OP_RES_RMS_QUANT     = 1, // h = res + x; y = rmsnorm(h, w, eps); quantize(y -> y_q8, y_d) [1 Wave64 DPP pass!]
    VM_OP_LINEAR_Q8_DP4A    = 2, // out[rows] = W_q8[rows, cols] . x_q8[cols] (dynamic glc/slc via flags!)
    VM_OP_ACT_MUL_QUANT     = 3, // tmp = silu(gate) * up; quantize(tmp -> q8, d)
    VM_OP_QKNORM_ROPE       = 4, // Per-head RMSNorm + RoPE in-place
    VM_OP_AR_RES_RMS_QUANT  = 5, // Push-Only Dual-BAR0 P2P AllReduce + ResidualAdd + RMSNorm + b=32 INT8 Quantize (1 DPP pass!)
};

// Descriptor flags
static constexpr uint32_t kVmFlagNonTemporalW = 1u << 0; // glc=1 slc=1 weight streaming (toggled ON when M <= M_hit)
static constexpr uint32_t kVmFlagSurgicalGlc  = 1u << 1; // Producer/consumer GLC=1 coherence across grid barrier
static constexpr uint32_t kVmFlagBarrierAfter = 1u << 2; // Lock-free grid barrier after op

struct alignas(64) VjVmOpDesc {
    uint32_t opcode;
    uint32_t flags;
    uint32_t rows;
    uint32_t cols;
    uint64_t ptr0; // e.g. x / w_qs / gate / qk_vec
    uint64_t ptr1; // e.g. res / w_ds / up / norm_w
    uint64_t ptr2; // e.g. norm_w / x_q8 / out_q8 / cos_sin
    uint64_t ptr3; // e.g. out_q8 / x_d / out_d / head_dim_aux
    uint64_t ptr4; // e.g. out_d / y_out / out_h_residual
    uint32_t aux0; // head_dim or rope_pos
    float    eps;
};
static_assert(sizeof(VjVmOpDesc) == 64, "VjVmOpDesc must be exactly 64 bytes (1 cacheline)");

struct WorkspacePlan {
    uint64_t naive_sum_bytes  = 0;
    uint64_t packed_bytes     = 0;
    uint64_t arena_2m_bytes   = 0; // Rounded up to 2 MiB-aligned VRAM arena
    uint32_t num_live_tensors = 0;
};

struct FusionStats {
    uint32_t ops_before             = 0;
    uint32_t ops_after              = 0;
    uint32_t fused_ar_res_rms_quant = 0;
    uint32_t fused_qkv_rope_kv      = 0;
    uint32_t fused_mono_moe         = 0;
};

struct CompiledGraphArtifact {
    FusionStats             fusion;
    WorkspacePlan           workspace;
    std::string             sha256_hex;
    std::vector<VjVmOpDesc> bytecode;
    bool                    jit_cache_hit = false;
    std::string             hsaco_path;
};

// Pure-C++ SHA-256 (FIPS 180-4) for deterministic graph caching & JIT specialization keys
std::string sha256_hex(const void* data, size_t len);

// Load-Time Fusion PassManager + Symbolic Workspace Interval Packer + Bytecode Emitter
class VjGraphCompiler {
public:
    // Run all 3 fusion passes on graph in-place
    static FusionStats run_fusion_passes(VjIrGraph& graph);

    // Compute exact live-interval packed offsets for symbolic batch size M into ONE 2 MiB-aligned arena
    static WorkspacePlan plan_workspace(VjIrGraph& graph, uint32_t batch_M);

    // Compute deterministic SHA-256 fingerprint of lowered graph + batch M + target arch
    static std::string fingerprint_graph(const VjIrGraph& graph, uint32_t batch_M, const std::string& arch = "gfx906");

    // Compile graph into persistent VM bytecode (resolving external_va + workspace_base_va + dynamic M_hit glc/slc!)
    static CompiledGraphArtifact compile(VjIrGraph& graph,
                                         uint32_t batch_M,
                                         uint64_t workspace_base_va,
                                         uint32_t m_hit_threshold = 2u,
                                         const std::string& jit_cache_dir = "");
};

} // namespace compiler
} // namespace vegajet
