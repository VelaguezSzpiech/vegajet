#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet {
namespace sharder {

// ============================================================================
// Priority 4: Bandwidth-Proportional Asymmetric TP Sharder
// Partitions row-/column-parallel matrices proportionally to each GPU's
// calibrated HBM2 bandwidth, snapped strictly to b=32 quant block boundaries
// via largest-remainder rounding (zero hardcoded shard bounds!).
// ============================================================================
struct RankShardDesc {
    uint32_t rank = 0;
    uint32_t row_offset = 0;
    uint32_t row_count = 0;   // strictly multiple of block_align (default 32)
    double   bw_share = 0.0;
};

struct AsymmetricTpPlan {
    uint32_t total_rows = 0;
    uint32_t block_align = 32;
    std::vector<RankShardDesc> ranks;
    double symmetric_agg_bw_gbs = 0.0;
    double asymmetric_agg_bw_gbs = 0.0;
    double bw_recovery_pct = 0.0;
};

AsymmetricTpPlan plan_asymmetric_tp(uint32_t total_rows,
                                    const std::vector<double>& gpu_bw_gbs,
                                    uint32_t block_align = 32u);

// ============================================================================
// Attention & MoE Topology Rules (Helix/Starscream vLLM RFCs #34018, #34444)
// ============================================================================
enum class AttentionShardMode : uint32_t {
    HeadParallelGqa   = 0, // Proportional Q-heads; replicate ONLY boundary-straddling KV heads
    SequenceShardedLse = 1, // TP > num_kv_heads or MLA: sequence-sharded + All-to-All + LSE merge
};

struct GqaRankSlice {
    uint32_t rank = 0;
    uint32_t q_head_offset = 0;
    uint32_t q_head_count = 0;
    uint32_t kv_head_offset = 0;
    uint32_t kv_head_count = 0;
    bool     replicated_boundary_kv = false;
};

struct AttentionShardPlan {
    AttentionShardMode mode = AttentionShardMode::HeadParallelGqa;
    std::vector<GqaRankSlice> ranks;
};

AttentionShardPlan plan_attention_sharding(uint32_t num_q_heads,
                                           uint32_t num_kv_heads,
                                           bool is_mla,
                                           const std::vector<double>& gpu_bw_gbs);

// Exact online Log-Sum-Exp (LSE) attention output combiner for SequenceShardedLse
void merge_attention_lse(const float* o_a, float lse_a,
                         const float* o_b, float lse_b,
                         float* o_out, float& lse_out,
                         uint32_t head_dim);

enum class MoeParallelMode : uint32_t {
    PureTP   = 0, // Default at low concurrency (B < 16): avoids EP stragglers (+36.9%-51.9% penalty)
    HybridEP = 1, // High concurrency (B >= 16)
};

MoeParallelMode select_moe_parallel_mode(uint32_t batch_concurrency, uint32_t num_gpus);

// ============================================================================
// Payload-Adaptive Collective Router (AllReduce / All-to-All)
// ============================================================================
enum class CollectivePath : uint32_t {
    CompileOutNoOp      = 0, // N == 1: compile-out AllReduce completely
    PushOnlyBar0Direct  = 1, // < 16 KiB decode: 1-hop Push-Only Direct BAR0 (MTYPE_UC flags, tile-pipelined)
    PushOnlyBar0MultiWg = 2, // 16 KiB .. <64 KiB: multi-WG BAR0 push + single system fence
    SdmaUserQueue       = 3, // >= 64 KiB prefill/bulk: KFD_IOC_QUEUE_TYPE_SDMA (signal on final chained cmd)
};

struct CollectiveRouteDecision {
    CollectivePath path = CollectivePath::CompileOutNoOp;
    uint32_t       wire_mode = 1; // 0=INT8, 1=FP16, 2=FP32
    bool           attach_signal_final_only = true;
    const char*    reason = "";
};

CollectiveRouteDecision route_collective(uint32_t num_gpus,
                                         uint64_t payload_bytes,
                                         bool has_p2p_bar0 = true,
                                         bool is_decode_m1 = true);

} // namespace sharder
} // namespace vegajet
