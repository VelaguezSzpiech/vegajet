#include "asymmetric_tp.hpp"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <numeric>

namespace vegajet {
namespace sharder {

AsymmetricTpPlan plan_asymmetric_tp(uint32_t total_rows,
                                    const std::vector<double>& gpu_bw_gbs,
                                    uint32_t block_align) {
    AsymmetricTpPlan plan{};
    plan.total_rows  = total_rows;
    plan.block_align = std::max<uint32_t>(1u, block_align);
    const size_t N   = gpu_bw_gbs.size();
    if (N == 0) return plan;

    double sum_bw = 0.0, min_bw = 1e30;
    for (double bw : gpu_bw_gbs) {
        double v = std::max(1.0, bw);
        sum_bw += v;
        min_bw = std::min(min_bw, v);
    }

    // Snap strictly to b=32 block boundaries via Largest-Remainder (Hamilton) method
    const uint32_t total_blocks = total_rows / plan.block_align;
    const uint32_t tail_rows    = total_rows - total_blocks * plan.block_align;

    struct RemItem { size_t rank; double frac; };
    std::vector<uint32_t> blk_counts(N, 0u);
    std::vector<RemItem>  rems;
    rems.reserve(N);
    uint32_t assigned = 0u;

    for (size_t r = 0; r < N; ++r) {
        double exact = (static_cast<double>(total_blocks) * std::max(1.0, gpu_bw_gbs[r])) / sum_bw;
        uint32_t fl  = static_cast<uint32_t>(std::floor(exact));
        blk_counts[r] = fl;
        assigned += fl;
        rems.push_back({r, exact - static_cast<double>(fl)});
    }
    std::sort(rems.begin(), rems.end(), [](const RemItem& a, const RemItem& b) {
        if (std::fabs(a.frac - b.frac) > 1e-12) return a.frac > b.frac;
        return a.rank < b.rank;
    });
    for (size_t i = 0; assigned < total_blocks && i < N; ++i) {
        blk_counts[rems[i].rank] += 1u;
        ++assigned;
    }

    plan.ranks.resize(N);
    uint32_t off = 0u;
    double max_time_asym = 0.0;
    for (size_t r = 0; r < N; ++r) {
        uint32_t rc = blk_counts[r] * plan.block_align;
        if (r + 1 == N && tail_rows > 0u) rc += tail_rows; // preserve exact sum even if total_rows % block_align != 0
        plan.ranks[r] = RankShardDesc{
            static_cast<uint32_t>(r),
            off,
            rc,
            std::max(1.0, gpu_bw_gbs[r]) / sum_bw
        };
        off += rc;
        double t_r = (total_rows > 0u) ? (static_cast<double>(rc) / static_cast<double>(total_rows)) / std::max(1.0, gpu_bw_gbs[r]) : 0.0;
        max_time_asym = std::max(max_time_asym, t_r);
    }

    plan.symmetric_agg_bw_gbs  = static_cast<double>(N) * min_bw;
    plan.asymmetric_agg_bw_gbs = (max_time_asym > 0.0) ? (1.0 / max_time_asym) : sum_bw;
    plan.bw_recovery_pct       = (plan.symmetric_agg_bw_gbs > 0.0)
                               ? (100.0 * (plan.asymmetric_agg_bw_gbs - plan.symmetric_agg_bw_gbs) / plan.symmetric_agg_bw_gbs)
                               : 0.0;
    return plan;
}

AttentionShardPlan plan_attention_sharding(uint32_t num_q_heads,
                                           uint32_t num_kv_heads,
                                           bool is_mla,
                                           const std::vector<double>& gpu_bw_gbs) {
    AttentionShardPlan plan{};
    const size_t N = gpu_bw_gbs.size();
    if (N == 0) return plan;

    if (is_mla || N > num_kv_heads) {
        // Sequence-sharded attention with All-to-All + LSE reduction -> ZERO KV duplication!
        plan.mode = AttentionShardMode::SequenceShardedLse;
        plan.ranks.resize(N);
        for (size_t r = 0; r < N; ++r) {
            plan.ranks[r] = GqaRankSlice{static_cast<uint32_t>(r), 0u, num_q_heads, 0u, num_kv_heads, false};
        }
        return plan;
    }

    plan.mode = AttentionShardMode::HeadParallelGqa;
    // Allocate Q-heads proportionally to calibrated BW (block_align = 1)
    auto q_part = plan_asymmetric_tp(num_q_heads, gpu_bw_gbs, 1u);
    const uint32_t gqa_group = std::max<uint32_t>(1u, num_q_heads / std::max<uint32_t>(1u, num_kv_heads));

    plan.ranks.resize(N);
    for (size_t r = 0; r < N; ++r) {
        const uint32_t q_beg = q_part.ranks[r].row_offset;
        const uint32_t q_cnt = q_part.ranks[r].row_count;
        const uint32_t q_end = (q_cnt > 0u) ? (q_beg + q_cnt - 1u) : q_beg;
        const uint32_t kv_beg = q_beg / gqa_group;
        const uint32_t kv_end = (q_cnt > 0u) ? (q_end / gqa_group) : kv_beg;
        const uint32_t kv_cnt = (q_cnt > 0u) ? (kv_end - kv_beg + 1u) : 0u;
        bool boundary_rep = false;
        if (r > 0 && kv_beg <= plan.ranks[r - 1].kv_head_offset + plan.ranks[r - 1].kv_head_count - 1u) {
            boundary_rep = true;
            plan.ranks[r - 1].replicated_boundary_kv = true;
        }
        plan.ranks[r] = GqaRankSlice{static_cast<uint32_t>(r), q_beg, q_cnt, kv_beg, kv_cnt, boundary_rep};
    }
    return plan;
}

void merge_attention_lse(const float* o_a, float lse_a,
                         const float* o_b, float lse_b,
                         float* o_out, float& lse_out,
                         uint32_t head_dim) {
    const float m = std::max(lse_a, lse_b);
    const float ea = std::exp(lse_a - m);
    const float eb = std::exp(lse_b - m);
    const float denom = ea + eb;
    const float wa = ea / denom;
    const float wb = eb / denom;
    lse_out = m + std::log(denom);
    for (uint32_t d = 0; d < head_dim; ++d) {
        o_out[d] = wa * o_a[d] + wb * o_b[d];
    }
}

MoeParallelMode select_moe_parallel_mode(uint32_t batch_concurrency, uint32_t num_gpus) {
    if (num_gpus <= 1u || batch_concurrency < 16u) return MoeParallelMode::PureTP;
    return MoeParallelMode::HybridEP;
}

CollectiveRouteDecision route_collective(uint32_t num_gpus,
                                         uint64_t payload_bytes,
                                         bool has_p2p_bar0,
                                         bool is_decode_m1) {
    if (num_gpus <= 1u) {
        return {CollectivePath::CompileOutNoOp, 0u, false, "N==1 compile-out AllReduce"};
    }
    if (payload_bytes < 16384ULL) {
        return {CollectivePath::PushOnlyBar0Direct,
                is_decode_m1 ? (has_p2p_bar0 ? 1u : 0u) : 0u,
                true,
                "<16KiB 1-hop Push-Only Direct BAR0 (isolated MTYPE_UC flags)"};
    }
    if (payload_bytes < 65536ULL) {
        return {CollectivePath::PushOnlyBar0MultiWg, 0u, true,
                "16-64KiB multi-WG Push-Only BAR0 (1-fence INT8 wire)"};
    }
    return {CollectivePath::SdmaUserQueue, 1u, true,
            ">=64KiB KFD_IOC_QUEUE_TYPE_SDMA user-mode queue (signal on final chained cmd)"};
}

} // namespace sharder
} // namespace vegajet
