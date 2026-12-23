// SPDX-License-Identifier: AGPL-3.0-only
// Tensor-parallel split of one tensor, decided by its role, never by a uniform row cut:
//   * attention projections split by whole heads: attn_q / attn_gate by query heads, attn_k / attn_v by KV heads
//     (q heads follow their KV group); attn_output takes the matching query-head slice of its INPUT columns;
//   * GDN (gated delta net) splits by K group and the V heads each group owns: a rank takes its K groups' q and k
//     rows and its V heads' v rows of attn_qkv / attn_qkv_gate, so its row slice is SEVERAL disjoint ranges
//     (Split::pieces) rather than one; ssm_conv1d channels follow the same pieces, ssm_out takes the same V channels
//     of its input columns, attn_gate takes the V head rows, and the per-head vectors (ssm_alpha / ssm_beta /
//     ssm_beta_alpha / ssm_dt.bias / ssm_a) are split per V head as elements (Mode::Vector), not replicated;
//     ssm_norm is one gamma shared by every V head, so it is replicated;
//   * MLA splits by query head: attn_q_b / attn_k_b / attn_v_b / attn_gate rows and attn_output input columns; the
//     latent (q_a / kv_a, their norms; one shared KV head) is replicated and attn_sinks splits per head;
//   * hyper-connections, PLE, Engram and the indexer are replicated: they mix or select on the replicated stream
//     (the hc x d stream stack, the full-width per-layer input) or must pick the same keys on every rank, and none
//     of their output is summed by the block's AllReduce -- the requirement a replicated family has to meet;
//   * FFN gate / up (dense, shared and routed experts) split their FF rows; the down projection takes the same FF
//     range of its input columns, so each rank's partial output is summed by the AllReduce after the block;
//   * the router (ffn_gate_inp*, exp_probs_b), the output head and the embedding are replicated: every rank needs
//     every expert's logit to pick the same top-k, and the head runs once per rank on the reduced stream;
//   * every other role keeps a 32-row output cut and is reported as a TP gap (not yet a defined split).
// Each family above still needs exactly one reduction per block: only the column-parallel consumers (attn_output,
// ssm_out, ffn_down) write partial sums, and the block's ArTile reduces them.
// FF ranges are in units of lcm(32, the down projection's disk block) so the K slice of the down projection is
// block-aligned on disk. Ranges are bandwidth-proportional when weights are given (core/tp_shares.hpp).
#pragma once

#include "core/sharder.hpp"
#include "models/model_blueprints.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::vmsplit {

enum class Mode : uint8_t {
    Replicate = 0,  // every rank holds the whole tensor
    Rows = 1,       // output rows: each rank's slice is `ranges` (one range) or `pieces` (several, in tensor order)
    Cols = 2,       // input columns of a row-parallel consumer: the partials are summed by the block's AllReduce
    Vector = 3,     // a 1-D per-head / per-channel vector split by element (ssm_alpha, ssm_dt.bias, attn_sinks);
                    // `ranges` or `pieces` index elements of the vector
};

// Which Context unit governs a Mode::Cols split's K boundaries: the FF width (ff_unit, shared with the gate / up
// rows and their biases through ff_ranges) or the attention / SSM output heads (attn_out_block).
enum class KFamily : uint8_t { None = 0, Ff = 1, Head = 2 };

struct Split {
    Mode mode = Mode::Replicate;
    KFamily k_family = KFamily::None;  // set exactly when mode == Mode::Cols
    std::vector<shard::Range> ranges;  // per rank: one range of output rows (Rows) / input columns (Cols) / elements
                                       // (Vector); empty for Replicate
    // Per rank: several disjoint ranges, in tensor order, concatenated by the loader. A GDN rank owns its V heads one
    // group slot at a time (V head h belongs to K group h % gdn_k_groups), so its attn_qkv slice is [q | k | v(one
    // band per V slot)] and its ssm_out K slice is one band per V slot: neither is one contiguous range. Empty for a
    // single-range split, where `ranges` holds it.
    std::vector<std::vector<shard::Range>> pieces;
    bool gap = false;   // a role without a defined TP split (legacy 32-row cut)
    std::string why;    // the rule that decided it

    bool multi_range() const { return !pieces.empty(); }
    // The ranges rank `rank` owns, in tensor order: pieces[rank] when the split is multi-range, else its one range.
    // Empty for Replicate / an out-of-range rank.
    std::vector<shard::Range> of_rank(uint32_t rank) const;
};

// Expert-axis sharding keeps the entire N x K matrix for each owned expert.
inline Split expert_axis(uint32_t ranks, uint64_t rows) {
    Split s;
    s.mode = Mode::Rows;
    s.ranges.assign(ranks, shard::Range{0,rows});
    return s;
}

struct Context {
    const blueprint::Dims* dims = nullptr;
    const blueprint::Description* desc = nullptr;  // per-layer mixer: heads split only on GQA / SWA / MLA / GDN
    uint32_t tp = 1;
    std::vector<double> weights;  // per-rank share; empty = equal
    uint32_t ff_unit = 32;        // FF range unit (lcm of 32 and the down projections' disk block)
    uint32_t attn_out_block = 32; // disk block of the K-split output projections (attn_output / ssm_out): their K
                                  // slices must be whole blocks, or the uploader refuses the column slice
    // VJ_DS41_WOA_TP3 (core/ds41_woa_tp3.hpp): the grouped wo_a / wo_b geometry. woa_R != 0 arms the strip split of attn_o_a
    // (Rows) and attn_o_b (Cols); the engine sets it from TokenPlan::woa_tp3 and leaves it 0 otherwise.
    uint32_t woa_groups = 0, woa_R = 0;
};

// name: canonical GGUF tensor name; rows / cols: per-expert output rows (shape[1] / experts) and shape[0]; vector:
// a 1-D tensor (a per-head vector, a bias, a norm), whose `rows` elements are split by Mode::Vector.
Split split_for(const Context& c, const std::string& name, uint64_t rows, uint64_t cols, bool vector);

// Head ranges (in heads) of the query and KV heads at this TP, q following its KV group; false when the KV heads
// cannot cover the ranks (e.g. 2 KV heads at TP=3).
bool head_ranges(const Context& c, std::vector<shard::Range>* q, std::vector<shard::Range>* kv, std::string* why);

// FF ranges (rows of gate / up = input columns of down) for an FF width.
std::vector<shard::Range> ff_ranges(const Context& c, uint64_t ff);

// GDN heads at this TP: K groups apportioned by bandwidth (shard::split_gdn_heads), each owning exactly
// gdn_v_heads / gdn_k_groups V heads. The file stores V head h inside K group h % gdn_k_groups, so a rank's V heads
// are one contiguous band per V slot, i.e. two or more ranges (v_heads[rank]). Each K group and each V head belongs
// to exactly one rank. false + why when the geometry cannot be split: V heads not a multiple of the K groups, fewer
// K groups than ranks (a group on two ranks would have its V channels summed twice by the block AllReduce), or a
// missing GDN geometry.
struct GdnHeads {
    uint32_t n_k_groups = 0, n_v_heads = 0, k_dim = 0, v_dim = 0;
    std::vector<shard::Range> k_groups;              // per rank, in K groups
    std::vector<std::vector<shard::Range>> v_heads;  // per rank, its V head bands
};
bool gdn_heads(const Context& c, GdnHeads* out, std::string* why = nullptr);

// MLA query-head ranges at this TP, bandwidth-proportional (whole heads). The latent KV head is shared by every
// query head, so it is replicated and never split. false + why when the geometry has no head per rank.
bool mla_heads(const Context& c, std::vector<shard::Range>* q, std::string* why = nullptr);
bool mla_heads_n(const Context& c, uint32_t n_heads, std::vector<shard::Range>* q, std::string* why = nullptr);

}  // namespace vegajet::vmsplit
