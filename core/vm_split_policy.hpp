// SPDX-License-Identifier: AGPL-3.0-only
// Tensor-parallel split of one tensor, decided by its role, never by a uniform row cut:
//   * attention projections split by whole heads: attn_q / attn_gate by query heads, attn_k / attn_v by KV heads
//     (q heads follow their KV group); attn_output takes the matching query-head slice of its INPUT columns;
//   * FFN gate / up (dense, shared and routed experts) split their FF rows; the down projection takes the same FF
//     range of its input columns, so each rank's partial output is summed by the AllReduce after the block;
//   * the router (ffn_gate_inp*, exp_probs_b), the output head and the embedding are replicated: every rank needs
//     every expert's logit to pick the same top-k, and the head runs once per rank on the reduced stream;
//   * vectors (norms, biases) are replicated;
//   * every other role keeps a 32-row output cut and is reported as a TP gap (not yet a defined split).
// FF ranges are in units of lcm(32, the down projection's disk block) so the K slice of the down projection is
// block-aligned on disk. Ranges are bandwidth-proportional when weights are given (core/tp_shares.hpp).
#pragma once

#include "core/sharder.hpp"
#include "models/model_blueprints.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::vmsplit {

enum class Mode : uint8_t { Replicate, Rows, Cols };

struct Split {
    Mode mode = Mode::Replicate;
    std::vector<shard::Range> ranges;  // per rank: output rows (Rows) or input columns (Cols); empty for Replicate
    bool gap = false;                  // a role without a defined TP split (legacy 32-row cut)
    std::string why;                   // the rule that decided it
};

struct Context {
    const blueprint::Dims* dims = nullptr;
    const blueprint::Description* desc = nullptr;  // per-layer mixer: heads split only on GQA / SWA layers
    uint32_t tp = 1;
    std::vector<double> weights;  // per-rank share; empty = equal
    uint32_t ff_unit = 32;        // FF range unit (lcm of 32 and the down projections' disk block)
    uint32_t attn_out_block = 32; // disk block of the attention output projections (their K slices must align)
};

// name: canonical GGUF tensor name; rows / cols: per-expert output rows (shape[1] / experts) and shape[0].
Split split_for(const Context& c, const std::string& name, uint64_t rows, uint64_t cols, bool vector);

// Head ranges (in heads) of the query and KV heads at this TP, q following its KV group; false when the KV heads
// cannot cover the ranks (e.g. 2 KV heads at TP=3).
bool head_ranges(const Context& c, std::vector<shard::Range>* q, std::vector<shard::Range>* kv, std::string* why);
// FF ranges (rows of gate / up = input columns of down) for an FF width.
std::vector<shard::Range> ff_ranges(const Context& c, uint64_t ff);

}  // namespace vegajet::vmsplit
