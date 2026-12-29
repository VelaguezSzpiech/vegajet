// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace vegajet::spine {

// Row-scaled symmetric INT8 BAR0 AllReduce packet (2x less PCIe Gen3 x8 wire traffic).
struct Int8RowPacket {
    float scale = 0.0f;            // max_abs / 127.0f
    std::vector<int8_t> values;    // length = hidden_dim
};

// Quantize one activation row (FP32) to symmetric INT8 with per-row scale.
Int8RowPacket quantize_row_int8(std::span<const float> row);

// Dequantize and accumulate TP=3 rank packets into out (length = hidden_dim).
void allreduce_tp3_int8(
    const Int8RowPacket& r0,
    const Int8RowPacket& r1,
    const Int8RowPacket& r2,
    std::span<float> out);

// Compute mean relative L2 error between FP32 reference sum and INT8 BAR0 sum.
double bar0_relative_l2_error(
    std::span<const float> ref_sum,
    std::span<const float> approx_sum);

// Confidence-gated MoE expert tail budgeting (caps Coupon Collector expert-union blowup).
struct AcceptMoEConfig {
    int min_k = 2;
    int max_k = 8;
    float cumulative_prob_mass = 0.92f;
    float tail_ratio_cutoff = 0.15f;
};

// Returns selected expert indices sorted by descending router probability.
std::vector<int> select_accept_moe_experts(
    std::span<const float> router_probs,
    const AcceptMoEConfig& cfg = {});

}  // namespace vegajet::spine
