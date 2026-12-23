// SPDX-License-Identifier: AGPL-3.0-only
// Rung 2a by-value kernel ABIs (host packer + device entries). Stock struct first,
// then the router weights and the policy, so the stock prefix stays bit-identical.
#pragma once
#include "vj_ds41_fitq_dot4_hdr.hip"
#include "vj_ds41_fitq_verify.hpp"
#include "vj_ds41_fitq_dynk.hpp"

namespace fitq_dynk {
// Extended by-value ABIs: stock struct first, then the router weights and policy.
struct alignas(8) GuArgs {
    fitq_hdr::GuArgs base;       // 88 B, unchanged stock layout
    uint64_t weights;            // router FP32 [6]
    Policy policy;
};
static_assert(sizeof(GuArgs) == 112 && offsetof(GuArgs, weights) == 88 && offsetof(GuArgs, policy) == 96);
struct alignas(8) BridgeArgs {
    fitq_verify::GuBridge base;  // 40 B
    uint64_t ids, weights;
    U experts, reserved;
    Policy policy;
};
static_assert(sizeof(BridgeArgs) == 80 && offsetof(BridgeArgs, ids) == 40 && offsetof(BridgeArgs, policy) == 64);
struct alignas(8) DownArgs {
    fitq_hdr::RoutedArgs base;   // 72 B
    uint64_t weights;
    Policy policy;
};
static_assert(sizeof(DownArgs) == 96 && offsetof(DownArgs, weights) == 72 && offsetof(DownArgs, policy) == 80);
inline constexpr char kGuSymbol[] = "vj_ds41_fitq_t3_gu_dynk";
inline constexpr char kGuObject[] = "vj_ds41_fitq_dynk_gu.hsaco";
inline constexpr char kBridgeSymbol[] = "vj_ds41_fitq_gu_bridge_dynk";
inline constexpr char kBridgeObject[] = "vj_ds41_fitq_dynk_bridge.hsaco";
inline constexpr char kDownSymbol[] = "vj_ds41_fitq_down_h128_dynk";
inline constexpr char kDownObject[] = "vj_ds41_fitq_dynk_down.hsaco";
inline constexpr char kRawDownSymbol[] = "vj_ds41_fitq_raw_down_h128_dynk";
inline constexpr char kRawDownObject[] = "vj_ds41_fitq_dynk_raw_down.hsaco";
} // namespace fitq_dynk
