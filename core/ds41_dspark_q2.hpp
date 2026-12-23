// SPDX-License-Identifier: AGPL-3.0-only
// Plasm DSpark opt-in levers (all default OFF / conservative):
//   * VJ_DS41_DSPARK_HEAD_Q2=1: at load time build a zero-LUT VJ_Q2_DOT8 (group 64, no FWHT) copy of the
//     global LM head rows for the DSpark draft head only (full TP=3 vocab, ~43k rows/rank, ~68 MiB/rank).
//     The target verify head keeps its original lossless image untouched.
//   * VJ_DS41_DSPARK_W4_MTP=1: transcode the mtp.0/1/2 verbatim FP8 attention projections (wq_a, wkv, wo_a)
//     and mtp.0.main_proj to the two-plane VJ_Q4_DOT8 image at upload time and drop the source FP8 buffers.
//   * VEGAJET_DSPARK_MAX_EXPERTS=2 (default 3 = off): cap DSpark mtp.0/1/2 routed experts to 2, emitting the
//     trailing slot id=-1 / weight=0 and renormalising the kept two weights to route_scale; backbone untouched.
//   * VJ_DS41_DSPARK_Q2_EXPERTS=1: transcode mtp.0/1/2 routed experts (w1/w2/w3) from Recipe D VJ_Q3_DOT8 to
//     zero-LUT VJ_Q2_DOT8 (group 64, no FWHT, freeing Q3 bytes) and dispatch the gated vj_ds41_k7_q2 path for mtp
//     only; target verification / backbone layers stay on their original lossless images.
//
// Pure header: shared by the lowering, the converted-pack binder, the weight streamer and the CPU tests.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace vegajet::ds41_dspark_q2 {

inline constexpr const char* kHeadQ2Env = "VJ_DS41_DSPARK_HEAD_Q2";
inline constexpr const char* kW4MtpEnv = "VJ_DS41_DSPARK_W4_MTP";
inline constexpr const char* kDsparkMaxExpertsEnv = "VEGAJET_DSPARK_MAX_EXPERTS";
inline constexpr const char* kQ2ExpertsEnv = "VJ_DS41_DSPARK_Q2_EXPERTS";
// VJ_DS41_HEAD_Q2_SCREEN=1 (opt-in, default OFF): two-stage lossless 2-bit screening LM head for the
// target LM head (Raw M=1 and M=4..6 target verify). Stage 1 runs the gated VJ_Q2_DOT8 head and emits
// top-256 candidates per position; stage 2 re-scores only those 256 rows against the exact VJ_Q4_DOT8 /
// FP16 head and folds the 8-byte BAR0 tropical argmax.
inline constexpr const char* kHeadQ2ScreenEnv = "VJ_DS41_HEAD_Q2_SCREEN";
inline constexpr uint32_t kHeadQ2Group = 64u;
inline constexpr uint32_t kHeadQ2ScreenTopK = 256u;
inline constexpr uint32_t kQ2ExpertsGroup = 64u;
inline constexpr uint32_t kDsparkDefaultMaxExperts = 3u;

// Opt-in truthiness: unset / empty / 0 / off / false / no are OFF; 1 / on / true / yes are ON.
inline bool env_opt_in(const char* name, const char* (*getenv_fn)(const char*) = nullptr) {
    const char* v = getenv_fn ? getenv_fn(name) : std::getenv(name);
    if (!v || !*v) return false;
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0 ||
             std::strcmp(v, "no") == 0);
}

inline bool head_q2_env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    return env_opt_in(kHeadQ2Env, getenv_fn);
}
inline bool head_q2_screen_env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    return env_opt_in(kHeadQ2ScreenEnv, getenv_fn);
}
inline bool w4_mtp_env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    return env_opt_in(kW4MtpEnv, getenv_fn);
}
inline bool q2_experts_env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    return env_opt_in(kQ2ExpertsEnv, getenv_fn);
}
inline bool dspark_q2_experts_env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    return q2_experts_env_on(getenv_fn);
}

// VEGAJET_DSPARK_MAX_EXPERTS: default 3 (full DSpark top-3). Only 1..3 is a valid cap; invalid/off values keep 3.
inline uint32_t max_experts_from_env(const char* (*getenv_fn)(const char*) = nullptr) {
    const char* v = getenv_fn ? getenv_fn(kDsparkMaxExpertsEnv) : std::getenv(kDsparkMaxExpertsEnv);
    if (!v || !*v) return kDsparkDefaultMaxExperts;
    if (std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0 || std::strcmp(v, "no") == 0 ||
        std::strcmp(v, "0") == 0)
        return kDsparkDefaultMaxExperts;
    char* end = nullptr;
    const long n = std::strtol(v, &end, 10);
    if (end == v) return kDsparkDefaultMaxExperts;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0' || n < 1 || n > 3) return kDsparkDefaultMaxExperts;
    return static_cast<uint32_t>(n);
}
inline uint32_t dspark_max_experts_from_env(const char* (*getenv_fn)(const char*) = nullptr) {
    return max_experts_from_env(getenv_fn);
}

// Roles of the DSpark mtp.0/1/2 routed experts transcoded by VJ_DS41_DSPARK_Q2_EXPERTS=1.
inline bool q2_experts_role(const char* role) {
    return role && (std::strcmp(role, "ffn_gate_exps.weight") == 0 ||
                    std::strcmp(role, "ffn_up_exps.weight") == 0 ||
                    std::strcmp(role, "ffn_down_exps.weight") == 0);
}
inline bool dspark_q2_expert_role(const char* role) { return q2_experts_role(role); }

// Roles transcoded by VJ_DS41_DSPARK_W4_MTP=1 inside mtp.0/1/2 (HF / canonical DS41 roles).
inline bool w4_mtp_qkv_role(const char* role) {
    return role && (std::strcmp(role, "attn_q_a.weight") == 0 || std::strcmp(role, "attn_kv.weight") == 0);
}
inline bool w4_mtp_woa_role(const char* role) {
    return role && std::strcmp(role, "attn_o_a.weight") == 0;
}
inline bool w4_mtp_main_proj_role(const char* role) {
    return role && std::strcmp(role, "mtp_main_proj.weight") == 0;
}

// Bytes of the planar VJ_Q2_DOT8 (group 64) image: code plane rows * cols/32 * 8 B, four zero guard words,
// then metadata rows * cols/64 * 4 B. Equals quant::sub4_tensor_bytes(VJ_Q2_DOT8, rows, cols, 64).
inline uint64_t head_q2_row_bytes(uint64_t cols, uint32_t group = kHeadQ2Group) {
    if (!cols || group != kHeadQ2Group || (cols % group) != 0u || (cols % 32u) != 0u) return 0u;
    return cols / 32u * 8u + cols / group * 4u;
}
inline uint64_t head_q2_image_bytes(uint64_t rows, uint64_t cols, uint32_t group = kHeadQ2Group) {
    const uint64_t row = head_q2_row_bytes(cols, group);
    return row && rows ? rows * row + 16u : 0u;
}
inline uint64_t q2_experts_row_bytes(uint64_t cols, uint32_t group = kQ2ExpertsGroup) {
    return head_q2_row_bytes(cols, group);
}
inline uint64_t q2_experts_image_bytes(uint64_t rows, uint64_t cols, uint32_t group = kQ2ExpertsGroup) {
    return head_q2_image_bytes(rows, cols, group);
}

}  // namespace vegajet::ds41_dspark_q2
