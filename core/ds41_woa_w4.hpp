// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_WOA_W4=1 (default 0): load-time FP8+E8M0 -> native VJ_Q4_DOT8 (symmetric group-32) for the grouped output
// projection attn_o_a (wo_a). The source checkpoint/pack stays verbatim FP8-block; only the per-rank device image is
// transcoded at upload time, so no disk repack is needed and the native FP8 default remains untouched.
//
// Native VJ_Q4_DOT8 image layout (two planes, identical to quant::PackedVjQ4Dot8):
//   plane 0: signed nibble words [rows][cols/8] uint32 (element e -> nibble e & 7 of word e >> 3, range [-7, 7])
//   plane 1: FP16 block scale [rows][cols/32] (one scale per 32-element block)
// rows = groups * R (the rank's R strip of every group on the TP3 path), cols = dg.
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace vegajet::woa_w4 {

// Opt-in ("1" / "on" / "true" / "yes"); unset or 0/off/false/no disables it.
inline bool truthy_env(const char* name, const char* (*getenv_fn)(const char*) = nullptr) {
    const char* v = getenv_fn ? getenv_fn(name) : std::getenv(name);
    if (!v || !*v) return false;
    return !(std::strcmp(v, "0") == 0 || std::strcmp(v, "off") == 0 || std::strcmp(v, "false") == 0 ||
             std::strcmp(v, "no") == 0);
}

// VJ_DS41_TRUNK_ALL_W4=1 (opt-in, default OFF): clean umbrella over WOA_W4 + QKV_W4 that also transcodes the
// verified verbatim-FP8 trunk matrix layers.1.engram.wkv (layers.14.engram.wkv stays FP8,
// its measured cosine 0.9883 < 0.995). All source FP8 images are dropped after the load-time W4 transcode.
inline bool trunk_all_env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    return truthy_env("VJ_DS41_TRUNK_ALL_W4", getenv_fn);
}

inline bool env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    return truthy_env("VJ_DS41_WOA_W4", getenv_fn) || trunk_all_env_on(getenv_fn);
}

// VJ_DS41_QKV_W4=1 (default 0): the same load-time FP8+E8M0 -> VJ_Q4_DOT8 scheme for the attention trunk
// wq_a / wkv projections (backbone layers and mtp.N blocks when present). The source FP8 image is never
// uploaded: only the packed W4 two-plane image is retained in VRAM (~184 MiB/rank smaller across 40 layers
// than the FP8->Q8 image). The kernel reads it as W4 weights x Q8 activations (GemvQ4A8 / trunk kW4A8).
// VJ_DS41_TRUNK_ALL_W4=1 activates this toggle too.
inline bool qkv_env_on(const char* (*getenv_fn)(const char*) = nullptr) {
    return truthy_env("VJ_DS41_QKV_W4", getenv_fn) || trunk_all_env_on(getenv_fn);
}

// Roles transcoded by VJ_DS41_QKV_W4=1: the two FP8 attention trunk projections.
inline bool qkv_role(const char* role) {
    return role && (std::strcmp(role, "attn_q_a.weight") == 0 || std::strcmp(role, "attn_kv.weight") == 0);
}

// Keep DSpark main_proj on its normal FP8 -> Q8 path: its image failed the
// whole-tensor QKV W4 geometry check. Only the explicit DSPARK_W4_MTP opts it in.
// layers.14.engram.wkv deliberately stays verbatim FP8 (cosine 0.9883 < 0.995 on the real Recipe D tensor).
inline bool trunk_all_role(const char* role, int layer, bool mtp) {
    return role && !mtp && layer == 1 && std::strcmp(role, "engram_kv.weight") == 0;
}

// Full transcoded-role predicate: QKV_W4 always covers wq_a / wkv; the umbrella adds its verified extra roles.
inline bool trunk_w4_role(const char* role, int layer, bool mtp, bool all_trunk) {
    return qkv_role(role) || (all_trunk && trunk_all_role(role, layer, mtp));
}

// Bytes of the two-plane VJ_Q4_DOT8 image for `groups * R` rows of `dg` columns.
inline uint64_t image_bytes(uint64_t groups, uint64_t R, uint64_t dg) {
    if (!groups || !R || !dg || (dg & 31u)) return 0;
    const uint64_t rows = groups * R;
    return rows * (dg / 2u) + rows * (dg / 32u) * 2u;
}

}  // namespace vegajet::woa_w4
