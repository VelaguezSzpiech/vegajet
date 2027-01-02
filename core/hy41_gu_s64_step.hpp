// SPDX-License-Identifier: AGPL-3.0-only
// Drop-in GuS64 (v4) expert Gate+Up launch builder & host address/bounds validator for hy41/synth.
// Replaces per-layer "expert gate/up" across ALL 41 MoE layers (including Mixed Layer 15: IQ2_S + IQ3_XXS):
//   - Zero extra weight bytes (same exact byte count per expert as raw GGUF & packed units; packed via pack_gu_row64_expert).
//   - Direct FP32 v_fma_mix_f32 on plain f32[1536] u (no USplitSb buffer, no split2 pass, relL2 <= 2.1e-7 vs double).
//   - Paired Wave-0 = Gate / Wave-1 = Up (768 WGs x 128 threads, 6 chunks x 16 slots x 8 tiles), bit-exact across WG schedules.
//   - Scratch VRAM shared across all 41 layers: 393,216 B (part: 6*16*1024*4) + 1,024 B (sync: 2*128*4) = 394,240 B (0.38 MiB).
#pragma once
#include "core/hy41_layout.hpp"
#include "core/hy41_step.hpp"
#include "ops/kernels/hy41/vj_hy41_gu_lut_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_down_sl_abi.hpp"

#include <cstring>
#include <string>

namespace vegajet::hy41 {

constexpr uint32_t kGuS64Chunks = 6u;
constexpr uint32_t kGuS64Threads = 128u;
constexpr uint32_t kGuS64Grid = kGuS64Chunks * kTopK * kGuLutHalfTiles;  // 6 * 16 * 8 = 768 WGs
constexpr uint32_t kGuS64PartBytes = kGuS64Chunks * kTopK * (2u * kInterShare) * 4u;  // 393,216 B (384 KiB)
constexpr uint32_t kGuS64SyncBytes = kGuLutSyncBytes;                                 // 1,024 B (2 banks x 128 u32)

struct GuS64Buffers {
    uint64_t part = 0;   // kGuS64PartBytes (384 KiB scratch, shared across all 41 layers)
    uint64_t sync = 0;   // kGuS64SyncBytes (1 KiB, zeroed ONCE at init; winner self-resets every counter to 0 -> stateless static-replay safe!)
    uint32_t epoch = 0;  // diagnostic counter (>= 1); launch args are 100% replayable without mutating epoch across steps
};

inline const char* gu_s64_kernel(uint32_t gf, uint32_t uf) {
    if (gf == kIQ4_XS  && uf == kIQ4_XS)  return "vj_hy41_gu_s64_23";
    if (gf == kIQ3_S   && uf == kIQ3_S)   return "vj_hy41_gu_s64_21";
    if (gf == kIQ2_S   && uf == kIQ2_S)   return "vj_hy41_gu_s64_22";
    if (gf == kIQ2_XXS && uf == kIQ2_XXS) return "vj_hy41_gu_s64_16";
    if (gf == kIQ3_XXS && uf == kIQ3_XXS) return "vj_hy41_gu_s64_18";
    if (gf == kIQ2_S   && uf == kIQ3_XXS) return "vj_hy41_gu_s64_22_18";
    return nullptr;
}

// Builds one GuS64 launch for MoE layer `l` (1..41). Increments `buf.epoch`.
// Returns false without mutating `out` if layer/format/buffers are invalid.
inline bool make_gu_s64_launch(uint32_t l, uint64_t w_gu_s64, uint64_t ids, uint64_t u, uint64_t a,
                               GuS64Buffers& buf, Launch& out) {
    if (l == 0u || l >= kLayers || !w_gu_s64 || !ids || !u || !a || !buf.part || !buf.sync) return false;
    const uint32_t gf = gate_fmt(l), uf = up_fmt(l);
    const char* kn = gu_s64_kernel(gf, uf);
    if (!kn) return false;
    const uint32_t stride = gu_lut_expert_stride(gf, uf);
    if (stride != uint32_t(expert_gate_stride(gf) + expert_gate_stride(uf))) return false;
    const uint32_t ep = ++buf.epoch;
    if (ep == 0u) return false;
    const GuLutArgs ka{w_gu_s64, ids, u, buf.part, a, buf.sync, stride, kExpertClamp, kGuS64Chunks, ep, kGuLutAbi};
    static_assert(sizeof(ka) <= sizeof(out.ka));
    out = {};
    out.kernel = kn;
    out.gx = kGuS64Grid;
    out.gy = 1u;
    out.block = kGuS64Threads;
    out.bytes = sizeof(ka);
    out.layer = uint16_t(l);
    out.what = "expert gate/up";
    std::memcpy(out.ka, &ka, sizeof(ka));
    return true;
}

// Host validator for SynthGuard / Bounds::check: validates GuLutArgs spans, stride, grid, and ABI.
template <class SpanCheck>
inline bool verify_gu_s64_launch(const char* kernel, uint32_t gx, uint32_t gy, uint32_t block,
                                 const void* ka_ptr, uint32_t bytes, uint32_t layer, SpanCheck&& span) {
    if (!kernel || !ka_ptr || bytes != sizeof(GuLutArgs)) return false;
    if (layer == 0u || layer >= kLayers || gy != 1u || block != kGuS64Threads || gx != kGuS64Grid) return false;
    const uint32_t gf = gate_fmt(layer), uf = up_fmt(layer);
    const char* expected_kn = gu_s64_kernel(gf, uf);
    if (!expected_kn || std::strcmp(kernel, expected_kn) != 0) return false;
    GuLutArgs a{};
    std::memcpy(&a, ka_ptr, sizeof(a));
    if (a.abi != kGuLutAbi || a.experts_per_wg != kGuS64Chunks || a.epoch == 0u) return false;
    const uint32_t expected_stride = gu_lut_expert_stride(gf, uf);
    if (a.stride != expected_stride) return false;
    if (expected_stride != uint32_t(expert_gate_stride(gf) + expert_gate_stride(uf))) return false;
    if (!span(a.w, uint64_t(kExperts) * a.stride, "gu_s64_w")) return false;
    if (!span(a.ids, uint64_t(kTopK) * 4u, "gu_s64_ids")) return false;
    if (!span(a.u, uint64_t(kLatent) * 4u, "gu_s64_u")) return false;
    if (!span(a.part, kGuS64PartBytes, "gu_s64_part")) return false;
    if (!span(a.a, uint64_t(kTopK) * kInterShare * 4u, "gu_s64_a")) return false;
    if (!span(a.sync, kGuS64SyncBytes, "gu_s64_sync")) return false;
    return true;
}

inline bool make_gu_s64_sl_launch(uint32_t l, uint64_t w_gu_s64, uint64_t ids, uint64_t u,
                                  uint64_t wt, uint64_t qa, GuS64Buffers& buf, Launch& out) {
    if (l == 0u || l >= kLayers || !w_gu_s64 || !ids || !u || !wt || !qa || (qa % 64u) || !buf.part || !buf.sync) return false;
    const uint32_t gf = gate_fmt(l), uf = up_fmt(l);
    const char* kn = gu_s64_sl_kernel(gf, uf);
    if (!kn) return false;
    const uint32_t stride = gu_lut_expert_stride(gf, uf);
    if (stride != uint32_t(expert_gate_stride(gf) + expert_gate_stride(uf))) return false;
    const uint32_t ep = ++buf.epoch;
    if (ep == 0u) return false;
    const GuLutSlArgs ka{w_gu_s64, ids, u, buf.part, 0ull, buf.sync, stride, kExpertClamp, kGuS64Chunks, ep, kGuLutSlAbi, 0u, wt, qa};
    static_assert(sizeof(ka) <= sizeof(out.ka));
    out = {};
    out.kernel = kn;
    out.gx = kGuS64Grid;
    out.gy = 1u;
    out.block = kGuS64Threads;
    out.bytes = sizeof(ka);
    out.layer = uint16_t(l);
    out.what = "expert gate/up";
    std::memcpy(out.ka, &ka, sizeof(ka));
    return true;
}

inline bool make_down_sl_launch(uint32_t l, uint64_t w_down_sl, uint64_t ids, uint64_t qa,
                                uint64_t part, uint64_t sync, uint64_t out_va, bool g384, Launch& out) {
    if (l == 0u || l >= kLayers || !w_down_sl || !ids || !qa || (qa % 64u) || !part || !sync || (sync % 64u) || !out_va) return false;
    const uint32_t df = down_fmt(l);
    const char* kn = down_sl_kernel(df, g384);
    if (!kn) return false;
    const uint32_t stride = down_sl_stride(df);
    if (stride != uint32_t(expert_down_stride(df))) return false;
    const DownSlArgs ka{w_down_sl, ids, 0ull, qa, part, sync, out_va, stride, kDownSlAbi};
    static_assert(sizeof(ka) <= sizeof(out.ka));
    out = {};
    out.kernel = kn;
    out.gx = g384 ? kDownSlGroups384 : kDownSlGroups;
    out.gy = 1u;
    out.block = g384 ? kDownSlThreads384 : kDownSlThreads;
    out.bytes = sizeof(ka);
    out.layer = uint16_t(l);
    out.what = "expert down";
    std::memcpy(out.ka, &ka, sizeof(ka));
    return true;
}

}  // namespace vegajet::hy41
