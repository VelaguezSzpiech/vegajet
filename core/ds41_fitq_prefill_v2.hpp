// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_prefill_moe_fitq_t3_v2.hpp"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include "ops/kernels/vj_ds41_fitq_act_bridge.hip"
#include "ops/kernels/vj_ds41_fitq_dot4_hdr.hip"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "core/vjpack_manifest.hpp"
#include <cstdlib>
#include <cstring>

namespace fitq_prefill_v2 {
// Opt-in fanout-matched owner tile (minimum 4 owners instead of 32).
// Exact-string gate matches the FITQ loader; default off keeps stock v2/W33.
inline bool prefill_tile4_enabled() {
    const char* v = std::getenv("VJ_DS41_FITQ_PREFILL_TILE4");
    return v && !std::strcmp(v, "1");
}
struct InputsV2 {
    uint64_t gate, up, down, x, ids, wt;
    U m, experts, id_stride, wt_stride;
};

// Emit one staged slice [first, first + cm) of routed FITQ T3/32 MoE.
// Uses in-place H128 inverse on s.result (zero separate dy buffer).
template<class Emit>
bool routed_slice(const InputsV2& a, const LayoutV2& s, U first, U cm, Emit emit) {
    namespace mf = vegajet::vjpack::manifest;
    if (!a.gate || !a.up || !a.down || !a.x || !a.ids || !a.wt || !s.result || (s.result & 15) ||
        !cm || cm > s.stage_rows || a.m > max_rows || first > a.m || cm > a.m - first ||
        ((a.ids | a.wt | a.x | s.compact | s.groups) & 3u) ||
        a.ids > UINT64_MAX - (uint64_t(a.m-1) * a.id_stride + 24u) ||
        a.wt > UINT64_MAX - (uint64_t(a.m-1) * a.wt_stride + 24u) ||
        a.experts < 6 || a.experts > max_experts ||
        a.id_stride < 24 || a.wt_stride < 24 || a.id_stride > 4096 || a.wt_stride > 4096 ||
        ((a.id_stride | a.wt_stride) & 3)) return false;
    const uint64_t gi = a.down + uint64_t(a.experts) * mf::fitq_t3_bytes(5120, 768);
    const uint64_t x_off = a.x + uint64_t(first) * 5120u * 4u;
    const uint64_t ids_off = a.ids + uint64_t(first) * a.id_stride;
    const uint64_t wt_off = a.wt + uint64_t(first) * a.wt_stride;
    const U pairs = 6u * cm;
    const bool tile4 = prefill_tile4_enabled();
    const char* proj = tile4 ? tile4_symbol : symbols[1];
    const U gu_grid = tile4 ? 12u : 48u;   // rows/64 vs rows/16 for 768 output rows
    const U dn_grid = tile4 ? 80u : 320u;  // rows/64 vs rows/16 for 5120 output rows
    return emit(symbols[0], 256, a.experts, 1, GroupArgsV2{ids_off, wt_off, s.compact, s.groups, cm, a.experts, a.id_stride, a.wt_stride}) &&
        emit(symbols[4], 512, 1, cm, fitq_act::Args{x_off, gi, s.frame, 5120u, 0u}) &&
        emit(proj, 256, gu_grid, a.experts, ProjectArgsV2{a.gate, s.frame, s.gate, s.groups, 5120u, a.experts, mf::kFitqT3Unit, cm}) &&
        emit(proj, 256, gu_grid, a.experts, ProjectArgsV2{a.up, s.frame, s.up, s.groups, 5120u, a.experts, mf::kFitqT3Unit, cm}) &&
        emit(symbols[2], 384, 1, pairs, fitq_verify::GuBridge{s.gate, s.up, gi + 640u, gi + 736u, s.frames}) &&
        emit(proj, 256, dn_grid, a.experts, ProjectArgsV2{a.down, s.frames, s.result, s.groups, 768u, a.experts, mf::kFitqT3Unit, cm}) &&
        emit(symbols[3], 64, 40, pairs, InverseInplaceArgsV2{s.result, gi + 832u, 5120u, fitq_hdr::abi_v1});
}

// Emit shared W4 tail for one staged slice [first, first + cm), reusing dead s.gate (>=160 KiB) as scratch.
template<class Emit>
bool shared_slice(const InputsV2& a, const LayoutV2& s, U first, U cm,
                  uint64_t gate, uint64_t up, uint64_t down, uint64_t out, uint64_t status, Emit emit) {
    if (!gate || !up || !down || !out || !status || !cm || cm > s.stage_rows || first + cm > a.m) return false;
    const uint64_t work = s.gate;
    for (U off = 0; off < cm; off += 12u) {
        const U m = cm - off > 12u ? 12u : cm - off;
        vjds41spec::K7DownArgs d{};
        d.eaq = work + fitq_verify::w4_gu;
        d.eas = d.eaq + uint64_t(m) * 7u * 768u;
        d.easum = d.eas + uint64_t(m) * 7u * 24u * 4u;
        if (d.easum + uint64_t(m) * 7u * 24u * 4u > s.up) return false;
        d.down_img = s.result + uint64_t(off) * 6u * 5120u * 4u;
        d.sh_down_img = down;
        d.idx = s.compact + uint64_t(off) * 24u;
        d.w = d.idx + uint64_t(cm) * 24u;
        d.experts = a.experts;
        d.pad = m;
        d.status = status;
        d.ar.out = out + uint64_t(first + off) * 5120u * 4u;
        fitq_verify::W4Gu g{gate, up, a.x + uint64_t(first + off) * 5120u * 4u, work, d.eaq, d.eas, d.easum, m, 10.f};
        if (!emit(symbols[5], 256, 20, m, g) ||
            !emit(symbols[6], 1024, 24, m > 8u ? 3u : 2u, g) ||
            !emit(symbols[7], 128, 320, 1, d)) return false;
    }
    return true;
}

// Full chunked MoE dispatch across [0, a.m) using s.stage_rows staging slices.
// When s.stage_rows == a.m (default fast path), runs in 1 single slice so every
// active expert weight is read ONCE across the entire batch (up to B=256).
template<class Emit>
bool run_moe(const InputsV2& a, const LayoutV2& s, uint64_t sh_gate, uint64_t sh_up,
             uint64_t sh_down, uint64_t out, uint64_t status, Emit emit) {
    if (!a.m || a.m > max_rows || !s.stage_rows) return false;
    for (U first = 0; first < a.m; first += s.stage_rows) {
        const U cm = a.m - first > s.stage_rows ? s.stage_rows : a.m - first;
        if (!routed_slice(a, s, first, cm, emit) ||
            !shared_slice(a, s, first, cm, sh_gate, sh_up, sh_down, out, status, emit))
            return false;
    }
    return true;
}
} // namespace fitq_prefill_v2
