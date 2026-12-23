// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// DS41 batched-verify launch collapse, host pass (spin-free static packet collapse only).
//
// The former ticket-chained dense_fx fusion required cross-work-group atomic tickets and
// spin-wait loops; that path is banned and fenced off here.  No fused packet may be emitted
// unless a single-launch, no-cross-wave-wait formulation exists; today that set is empty,
// so collapse_run() is a static validation pass that leaves the packet list unchanged.
// The historical fusion shapes (kept below as geometry helpers for tests/archaeology):
//   [vj_woa_w4_verify_v3][vj_verify_dense_v5_quant][vj_verify_dense_v5_m*_w4a4]  -> WoA+quant head
//                        [vj_verify_dense_v5_quant][vj_verify_dense_v5_m*_*]     -> quant head
//                        [vj_verify_dense_v5_m*_{q8,w4a8}][vj_ds41_micro_rms]    -> RMS tail
// A group is fused only when every member is in the exact launch geometry its standalone
// kernel accepts (so each phase replays the original grid block-for-block), no member is a
// BAR0 / SYSTEM collective, and no template patch targets a non-dense member. The dense
// member keeps byte offset 0 in the fused kernarg, so its patches are offset-stable; every
// patch's packet index is remapped. The fused packet and its successor are barriered, so
// the fused launch is ordered exactly like the barriered sequence it replaces.
#include "ops/kernels/vj_ds41_verify_dense_fx.hpp"
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <map>
#include <string>
#include <vector>

namespace vjfx {
struct Kernels {
    uint64_t woa = 0, quant = 0, micro = 0;
    uint64_t dense[3] = {}, fx[3] = {};  // [format] for this M's width
    bool any() const { return fx[0] || fx[1] || fx[2]; }
};
inline Kernels kernels(const std::map<std::string, uint64_t>& k, uint32_t M) {
    const auto get = [&](const char* name) {
        const auto it = k.find(name);
        return it == k.end() ? uint64_t{0} : it->second;
    };
    Kernels r;
    if (M < 2u || M > 6u) return r;
    r.woa = get(vjverify::v3::kWoASymbol);
    r.quant = get(vjsol::prep);
    r.micro = get(vjmicro::kRmsSymbol);
    for (uint32_t f = 0; f < 3u; ++f) {
        r.dense[f] = get(vjsol::dense[M > 4u][f]);
        r.fx[f] = r.dense[f] ? get(dense[M > 4u][f]) : 0u;
    }
    return r;
}

template <class Dispatch> bool plain_packet(const Dispatch& d) {
    return d.kernel_object && !d.system_collective && !d.bar0_collective && !d.bar0_tropical && d.wg_y == 1u &&
           d.wg_z == 1u && d.grid_z == 1u;
}
template <class T, class Dispatch> bool read_args(const Dispatch& d, T* out) {
    if (d.kernarg_bytes != sizeof(T)) return false;
    std::memcpy(out, d.kernarg, sizeof(T));
    return true;
}
// The plain v5 dense packet exactly as ds41_dense_trunk_steps emits it; returns the format.
template <class Dispatch> int dense_member(const Dispatch& d, const Kernels& k, uint32_t M, vjsol::DualArgs* a) {
    if (!plain_packet(d) || d.wg_x != vjsol::threads || d.grid_y != 1u || !read_args(d, a)) return -1;
    for (uint32_t f = 0; f < 3u; ++f) {
        if (!k.fx[f] || d.kernel_object != k.dense[f]) continue;
        if (a->format != f || a->flags || a->M != M || !vjsol::grid(*a) ||
            uint64_t(d.grid_x) != uint64_t(vjsol::grid(*a)) * vjsol::threads)
            return -1;
        return static_cast<int>(f);
    }
    return -1;
}
template <class Dispatch> bool quant_member(const Dispatch& d, const Kernels& k, uint32_t M, vjsol::Quant* q) {
    return k.quant && d.kernel_object == k.quant && plain_packet(d) && d.wg_x == vjsol::quant_threads &&
           read_args(d, q) && q->M == M && q->cols && !(q->cols % vjsol::quant_cols) &&
           uint64_t(d.grid_x) == uint64_t(q->cols / vjsol::quant_cols) * vjsol::quant_threads && d.grid_y == q->M;
}
template <class Dispatch> bool woa_member(const Dispatch& d, const Kernels& k, uint32_t M, vjverify::v3::WoAArgs* w) {
    return k.woa && d.kernel_object == k.woa && plain_packet(d) && d.wg_x == kWoAThreads && d.grid_x &&
           !(d.grid_x % kWoAThreads) && d.grid_y >= 1u && read_args(d, w) && w->base.m == M;
}
template <class Dispatch> bool micro_member(const Dispatch& d, const Kernels& k, uint32_t M, vjmicro::Args* r) {
    return k.micro && d.kernel_object == k.micro && plain_packet(d) && d.wg_x == 256u &&
           d.grid_x == vjmicro::kRmsWorkgroups * 256u && d.grid_y == M && read_args(d, r);
}

struct Stats {
    uint32_t woa_quant = 0, quant = 0, rms = 0;
    uint32_t removed() const { return 2u * woa_quant + quant + rms; }
};

// `begin` is the run's first packet in `ds`.  This host pass is strictly static and
// spin-free: it never rewrites a packet into a cross-work-group ticket/spin kernel.
// `sync` is accepted for source compatibility with the old call site (always 0 now);
// any non-zero sync request is refused without modifying the run.
template <class Dispatch, class Patch, class IsCoprune>
Stats collapse_run(std::vector<Dispatch>& ds, size_t begin, std::vector<Patch>* patches, const Kernels& k,
                   uint32_t M, uint64_t sync, IsCoprune is_coprune) {
    Stats st;
    (void)patches; (void)k; (void)M; (void)sync; (void)is_coprune;
    if (begin >= ds.size() || M < 2u || M > 6u || sync) return st;
    // Static spin-free collapse only: no packet is removed or rewritten here.
    return st;
}
} // namespace vjfx
