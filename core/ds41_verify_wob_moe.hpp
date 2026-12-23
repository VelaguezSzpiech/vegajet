// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_verify_wob_ar_v6.hpp"
#include "ops/kernels/vj_ds41_verify_pmc.hpp"
#include "ops/kernels/vj_ds41_verify_flat.hpp"
#include "ops/kernels/vj_ds41_verify_wob_moe.hpp"

namespace vjwmo {
inline bool enabled() {
    const char* p = std::getenv("VJ_DS41_VERIFY_WOB_MOE_FUSE");
    return p && !std::strcmp(p, "1");
}
// Apply LAST, after the WO-A quant fold has inspected the original DualArgs.
// The FITQ branch emits PMC HC, not HcRouter (the latter also owns routing
// and GU quantization and must never be eaten here). No changes past this pair.
template<class Dispatch, class Patch, class Map>
unsigned fold(std::vector<Dispatch>& ds, size_t begin, std::vector<Patch>& patches,
              const Map& km, unsigned M, uint64_t arrivals) {
    if (M < 2 || M > 12 || !arrivals || begin >= ds.size()) return 0;
    static_assert(sizeof(Args) <= sizeof(Dispatch::kernarg));
    auto get = [&](const char* n) -> uint64_t {
        auto it = km.find(n);
        return it == km.end() ? 0 : it->second;
    };
    const unsigned width = M <= 4 ? 4 : M <= 6 ? 6 : 12;
    const auto ko = get(names[M <= 4 ? 0 : M <= 6 ? 1 : 2]);
    const auto base = get(vjwar6::symbol(M)), ultra = M <= 3 ? get(vjultra::ar[M-2]) : 0;
    if (!ko || (!base && !ultra)) return 0;
    unsigned removed = 0;
    for (size_t i = begin; i+1 < ds.size(); ++i) {
        auto& d = ds[i];
        const auto& p = ds[i+1];
        if (!d.kernel_object || (d.kernel_object != base && d.kernel_object != ultra) ||
            !d.barrier || !d.system_collective || !d.bar0_collective || d.bar0_tropical ||
            d.bar0_tiles != 40 || d.grid_x != 40*1024 || d.wg_x != 1024 || d.kernarg_bytes != sizeof(vjwar6::Args) ||
            d.grid_y != 1 || d.grid_z != 1 || d.wg_y != 1 || d.wg_z != 1 ||
            !p.kernel_object || !p.barrier || p.system_collective || p.bar0_collective || p.bar0_tropical ||
            p.kernarg_bytes != sizeof(sp::CombinedArgs) || p.wg_x != 256 || p.grid_z != 1 || p.wg_y != 1 || p.wg_z != 1)
            continue;
        auto match = [&](const char* name, unsigned x, unsigned y) {
            return p.kernel_object == get(name) && p.grid_x == x*256 && p.grid_y == y;
        };
        if (M > 6 ? !match(vjpmc::hc(M), sp::kSuperBlocks, M) :
            !(match(vjpmc::hc(M), sp::kPmcBlocks, sp::pmc_grid_y(M)) ||
              match(vjpmc::hc6_v2, vjpmc::v2_blocks(M), 1) || match(vjflat::hc6, vjflat::hc_blocks, M))) continue;
        vjwar6::Args f;
        sp::CombinedArgs c;
        std::memcpy(&f, d.kernarg, sizeof f);
        std::memcpy(&c, p.kernarg, sizeof c);
        const auto& r = f.ar;
        const auto& h = c.hc;
        const bool raw = f.d.flags == vjdensev3::kFuseQ;
        if ((raw && d.kernel_object != ultra) || !vjwar6::supported(f, raw ? M : width, raw) ||
            !vjwar6::disjoint(f) || r.M != M || h.M != M || c.arrivals != arrivals ||
            !r.status || !r.scratch || !r.hc || !r.post || !r.comb || !r.flag || !r.peer_flag[0] ||
            !r.peer_flag[1] || !r.peer_flag[2] || r.me >= 3 || h.status != r.status || h.hc != r.hc ||
            h.scratch != r.scratch || h.flags != 1 || !h.hc_fn || !h.hc_scale || !h.hc_base || !h.pre_in ||
            !h.pre || !h.post || !h.comb || !h.y || h.ybf16 || h.yq8 || h.yq8s || h.yq1 ||
            ((h.hc_fn | h.hc | h.pre_in | h.y | h.norm_w) & 15)) continue;
        // Split lowering already validates all live HC spans. The local join
        // orders *all* old reads before the new writes, even for recycled VAs.
        const size_t rel = i - begin;
        bool safe = true;
        for (const auto& q : patches)
            if ((q.packet == rel && (q.kind != Patch::Bar0 || q.offset != offsetof(sp::ArArgs, epoch))) ||
                q.packet == rel+1 || (q.kind == Patch::Coprune && (q.down_packet == rel || q.down_packet == rel+1)))
                safe = false;
        if (!safe) continue;
        const Args a = pack(f,c);
        d.kernel_object = ko;
        std::memcpy(d.kernarg, &a, sizeof a);
        d.kernarg_bytes = sizeof a;
        ds.erase(ds.begin() + i + 1);
        for (auto& q : patches) {
            if (q.packet > rel+1) --q.packet;
            if (q.kind == Patch::Coprune && q.down_packet > rel+1) --q.down_packet;
        }
        ++removed;
    }
    return removed;
}
} // namespace vjwmo
