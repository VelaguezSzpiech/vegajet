// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_verify_wob_ar_v6.hpp"
#include "ops/kernels/vj_ds41_verify_combine_rq.hpp"
#include "ops/kernels/vj_ds41_verify_short.hpp"
#include "ops/kernels/vj_ds41_verify_compact.hpp"
#include "ops/kernels/vj_ds41_verify_flat.hpp"
#include "ops/kernels/vj_ds41_verify_pmc.hpp"
#include "ops/kernels/vj_ds41_verify_macro.hpp"

namespace vjrq {
inline bool enabled() {
    const char* v = std::getenv("VJ_DS41_VERIFY_COMBINE_RQ_FUSE");
    return v && !std::strcmp(v, "1");
}

inline const char* selected(unsigned M) {
    return M <= 2 && vjultra::short_on() ? vjshort::rq : symbol;
}

template<class Dispatch, class Rank>
bool match(const Dispatch& d, const Dispatch& next, const Rank& rank, unsigned M, Args& f) {
    auto get = [&](const char* name) -> uint64_t {
        auto it = rank.ds41_verify_k.find(name);
        return it == rank.ds41_verify_k.end() ? 0 : it->second;
    };
    vjwar6::Kernels k{};
    k.ar_opt = get(vjcompact::combine_opt);
    if (!get(selected(M)) || !vjwar6::ar_post(d, k, &f.ar) || f.ar.M != M || !f.ar.write_out ||
        !f.ar.hc || !f.ar.post || !f.ar.comb || !f.ar.status || !sp::ar_v5_supported(f.ar)) return false;
    if (!next.kernel_object || next.system_collective || next.bar0_collective || next.bar0_tropical ||
        next.kernarg_bytes != sizeof(f.pre) || next.wg_x != 256 || next.wg_y != 1 || next.wg_z != 1 || next.grid_z != 1)
        return false;
    auto shape = [&](const char* name, unsigned x, unsigned y) {
        return next.kernel_object == get(name) && next.grid_x == x * 256 && next.grid_y == y;
    };
    if (!shape(vjsol::pre, 25, M) && !shape(vjpmc::pre(M), sp::kPmcBlocks, sp::pmc_grid_y(M)) &&
        !shape(vjpmc::pre6_v2, vjpmc::v2_blocks(M), 1) && !shape(vjflat::pre6, vjflat::hc_blocks, M) &&
        !shape(vjmacro::moe_pre6, vjflat::hc_blocks, M)) return false;
    std::memcpy(&f.pre, next.kernarg, sizeof(f.pre));
    const auto& a = f.pre.hc;
    // These are already validated HC pre descriptors. Only the Q8 attention form
    // is legal. No activation writes until all 8 stripes (all 40 AR tiles) arrived.
    return a.M == M && a.hc == f.ar.hc && a.flags == (1u << 2) && a.hc_fn && a.hc_scale && a.hc_base &&
        a.pre_in && a.pre && a.post && a.comb && a.yq8 && a.yq8s && !a.y && !a.ybf16 && !a.yq1 &&
        a.scratch && a.scratch == rank.ds41_verify_split_scratch && f.pre.arrivals &&
        f.pre.arrivals == rank.ds41_verify_arrivals;
}

// A layer boundary can straddle two cached runs. Fold the assembled list before
// full-template capture, never the individual runs. All ranks must agree.
template<class Payload, unsigned MaxRows = 6, bool CheckProducer = false,
         class Dispatch, class Rank, class Patch, class Match, class Symbol>
unsigned fold_pairs(std::vector<std::vector<Dispatch>>& ds, const std::vector<Rank>& ranks,
              std::vector<std::vector<Patch>>& patches, std::vector<std::vector<uint32_t>>& cuts, unsigned M,
              Match matches, Symbol replacement, bool allow_first_patch, unsigned replacement_wg = 0) {
    if (M < 1 || M > MaxRows || ds.size() != 3 || ranks.size() != 3 || patches.size() != 3 || cuts.size() != 3) return 0;
    const size_t n = ds[0].size();
    std::vector<bool> keep(n, false);
    for (unsigned r = 0; r < 3; ++r) {
        if (ds[r].size() != n) return 0;
        for (auto c : cuts[r]) if (c < n) keep[c] = true;
        for (const auto& p : patches[r]) {
            if (p.packet < n) keep[p.packet] = true;
            if (p.kind == Patch::Coprune && p.down_packet < n) keep[p.down_packet] = true;
        }
    }
    static_assert(sizeof(Payload) <= sizeof(Dispatch::kernarg));
    std::vector<size_t> remap(n + 1);
    size_t dst = 0;
    for (size_t i = 0; i < n; ++i, ++dst) {
        remap[i] = dst;
        Payload args[3]{};
        bool fuse = i + 1 < n && !keep[i + 1] && (allow_first_patch || !keep[i]);
        for (unsigned r = 0; fuse && r < 3; ++r) {
            if constexpr (CheckProducer) {
                // Inspect the preceding retained packet, not a stale slot
                // in the already compacted prefix. Never consume it.
                fuse = dst && matches(ds[r][dst-1], ds[r][i], ds[r][i+1], ranks[r], M, args[r]);
            } else {
                fuse = matches(ds[r][i], ds[r][i+1], ranks[r], M, args[r]);
            }
        }
        for (unsigned r = 0; r < 3; ++r) {
            if (dst != i) ds[r][dst] = ds[r][i];
            if (!fuse) continue;
            auto& d = ds[r][dst]; // Preserve SYSTEM, BAR0 metadata and epoch offset 120.
            d.kernel_object = ranks[r].ds41_verify_k.at(replacement);
            if (replacement_wg) {
                d.grid_x = (d.grid_x / d.wg_x) * replacement_wg;
                d.wg_x = replacement_wg;
            }
            d.kernarg_bytes = sizeof(Payload);
            std::memcpy(d.kernarg, &args[r], sizeof(Payload));
        }
        if (fuse) remap[++i] = dst;
    }
    remap[n] = dst;
    for (unsigned r = 0; r < 3; ++r) {
        ds[r].resize(dst);
        for (auto& c : cuts[r]) if (c <= n) c = remap[c];
        for (auto& p : patches[r]) {
            if (p.packet < n) p.packet = remap[p.packet];
            if (p.kind == Patch::Coprune && p.down_packet < n) p.down_packet = remap[p.down_packet];
        }
    }
    return n - dst;
}
template<class Dispatch, class Rank, class Patch>
unsigned fold(std::vector<std::vector<Dispatch>>& ds, const std::vector<Rank>& ranks,
              std::vector<std::vector<Patch>>& patches, std::vector<std::vector<uint32_t>>& cuts, unsigned M) {
    if (M == 1 && !vjultra::short_on()) return 0;
    return fold_pairs<Args>(ds, ranks, patches, cuts, M, match<Dispatch,Rank>, selected(M), true);
}
} // namespace vjrq
