// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_BAR0_AR_OVERLAP=1 (opt-in, default OFF): split-publish BAR0 AllReduce host transform.
//
// The emitted verify template contains, per layer, two synchronous "push + publish + poll + reduce"
// BAR0 AllReduce packets:
//   * the rc1 wo_b dense + attention AR   (vj_ds41_verify_trunk_mega_post, Mega form)
//   * the FitQ batch MoE AR               (vj_ds41_verify_ar_post_v5[_opt] right after
//                                          vj_ds41_fitq_w4_combine, MoE write_out=1 form)
// Each is split so the epoch-flag publish happens in the producer packet (right after that packet's
// own FP16 push) and the peer-flag poll + acquire + unchanged v5 reduce/HC runs in a following
// consume packet. The producer's AQL packet carries the BAR0 collective metadata (SYSTEM release
// after its kernel, so the peer payload + flags are visible); the consume packet is a SYSTEM-scope
// non-BAR0 packet (SYSTEM acquire before, SYSTEM release after) and shares the producer's epoch via
// Patch::Bar0Same (a non-advancing mirror) so both kernels agree on the exact epoch and the BAR0
// preflight epoch stream still advances by exactly one per AllReduce.
//
// Offline safety: the transform is a pure host rewrite over the already-emitted per-rank packet
// vectors. It validates every operand, alignment, disjointness, patch placement and cross-rank
// symmetry, refuses (fail closed) on any mismatch, and returns 0 without touching a byte when the
// flag is unset or no eligible pair is present. When the flag is OFF no new kernel is loaded or
// dispatched and every stock .hsaco is untouched (the new object lives in its own file).
#include "ops/kernels/vj_ds41_bar0_ar_overlap_abi.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include "ops/kernels/vj_ds41_verify_wob_ar_v6.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "core/vm_engine.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <string>

namespace vmengine = vegajet::vmengine;

namespace vjbar0ov {

inline bool env_on() {
    const char* v = std::getenv("VJ_DS41_BAR0_AR_OVERLAP");
    return v && !std::strcmp(v, "1");
}

namespace detail {

using Patch = vmengine::Ds41VerifyTemplateCache::Patch;
namespace sp = vjds41split;
namespace b = vjds41batch;

template <class Rank>
inline uint64_t sym(const Rank& r, const char* name) {
    const auto it = r.ds41_verify_k.find(name);
    return it == r.ds41_verify_k.end() ? 0ull : it->second;
}

// Every accepted BAR0 packet has exactly one Bar0 mirror patch at the ArArgs epoch offset, and no
// other patch targets it.
inline bool bar0_patch_at(const std::vector<Patch>& ps, size_t packet, size_t* at) {
    size_t n = 0;
    for (size_t i = 0; i < ps.size(); ++i) {
        const auto& p = ps[i];
        if (p.packet != packet) continue;
        if (p.kind != Patch::Bar0 || !p.mirror_epoch || p.offset != offsetof(sp::ArArgs, epoch)) return false;
        ++n;
        if (at) *at = i;
    }
    return n == 1;
}
inline bool any_patch_at(const std::vector<Patch>& ps, size_t packet) {
    for (const auto& p : ps)
        if (p.packet == packet) return true;
    return false;
}

} // namespace detail

// Transform every eligible AR pair in the emitted per-rank template. Returns the number of rewritten
// AR sites (0 = untouched). Sets *ok=false (fail closed) on any violated invariant.
template <class Dispatch, class Rank>
unsigned transform(std::vector<std::vector<Dispatch>>& ds, const std::vector<Rank>& ranks,
                   std::vector<std::vector<vmengine::Ds41VerifyTemplateCache::Patch>>& patches,
                   std::vector<std::vector<uint32_t>>& cuts, uint32_t M, bool& ok, std::string* why) {
    using Patch = vmengine::Ds41VerifyTemplateCache::Patch;
    using detail::sym;
    namespace sp = vjds41split;
    namespace b = vjds41batch;
    ok = true;
    if (!env_on() || ranks.size() != 3 || ds.size() != 3 || patches.size() != 3 || cuts.size() != 3 ||
        M < 2u || M > kMaxM)
        return 0;
    const auto fail = [&](const std::string& m) {
        ok = false;
        if (why) *why = m;
        return 0u;
    };
    struct Site { uint32_t kind; uint32_t index; };
    std::vector<std::vector<Site>> sites(3);
    for (size_t t = 0; t < 3; ++t) {
        const auto& dsv = ds[t];
        const auto& psv = patches[t];
        const uint64_t combine = sym(ranks[t], "vj_ds41_fitq_w4_combine");
        const uint64_t ar_v5 = sym(ranks[t], "vj_ds41_verify_ar_post_v5");
        const uint64_t ar_opt = sym(ranks[t], "vj_ds41_verify_ar_post_v5_opt");
        const uint64_t mega_post = sym(ranks[t], "vj_ds41_verify_trunk_mega_post");
        for (size_t i = 0; i < dsv.size(); ++i) {
            const auto& d = dsv[i];
            // ---- Pattern A: FitQ batch combine + MoE AR packet pair (in place, no packet count change)
            if (combine && d.kernel_object == combine) {
                if (d.kernarg_bytes != sizeof(vjds41spec::K7DownArgs) || d.wg_x != 128u || d.grid_x != 320u * 128u ||
                    d.grid_y != 1u || d.grid_z != 1u || d.wg_y != 1u || d.wg_z != 1u || d.system_collective ||
                    d.bar0_collective || d.bar0_tropical || d.bar0_epoch_stream)
                    continue;  // some other combine use (raw/M1); leave byte-identical
                if (i + 1u >= dsv.size()) return fail("combine is the last packet (rank " + std::to_string(t) + ")");
                const auto& e = dsv[i + 1u];
                if (!((e.kernel_object == ar_v5 && ar_v5) || (e.kernel_object == ar_opt && ar_opt)))
                    continue;  // not the MoE AR consumer; leave stock
                vjds41spec::K7DownArgs k{};
                std::memcpy(&k, d.kernarg, sizeof k);
                sp::ArArgs ar{};
                if (e.kernarg_bytes != sizeof ar) return fail("AR packet kernarg size");
                std::memcpy(&ar, e.kernarg, sizeof ar);
                if (e.wg_x != sp::kArV5Threads || e.grid_x != b::kTiles * sp::kArV5Threads || e.grid_y != 1u ||
                    e.grid_z != 1u || e.wg_y != 1u || e.wg_z != 1u || !e.barrier || !e.system_collective ||
                    !e.bar0_collective || e.bar0_tropical || e.bar0_epoch_stream || e.bar0_tiles != b::kTiles)
                    return fail("AR packet geometry / collective metadata (rank " + std::to_string(t) + ")");
                if (!ar.epoch || e.bar0_epoch != ar.epoch || k.pad != M || ar.M != M || ar.me != static_cast<uint32_t>(t) || ar.write_out != 1u ||
                    !sp::ar_v5_supported(ar) || !ar.out || !ar.status || ar.status != k.status ||
                    ar.rx != ar.peer_rx[ar.me] || ar.flag != ar.peer_flag[ar.me] || (ar.flag & 3u) ||
                    (ar.status & 3u) || k.ar.out != ar.partial || !k.sh_down_img || !k.down_img || !k.eaq ||
                    !k.eas || !k.easum || !k.idx || !k.w)
                    return fail("FitQ combine / AR operand contract (rank " + std::to_string(t) + ")");
                for (uint32_t c = 0; c < b::kTp; ++c)
                    if (!ar.peer_rx[c] || !ar.peer_flag[c] || (ar.peer_rx[c] & 15u) || (ar.peer_flag[c] & 3u))
                        return fail("FitQ AR peer mailbox alignment (rank " + std::to_string(t) + ")");
                size_t at = 0;
                if (!detail::bar0_patch_at(psv, i + 1u, &at))
                    return fail("AR packet needs exactly one Bar0 mirror patch (rank " + std::to_string(t) + ")");
                if (detail::any_patch_at(psv, i))
                    return fail("unexpected patch on the FitQ combine packet (rank " + std::to_string(t) + ")");
                if (!sym(ranks[t], kFitqCombineAr) || !sym(ranks[t], kArConsume))
                    return fail("VJ_DS41_BAR0_AR_OVERLAP=1 needs " + std::string(kFitqCombineAr) + " and " +
                                kArConsume + " bound");
                sites[t].push_back({0u, static_cast<uint32_t>(i)});
                ++i;
                continue;
            }
            // ---- Pattern B: RC1 wo_b + attention AR (split into push at i and consume inserted at i+1)
            if (mega_post && d.kernel_object == mega_post) {
                if (d.kernarg_bytes != sizeof(vjwar6::Args) || d.wg_x != 1024u || d.grid_x != 40u * 1024u ||
                    d.grid_y != 1u || d.grid_z != 1u || d.wg_y != 1u || d.wg_z != 1u || !d.barrier ||
                    !d.system_collective || !d.bar0_collective || d.bar0_tropical || d.bar0_epoch_stream ||
                    d.bar0_tiles != b::kTiles)
                    return fail("trunk_mega_post packet metadata (rank " + std::to_string(t) + ")");
                vjwar6::Args f{};
                std::memcpy(&f, d.kernarg, sizeof f);
                const auto& ar = f.ar;
                if (!ar.epoch || d.bar0_epoch != ar.epoch || ar.M != M || ar.me != static_cast<uint32_t>(t) || ar.write_out != 0u ||
                    !sp::ar_v5_supported(ar) || ar.rx != ar.peer_rx[ar.me] || ar.flag != ar.peer_flag[ar.me] ||
                    (ar.flag & 3u) || !ar.scratch || (ar.scratch & 15u) || !ar.status)
                    return fail("trunk_mega_post AR operand contract (rank " + std::to_string(t) + ")");
                for (uint32_t c = 0; c < b::kTp; ++c)
                    if (!ar.peer_rx[c] || !ar.peer_flag[c] || (ar.peer_rx[c] & 15u) || (ar.peer_flag[c] & 3u))
                        return fail("trunk_mega_post AR peer mailbox alignment (rank " + std::to_string(t) + ")");
                if (!detail::bar0_patch_at(psv, i, nullptr))
                    return fail("trunk_mega_post needs exactly one Bar0 mirror patch (rank " + std::to_string(t) + ")");
                if (!sym(ranks[t], kTrunkMegaPostPush) || !sym(ranks[t], kArConsume))
                    return fail("VJ_DS41_BAR0_AR_OVERLAP=1 needs " + std::string(kTrunkMegaPostPush) + " and " +
                                kArConsume + " bound");
                sites[t].push_back({1u, static_cast<uint32_t>(i)});
                continue;
            }
        }
    }
    // Cross-rank symmetry: every rank must emit the same sites at the same packet indices.
    if (sites[0].empty() && sites[1].empty() && sites[2].empty()) return 0;
    for (size_t t = 1; t < 3; ++t) {
        if (sites[t].size() != sites[0].size()) return fail("BAR0 AR site count differs across ranks");
        for (size_t j = 0; j < sites[0].size(); ++j)
            if (sites[t][j].kind != sites[0][j].kind || sites[t][j].index != sites[0][j].index)
                return fail("BAR0 AR site layout differs across ranks");
    }
    unsigned rewritten = 0;
    for (size_t t = 0; t < 3; ++t) {
        auto& dsv = ds[t];
        auto& psv = patches[t];
        auto& cv = cuts[t];
        const auto new_combine = sym(ranks[t], kFitqCombineAr);
        const auto new_push = sym(ranks[t], kTrunkMegaPostPush);
        const auto new_consume = sym(ranks[t], kArConsume);
        // Phase 1: in-place FitQ combine / MoE AR rewrites (packet indices unchanged).
        for (const auto& s : sites[t]) {
            if (s.kind != 0u) continue;
            const size_t i = s.index;
            auto& d = dsv[i];
            auto& e = dsv[i + 1u];
            vjds41spec::K7DownArgs k{};
            std::memcpy(&k, d.kernarg, sizeof k);
            sp::ArArgs ar{};
            std::memcpy(&ar, e.kernarg, sizeof ar);
            CombineArArgs c{};
            c.down_img = k.down_img; c.sh_down_img = k.sh_down_img;
            c.eaq = k.eaq; c.eas = k.eas; c.easum = k.easum; c.idx = k.idx; c.w = k.w;
            c.status = k.status; c.out = k.ar.out;
            for (uint32_t p = 0; p < b::kTp; ++p) { c.peer_rx[p] = ar.peer_rx[p]; c.peer_flag[p] = ar.peer_flag[p]; }
            c.rx = ar.rx; c.flag = ar.flag; c.experts = k.experts; c.M = ar.M; c.me = ar.me; c.epoch = ar.epoch;
            const uint64_t bar0_va = e.bar0_va;
            d = {};
            d.kernel_object = new_combine;
            d.grid_x = kCombineGrid; d.grid_y = 1u; d.grid_z = 1u;
            d.wg_x = kCombineThreads; d.wg_y = 1u; d.wg_z = 1u;
            std::memcpy(d.kernarg, &c, sizeof c);
            d.kernarg_bytes = sizeof c;
            d.barrier = true;
            d.system_collective = 1;
            d.bar0_collective = 1;
            d.bar0_tropical = 0; d.bar0_epoch_stream = 0; d.bar0_uc = 0;
            d.bar0_tiles = b::kTiles;
            d.bar0_epoch = ar.epoch;  // Cold submission uses these bytes; Bar0Same updates replay only.
            d.bar0_va = bar0_va;
            // The consume packet keeps its exact ArArgs and its Bar0 mirror patch (epoch at offset 120);
            // it is now a SYSTEM-scope non-BAR0 kernel so the preflight epoch stream advances once.
            e.kernel_object = new_consume;
            e.bar0_collective = 0; e.bar0_tropical = 0; e.bar0_epoch_stream = 0;
            e.bar0_tiles = 0; e.bar0_epoch = 0; e.bar0_va = 0; e.bar0_uc = 0;
            // Add the non-advancing epoch mirror for the push packet right after the AR's Bar0 patch.
            size_t at = 0;
            if (!detail::bar0_patch_at(psv, i + 1u, &at))
                return fail("AR Bar0 patch vanished during rewrite");
            Patch same{};
            same.kind = Patch::Bar0Same;
            same.packet = i;
            same.offset = offsetof(CombineArArgs, epoch);
            same.mirror_epoch = true;
            psv.insert(psv.begin() + static_cast<std::ptrdiff_t>(at + 1u), same);
            ++rewritten;
        }
        // Phase 2: RC1 attention AR split — push stays at i, consume inserted at i+1 (descending order).
        std::vector<uint32_t> b_sites;
        for (const auto& s : sites[t])
            if (s.kind == 1u) b_sites.push_back(s.index);
        std::sort(b_sites.begin(), b_sites.end(), [](uint32_t x, uint32_t y) { return x > y; });
        for (uint32_t idx : b_sites) {
            const size_t i = idx;
            if (i >= dsv.size()) return fail("attention AR index out of range");
            auto& d = dsv[i];
            if (d.kernarg_bytes != sizeof(vjwar6::Args))
                return fail("attention AR kernarg size changed");
            Dispatch c = d;
            c.kernel_object = new_consume;
            std::memset(c.kernarg, 0, sizeof c.kernarg);
            std::memcpy(c.kernarg, d.kernarg, sizeof(sp::ArArgs));
            c.kernarg_bytes = sizeof(sp::ArArgs);
            c.wg_x = kConsumeThreads; c.wg_y = 1u; c.wg_z = 1u;
            c.grid_x = kConsumeGrid; c.grid_y = 1u; c.grid_z = 1u;
            c.barrier = true;
            c.system_collective = 1;
            c.bar0_collective = 0; c.bar0_tropical = 0; c.bar0_epoch_stream = 0; c.bar0_uc = 0;
            c.bar0_tiles = 0; c.bar0_epoch = 0; c.bar0_va = 0;
            d.kernel_object = new_push;
            // Shift patches / cuts beyond the insertion point.
            size_t at = 0;
            if (!detail::bar0_patch_at(psv, i, &at)) return fail("attention AR Bar0 patch vanished");
            for (auto& p : psv) {
                if (p.packet >= i + 1u) ++p.packet;
                if (p.kind == Patch::Coprune && p.down_packet >= i + 1u) ++p.down_packet;
            }
            for (auto& x : cv)
                if (x != UINT32_MAX && x >= i + 1u) ++x;
            dsv.insert(dsv.begin() + static_cast<std::ptrdiff_t>(i + 1u), c);
            Patch same{};
            same.kind = Patch::Bar0Same;
            same.packet = i + 1u;
            same.offset = offsetof(sp::ArArgs, epoch);
            same.mirror_epoch = true;
            psv.insert(psv.begin() + static_cast<std::ptrdiff_t>(at + 1u), same);
            ++rewritten;
        }
    }
    return rewritten;
}

} // namespace vjbar0ov
