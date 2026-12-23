// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ_DS41_VERIFY_WOB59=1 (opt-in, needs VJ_DS41_VERIFY_WOB_MOE_FUSE=1 for the sync words): wo_b + exchange + hc_post + collapse +
// router + expert groups + activation frame + packed shared activation in one launch, M = 2..6. Runs after vjwmo::fold.
#include "core/ds41_verify_wob_moe.hpp"
#include "core/ds41_verify_shared_mega.hpp"
#include "ops/kernels/vj_ds41_verify_wob59.hpp"
#include "ops/kernels/vj_ds41_fitq_act_bridge.hip"
namespace vjw59 {
inline constexpr const char* names[] = {"vj_ds41_verify_wob59r_m4", "vj_ds41_verify_wob59r_m6"};
inline bool enabled() { const char* p = std::getenv("VJ_DS41_VERIFY_WOB59"); return p && !std::strcmp(p, "1"); }
template<class Dispatch, class Patch, class Map>
unsigned fold(std::vector<Dispatch>& ds, size_t begin, std::vector<Patch>& patches, const Map& km, unsigned M) {
    static_assert(sizeof(RouteArgs) <= sizeof(Dispatch::kernarg));
    static_assert(vjwmo::sync_bytes >= 115 * 4);
    const auto get = [&](const char* n) -> uint64_t { const auto it = km.find(n); return it == km.end() ? 0 : it->second; };
    if (M < 2 || M > 6) return 0;
    const uint64_t ko = get(names[M > 4]), wob = get(vjwmo::names[M > 4]), router = get("vj_ds41_verify_router_onepass_m12"),
                   prep = get("vj_ds41_fitq_groups"), act = get("vj_ds41_fitq_act_bridge"), pk = get("vj_ds41_fitq_w4_pack");
    static unsigned told[7] = {};
    const auto no = [&](const char* why, uint64_t x = 0, uint64_t y = 0) { if (vjsm::seq_dump() && told[M] < 3) { ++told[M]; std::fprintf(stderr, "[ds41-wob59] M=%u not folded: %s %llx %llx\n", M, why, (unsigned long long)x, (unsigned long long)y); } };
    if (!ko || !wob || !router || !act || !pk) { no("missing object"); return 0; }
    unsigned done = 0, seen = 0;
    for (size_t i = begin; i + 4 < ds.size(); ++i) {
        if (ds[i].kernel_object != wob || ds[i].kernarg_bytes != sizeof(vjwmo::Args)) continue;
        ++seen;
        vjds41verifyonepass::WideArgs a, b; vjwmo::Args h; fitq_act::Args f; fitq_verify::W4Gu w;
        const auto is = [&](size_t k, uint64_t o, size_t n) { return k < ds.size() && ds[k].kernel_object == o && ds[k].kernarg_bytes == n && !ds[k].bar0_collective; };
        if (!is(i + 1, router, sizeof a) || !is(i + 2, router, sizeof b)) { no("router pair is not next"); continue; }
        size_t e = i + 3;
        std::memcpy(&h, ds[i].kernarg, sizeof h); std::memcpy(&a, ds[i + 1].kernarg, sizeof a); std::memcpy(&b, ds[i + 2].kernarg, sizeof b);
        if (prep && is(e, prep, sizeof(fitq_verify::Prep)) && !b.groups_out) {
            fitq_verify::Prep q; std::memcpy(&q, ds[e].kernarg, sizeof q);
            if (q.ids != b.route.ids || q.m != M || q.experts != b.route.n_experts) continue;
            b.groups_out = q.groups; ++e;
        }
        if (!is(e, act, sizeof f) || !is(e + 1, pk, sizeof w)) { no("act_bridge + w4_pack are not next", e - i); continue; }
        std::memcpy(&f, ds[e].kernarg, sizeof f); std::memcpy(&w, ds[e + 1].kernarg, sizeof w);
        const auto& r = a.route; const auto& s = b.route;
        if (r.pad != 1 || s.pad != 2 || a.groups_out || !b.groups_out) { no("router pads", r.pad, s.pad); continue; }
        if (r.x != s.x || r.w != s.w || r.logits != s.logits || r.logits_stride != s.logits_stride || r.n_experts != s.n_experts || r.M != M || s.M != M) { no("router pair differs"); continue; }
        if (f.x != h.y || w.x != h.y || r.x != h.y) { no("activation address", f.x - h.y, r.x - h.y); continue; }
        if (f.dim != 5120 || f.fp16 || ds[e].grid_y != M || ds[e].grid_x != 512 || w.m != M) { no("act_bridge shape", f.dim, ds[e].grid_x); continue; }
        if ((h.flags != 0 && h.flags != vjdensev3::kFuseQ) || (M > 4 && h.flags)) { no("flags", h.flags); continue; }
        RouteArgs out;
        if (!pack(h, s, f.signs_in, f.out, b.groups_out, w.work, &out)) { no("argument range", s.n_experts, s.logits_stride); continue; }
        const size_t rel = i - begin, gone = e + 1 - i; // packets i+1 .. e+1 disappear
        bool safe = true;
        for (const auto& q : patches)
            if ((q.packet == rel && (q.kind != Patch::Bar0 || q.offset != offsetof(vjds41split::ArArgs, epoch))) || (q.packet > rel && q.packet <= rel + gone) ||
                q.kind == Patch::Coprune) safe = false;
        if (!safe) { no("patched packet"); continue; }
        auto& d = ds[i];
        d.kernel_object = ko; d.grid_x = kGroups * 1024; d.bar0_tiles = kGroups;
        std::memcpy(d.kernarg, &out, sizeof out); d.kernarg_bytes = sizeof out;
        ds.erase(ds.begin() + std::ptrdiff_t(i + 1), ds.begin() + std::ptrdiff_t(e + 2));
        for (auto& q : patches) if (q.packet > rel) q.packet -= gone;
        ++done;
    }
    if (done != seen) std::fprintf(stderr, "[ds41-wob59] M=%u NOT ACTIVE: %u of %u entries merged\n", M, done, seen);
    else if (done && vjsm::seq_dump()) std::fprintf(stderr, "[ds41-wob59] M=%u active: %u entries merged\n", M, done);
    return done;
}
} // namespace vjw59
