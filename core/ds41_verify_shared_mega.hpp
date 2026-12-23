// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ_DS41_VERIFY_SHARED_MEGA=1 (opt-in): verify shared gate/up + combine + MoE exchange/hc_post in one launch, M = 2..6.
#include "ops/kernels/vj_ds41_fitq_shared_mega.hpp"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
namespace vjsm {
inline constexpr const char* names[] = {"vj_ds41_fitq_shared_mega_m4", "vj_ds41_fitq_shared_mega_m6"};
// Bench only: VJ_DS41_FOLD_FILE names a file with a bit mask, read on every pass, so one session can compare folds.
// 1 = shared mega, 2 = WOB_MOE, 8 = router + groups, 16 = WOB59 (needs 2), 32 = shared pre (needs 1), 4 = stamp up to 12 passes per width and record the routing (needs VJ_DS41_VERIFY_SEQ_DUMP=1).
inline unsigned fold_bits() {
    static const char* const p = std::getenv("VJ_DS41_FOLD_FILE");
    if (!p || !*p) return ~0u;
    unsigned v = 0;
    if (std::FILE* f = std::fopen(p, "r")) { if (std::fscanf(f, "%u", &v) != 1) v = 0; std::fclose(f); }
    return v;
}
inline bool seq_dump() { const char* p = std::getenv("VJ_DS41_VERIFY_SEQ_DUMP"); return p && !std::strcmp(p, "1"); }
inline constexpr const char* trace_symbol = "vj_ds41_fitq_groups_trace";
inline constexpr uint32_t trace_layers = 64, trace_words = 72;
inline bool enabled() { const char* p = std::getenv("VJ_DS41_VERIFY_SHARED_MEGA"); return p && !std::strcmp(p, "1"); }
// Replaces {w4_gu_act ... w4_combine, ar_post} by one packet at the position of ar_post. gu_act may sit up to three
// packets before combine (interleaved with the routed bridge and down); its only consumer is combine.
template<class Dispatch, class Patch, class Map>
unsigned fold(std::vector<Dispatch>& ds, size_t begin, std::vector<Patch>& patches, const Map& km,
              const char* ar_symbol, unsigned M, uint64_t scratch) {
    static_assert(sizeof(VerifyArgs) <= sizeof(Dispatch::kernarg));
    const auto get = [&](const char* n) -> uint64_t { const auto it = km.find(n); return it == km.end() ? 0 : it->second; };
    const uint64_t ko = get(names[M > 4]), gu = get("vj_ds41_fitq_w4_gu_act"), co = get("vj_ds41_fitq_w4_combine"), ar = get(ar_symbol);
    if (M < 2 || M > 6 || !scratch || !ko || !gu || !co || !ar) return 0;
    unsigned done = 0;
    for (size_t j = begin + 1; j + 1 < ds.size(); ++j) {
        auto& c = ds[j]; auto& r = ds[j + 1];
        if (c.kernel_object != co || r.kernel_object != ar || c.kernarg_bytes != sizeof(vjds41spec::K7DownArgs) ||
            r.kernarg_bytes != sizeof(vjds41split::ArArgs) || !r.bar0_collective || r.bar0_tropical || !r.barrier) continue;
        size_t g = j;
        for (size_t k = 1; k <= 3 && j >= begin + k; ++k) if (ds[j - k].kernel_object == gu) { g = j - k; break; }
        if (g == j || ds[g].kernarg_bytes != sizeof(fitq_verify::W4Gu)) continue;
        fitq_verify::W4Gu w; vjds41spec::K7DownArgs d; VerifyArgs a{};
        std::memcpy(&w, ds[g].kernarg, sizeof w); std::memcpy(&d, c.kernarg, sizeof d); std::memcpy(&a.ar, r.kernarg, sizeof a.ar);
        if (w.m != M || d.pad != M || a.ar.M != M || !a.ar.write_out || !a.ar.hc || !a.ar.post || !a.ar.comb || !vjds41split::ar_v5_supported(a.ar) ||
            w.eaq != d.eaq || w.eas != d.eas || w.easum != d.easum || a.ar.partial != d.ar.out || a.ar.status != d.status ||
            d.inter != 768 || (d.down_img & 15)) continue;
        const size_t rg = g - begin, rc = j - begin, rr = rc + 1;
        bool safe = true;
        for (const auto& q : patches)
            if (q.packet == rg || q.packet == rc || (q.packet == rr && (q.kind != Patch::Bar0 || q.offset != offsetof(vjds41split::ArArgs, epoch))) ||
                q.kind == Patch::Coprune) safe = false;
        if (!safe) continue;
        a.down_img = d.down_img; a.sh_down = d.sh_down_img; a.idx = d.idx; a.w = d.w; a.gate = w.gate; a.up = w.up; a.x = w.work;
        a.scratch = scratch; a.experts = d.experts; a.limit = w.limit;
        r.kernel_object = ko; r.grid_x = kGroups * 1024; r.wg_x = 1024; r.grid_y = r.grid_z = r.wg_y = r.wg_z = 1; r.bar0_tiles = kGroups;
        std::memcpy(r.kernarg, &a, sizeof a); r.kernarg_bytes = sizeof a;
        ds.erase(ds.begin() + std::ptrdiff_t(j)); ds.erase(ds.begin() + std::ptrdiff_t(g));
        for (auto& q : patches) q.packet -= (q.packet > rc) + (q.packet > rg);
        ++done; --j;
    }
    return done;
}
inline constexpr const char* pre_names[] = {"vj_ds41_fitq_shared_pre_m4", "vj_ds41_fitq_shared_pre_m6"};
inline bool pre_enabled() { const char* p = std::getenv("VJ_DS41_VERIFY_SHARED_PRE"); return enabled() && p && !std::strcmp(p, "1"); }
inline bool dist(uint64_t base, uint64_t p, int32_t* out) {
    if (!p) { *out = kNone; return true; }
    const int64_t d = int64_t(p - base);
    if ((d & 3) || d / 4 > INT32_MAX || d / 4 <= INT32_MIN) return false;
    *out = int32_t(d / 4);
    return true;
}
// VJ_DS41_VERIFY_SHARED_PRE=1 (opt-in): {shared mega, moe_prep_pre6} -> one packet. Runs after fold().
template<class Dispatch, class Patch, class Map>
unsigned fold_pre(std::vector<Dispatch>& ds, size_t begin, std::vector<Patch>& patches, const Map& km, unsigned M) {
    static_assert(sizeof(PreArgs) <= sizeof(Dispatch::kernarg));
    const auto get = [&](const char* n) -> uint64_t { const auto it = km.find(n); return it == km.end() ? 0 : it->second; };
    if (M < 2 || M > 6) return 0;
    const uint64_t ko = get(pre_names[M > 4]), sm = get(names[M > 4]), prep = get("vj_ds41_verify_moe_prep_pre6");
    if (!ko || !sm || !prep) return 0;
    unsigned done = 0;
    for (size_t i = begin; i + 1 < ds.size(); ++i) {
        auto& d = ds[i]; const auto& p = ds[i + 1];
        if (d.kernel_object != sm || d.kernarg_bytes != sizeof(VerifyArgs) || p.kernel_object != prep || p.kernarg_bytes != sizeof(vjds41split::CombinedArgs) ||
            p.bar0_collective || p.grid_x != 26 * 256 || p.grid_y != M) continue;
        PreArgs a{}; vjds41split::CombinedArgs c;
        std::memcpy(&a.v, d.kernarg, sizeof a.v); std::memcpy(&c, p.kernarg, sizeof c);
        const auto& h = c.hc;
        if (h.hc != a.v.ar.hc || h.scratch != a.v.ar.scratch || h.M != M || !(h.flags & ~(vjds41split::kMixArV2 | vjds41split::kMixArV4)) || !h.pre || !h.post ||
            !h.comb || !h.pre_in || !h.hc_fn || !h.hc_scale || !h.hc_base || ((h.hc_fn | h.hc | h.pre_in | h.y | h.norm_w) & 15)) continue;
        a.fn = h.hc_fn; a.gamma = h.norm_w; a.pre = h.pre; a.hc_eps = h.hc_eps; a.norm_eps = h.norm_eps;
        if (!dist(h.hc_fn, h.hc_scale, &a.scale) || !dist(h.hc_fn, h.hc_base, &a.base) || !dist(h.pre, h.pre_in, &a.pre_in) || !dist(h.pre, h.post, &a.post) ||
            !dist(h.pre, h.comb, &a.comb) || !dist(h.pre, h.y, &a.y) || !dist(h.pre, h.ybf16, &a.ybf16) || !dist(h.pre, h.yq8, &a.yq8) ||
            !dist(h.pre, h.yq8s, &a.yq8s) || !dist(h.pre, h.yq1, &a.yq1)) continue;
        const size_t rel = i - begin;
        bool safe = true;
        for (const auto& q : patches) if (q.packet == rel + 1 || q.kind == Patch::Coprune) safe = false;
        if (!safe) continue;
        d.kernel_object = ko; std::memcpy(d.kernarg, &a, sizeof a); d.kernarg_bytes = sizeof a;
        ds.erase(ds.begin() + std::ptrdiff_t(i + 1));
        for (auto& q : patches) if (q.packet > rel) --q.packet;
        ++done;
    }
    return done;
}
// Bench only: the packet order of one template, once per width and fold mask.
template<class Dispatch, class Map>
void dump_order(const std::vector<Dispatch>& ds, size_t begin, const Map& km, unsigned M) {
    static std::vector<unsigned> seen;
    const unsigned key = M * 256 + (fold_bits() & 255u);
    unsigned n = 0;
    for (unsigned k : seen) n += k == key;
    if (n >= 3 || begin >= ds.size()) return;
    seen.push_back(key);
    std::fprintf(stderr, "[ds41-order] M=%u folds=%u begin=%zu n=%zu", M, fold_bits() & 255u, begin, ds.size() - begin);
    for (size_t i = begin; i < ds.size() && i < begin + 70; ++i) {
        const char* name = "?";
        for (const auto& [k, v] : km) if (v && v == ds[i].kernel_object) { name = k.c_str(); break; }
        std::fprintf(stderr, " %s%s", ds[i].barrier ? "" : "~", name);
    }
    std::fprintf(stderr, "\n");
}
} // namespace vjsm
