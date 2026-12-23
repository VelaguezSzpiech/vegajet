// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/kfd_device.hpp"
#include "core/ds41_router_groups.hpp"
#include "ops/kernels/vj_ds41_fitq_shared_fused_abi.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include <algorithm>
#include <cstdlib>
#include <cstring>

namespace vegajet::ds41moe {
inline bool enabled() {
    // Process invariant, like the lifetime of the verify templates.
    static const bool on = [] {
        const char* v = std::getenv("VJ_DS41_AQL_CONCURRENT_MOE");
        return v && !std::strcmp(v, "1");
    }();
    return on;
}

// Only the H128 writer bypasses dy. Ordinary T3 down writes dy before inverse!
// Work is entirely in dy, even at M=2. The remaining planes (gate/up/act,
// padded activation frames and Group table) are above dy.
constexpr uint64_t plane(unsigned m) { return uint64_t(m)*6*5120*4; }
static_assert(fitq_verify::w4_gu + 2*12*768*4 <= plane(2));
inline bool separate(uint64_t a, uint64_t n, uint64_t b, uint64_t k) {
    return a && b && n && k && n <= UINT64_MAX-a && k <= UINT64_MAX-b && (a+n <= b || b+k <= a);
}
inline bool safe_values(const fitq_verify::W4Gu& a, uint64_t ids, uint64_t scratch, uint64_t bytes) {
    const uint64_t m = a.m;
    return m >= 2 && m <= 12 && separate(scratch,bytes,a.x,m*5120*4) && a.work == scratch+plane(m) &&
           separate(scratch,bytes,ids,m*24) && separate(scratch,bytes,a.eaq,m*7*768) &&
           separate(scratch,bytes,a.eas,m*7*96) && separate(scratch,bytes,a.easum,m*7*96);
}
// dy, both frame arrays and the Group table are all inside scratch.
inline bool safe_output(uint64_t va, uint64_t n, const fitq_verify::W4Gu& a,
                        uint64_t scratch, uint64_t bytes) {
    const uint64_t m = a.m;
    return separate(va,n,scratch,bytes) && separate(va,n,a.x,m*5120*4) &&
           separate(va,n,a.eaq,m*7*768) && separate(va,n,a.eas,m*7*96) && separate(va,n,a.easum,m*7*96);
}
// VJ_DS41_SHARED_COMBINE_FUSED=1 args: the fused shared GU replaces the pack+gu_act
// pair, so its work pointer is gone and every operand must sit outside rank scratch.
inline bool safe_shared_fused(const vjfitqshared::GuFusedArgs& a, uint64_t ids, uint64_t scratch, uint64_t bytes) {
    const uint64_t m = a.m;
    return m >= 2 && m <= 12 && a.dim == 5120 && a.inter == 768 && a.group >= 1 && a.group <= 6 &&
           a.gate && a.up && separate(scratch,bytes,a.x,m*5120*4) &&
           separate(scratch,bytes,ids,m*24) && separate(scratch,bytes,a.eaq,m*7*768) &&
           separate(scratch,bytes,a.eas,m*7*96) && separate(scratch,bytes,a.easum,m*7*96);
}
template<class A>
inline bool safe_output_t(uint64_t va, uint64_t n, const A& a, uint64_t scratch, uint64_t bytes) {
    const uint64_t m = a.m;
    return separate(va,n,scratch,bytes) && separate(va,n,a.x,m*5120*4) &&
           separate(va,n,a.eaq,m*7*768) && separate(va,n,a.eas,m*7*96) && separate(va,n,a.easum,m*7*96);
}
template<class A>
inline bool safe_router_t(const vjds41verifyonepass::Args& r, const A& a, uint64_t scratch, uint64_t bytes) {
    if (!vjds41verifyonepass::publishes_routes(r) || r.x != a.x || r.dim != 5120 || r.M != a.m ||
        r.slot_stride != 6 || r.logits_stride < r.n_experts) return false;
    const uint64_t row = 4ull*a.m;
    struct Range { uint64_t va, size; };
    const Range out[] = {{r.logits,row*r.logits_stride}, {r.ids,row*6}, {r.weights,row*6},
                         {r.count,4}, {r.k_eff,row}};
    for (unsigned i=0; i<(r.k_eff ? 5u : 4u); ++i) {
        if (!safe_output_t(out[i].va,out[i].size,a,scratch,bytes)) return false;
        for (unsigned j=0; j<i; ++j)
            if (!separate(out[i].va,out[i].size,out[j].va,out[j].size)) return false;
    }
    return true;
}
inline bool safe_router(const vjds41verifyonepass::Args& r, const fitq_verify::W4Gu& a,
                        uint64_t scratch, uint64_t bytes) {
    return safe_router_t(r, a, scratch, bytes);
}

// Validate the original G A T B D P ... binding before folding can erase G.
// A prune is a read-modify-write consumer of select, never a pairing candidate.
template<class Step, class Dispatch, class Kernels>
inline bool can_interleave(const Step* p, const Dispatch* d, const Kernels& kernels, uint64_t router,
                           unsigned m, uint64_t table_offset, uint64_t bytes, bool& pair_router) {
    pair_router = false;
    fitq_verify::PrunePrep prep{};
    const bool prune = p[0].args.size() == sizeof prep;
    const auto it = kernels.find(prune ? fitq_verify::prune_symbol : "vj_ds41_fitq_groups");
    if (it == kernels.end() || !it->second || p[0].kernel_object != it->second ||
        (!prune && p[0].args.size() != sizeof prep.base)) return false;
    const bool shared_fused = p[5].args.size() == sizeof(vjfitqshared::GuFusedArgs);
    if (shared_fused) {
        bool bound = false;
        for (unsigned t = 1; t <= 6; ++t) {
            const auto kt = kernels.find(vjfitqshared::gu_fused_symbol(t));
            if (kt != kernels.end() && kt->second && kt->second == p[5].kernel_object) bound = true;
        }
        if (!bound) return false;
    } else if (p[5].args.size() != sizeof(fitq_verify::W4Gu)) return false;
    if (prune) std::memcpy(&prep,p[0].args.data(),sizeof prep);
    else std::memcpy(&prep.base,p[0].args.data(),sizeof prep.base);
    const auto& g = prep.base;
    if (g.m != m || g.experts < 6 || g.experts > fitq_verify::max_experts ||
        g.groups <= table_offset || ((g.groups | g.ids) & 3)) return false;
    const uint64_t base = g.groups - table_offset;
    fitq_verify::W4Gu shared{};
    vjfitqshared::GuFusedArgs sf{};
    if (shared_fused) {
        std::memcpy(&sf,p[5].args.data(),sizeof sf);
        if (sf.m != m || !(sf.limit > 0.f) || !safe_shared_fused(sf,g.ids,base,bytes)) return false;
    } else {
        std::memcpy(&shared,p[5].args.data(),sizeof shared);
        if (shared.m != m || !safe_values(shared,g.ids,base,bytes)) return false;
    }
    if (prune) {
        const uint64_t n = 24ull*m;
        if (shared_fused)
            return prep.kmin && prep.kmin < fitq_verify::slots && !prep.reserved && !(prep.weights & 3) &&
                   separate(g.ids,n,prep.weights,n) && safe_output_t(g.ids,n,sf,base,bytes) &&
                   safe_output_t(prep.weights,n,sf,base,bytes);
        return prep.kmin && prep.kmin < fitq_verify::slots && !prep.reserved && !(prep.weights & 3) &&
               separate(g.ids,n,prep.weights,n) && safe_output(g.ids,n,shared,base,bytes) &&
               safe_output(prep.weights,n,shared,base,bytes);
    }
    if (d && router && d->kernel_object == router && d->barrier && !d->system_collective) {
        vjds41verifyonepass::WideArgs w{};
        if (d->kernarg_bytes == sizeof w || d->kernarg_bytes == sizeof w.route) {
            std::memcpy(&w,d->kernarg,d->kernarg_bytes);
            pair_router = !w.groups_out && !w.reserved && w.route.ids == g.ids && w.route.n_experts == g.experts &&
                          (shared_fused ? safe_router_t(w.route,sf,base,bytes) : safe_router(w.route,shared,base,bytes));
        }
    }
    return true;
}

// Before epoch indexing, wide-argument extraction, stamps, or certification.
// [G] A T B D P W [S] C -> (A G | G A | A) P T W B D [S] C. AR stays last.
template<class Step> inline void interleave(Step* p, bool router, bool folded = false, bool shared_fused = false) {
    if (shared_fused) {
        // G A T B D Su C -> A G T Su B D C (router) | G A T Su B D C (no router) | A T Su B D C (folded)
        if (!folded && router) std::swap(p[0],p[1]);
        if (folded) std::rotate(p+2,p+4,p+5);
        else std::rotate(p+3,p+5,p+6);
        return;
    }
    if (!folded && router) std::swap(p[0],p[1]);
    Step* t = p + (folded ? 1 : 2); // first routed GU; folded prefix is A alone
    std::rotate(t,t+3,t+4);
    std::rotate(t+2,t+4,t+5);
}

// Called after normal fence assignment. Match the entire local run within a
// single chunk: MRI stamps, other variants and truncated runs fail closed.
// A barrier packet starts a group; only independent followers lose bit 8.
inline void relax(const kfd::AqlPrebakedDispatch* p, std::vector<uint16_t>& h) {
    constexpr const char* select = "vj_ds41_verify_router_onepass_m12";
    constexpr const char* groups = "vj_ds41_fitq_groups";
    constexpr const char* act = "vj_ds41_fitq_act_bridge";
    constexpr const char* tail[] = {"vj_ds41_fitq_w4_pack", "vj_ds41_fitq_t3_gu_m", "vj_ds41_fitq_w4_gu",
                                    "vj_ds41_fitq_gu_bridge_m", "vj_ds41_fitq_down_h128_m",
                                    "vj_ds41_fitq_w4_act", "vj_ds41_fitq_w4_combine"};
    const auto match = [&](size_t i, const char* name) {
        return p[i].kernel && p[i].kernel->name == name && !p[i].system_collective &&
               (h[i] & 256u) && ((h[i] >> 9) & 3u) && ((h[i] >> 11) & 3u);
    };
    // VJ_DS41_SHARED_COMBINE_FUSED=1: the fused shared-GU step replaces the
    // w4_pack + w4_gu_act pair and the fused combine replaces w4_combine. Match the
    // exact interleaved run; truncated / mixed runs keep every barrier bit.
    const auto is_gu_fused = [&](size_t i) {
        if (!p[i].kernel || p[i].kernarg_bytes != sizeof(vjfitqshared::GuFusedArgs)) return false;
        for (unsigned t = 1; t <= 6; ++t)
            if (p[i].kernel->name == vjfitqshared::gu_fused_symbol(t)) return true;
        return false;
    };
    const auto is_combine_fused = [&](size_t i) {
        return p[i].kernel && p[i].kernarg_bytes == sizeof(vjds41spec::K7DownArgs) &&
               (p[i].kernel->name == vjfitqshared::kCombineM6 || p[i].kernel->name == vjfitqshared::kCombineM12);
    };
    for (size_t i=0; i+8<=h.size(); ++i) {
        // [S] A G T Su B D Cu AR (router): A is at i, its leader S at i-1.
        const bool router = i && match(i,act) && match(i+1,groups) && match(i+2,tail[1]) &&
                            is_gu_fused(i+3) && match(i+4,tail[3]) && match(i+5,tail[4]) && is_combine_fused(i+6);
        // [G] A T Su B D Cu AR (no router): G is at i, A at i+1.
        const bool plain = !router && (match(i,groups) || match(i,fitq_verify::prune_symbol)) &&
                           match(i+1,act) && match(i+2,tail[1]) && is_gu_fused(i+3) &&
                           match(i+4,tail[3]) && match(i+5,tail[4]) && is_combine_fused(i+6);
        // [S] A T Su B D Cu AR (folded): S is at i, A at i+1; A keeps waiting for routes.
        const bool folded = !router && !plain && match(i,select) && match(i+1,act) && match(i+2,tail[1]) &&
                            is_gu_fused(i+3) && match(i+4,tail[3]) && match(i+5,tail[4]) && is_combine_fused(i+6);
        if (!router && !plain && !folded) continue;
        if (router) {
            if (!match(i-1,select)) continue;
        } else if (folded) {
            vjds41verifyonepass::WideArgs w;
            if (!p[i].kernargs || p[i].kernarg_bytes != sizeof w) continue;
            std::memcpy(&w,p[i].kernargs,sizeof w);
            if (!w.groups_out || w.reserved || !vjds41verifyonepass::publishes_routes(w.route)) continue;
        }
        // Leaders: S (router), G/prune (plain), S (folded) keep the barrier bit; the
        // routed act bridge and the fused shared GU are their barrier-free followers.
        h[router ? i : i+1] &= ~uint16_t(1u<<8);
        h[i+3] &= ~uint16_t(1u<<8);
        i += 7;
    }
    for (size_t i=0; i+8<=h.size(); ++i) {
        if (!match(i+2,tail[0])) continue;
        const bool router = i && match(i,act) && match(i+1,groups) && match(i-1,select);
        // Folded: select A P T W ... . Keep A ordered behind publication.
        const bool folded = match(i,select) && match(i+1,act);
        if (folded) {
            vjds41verifyonepass::WideArgs w;
            if (!p[i].kernargs || p[i].kernarg_bytes != sizeof w) continue;
            std::memcpy(&w,p[i].kernargs,sizeof w);
            if (!w.groups_out || w.reserved || !vjds41verifyonepass::publishes_routes(w.route)) continue;
        } else if (!router && !(match(i+1,act) && (match(i,groups) || match(i,fitq_verify::prune_symbol)))) {
            continue;
        }
        const bool gu = match(i+3,tail[1]) ||
                        (match(i+3,"vj_ds41_fitq_t3_gu_m_g37") && p[i+3].grid_y == fitq_verify::gu_g37);
        if (!gu || !match(i+5,tail[3]) || !match(i+6,tail[4])) continue;
        const bool fused = match(i+4,"vj_ds41_fitq_w4_gu_act") || match(i+4,"vj_ds41_fitq_w4_gu_act_retile");
        if (fused) {
            // VJ_DS41_BAR0_AR_OVERLAP=1 renames the FitQ combine packet to its push-fused twin; the
            // independent follower structure (A/G, P, W) is unchanged.
            if (!match(i+7,tail[6]) && !match(i+7,"vj_ds41_fitq_w4_combine_ar")) continue;
        } else {
            if (i+9>h.size() || !match(i+4,tail[2]) || !match(i+7,tail[5]) || !match(i+8,tail[6])) continue;
            h[i+7] &= ~uint16_t(1u<<8);
        }
        // Fused W runs alongside T. Combine must still wait for H128.
        if (!folded) h[i+(router ? 0 : 1)] &= ~uint16_t(1u<<8);
        for (size_t k : {2u, 4u}) h[i+k] &= ~uint16_t(1u<<8);
        i+=fused ? 7 : 8;
    }
}
} // namespace vegajet::ds41moe
