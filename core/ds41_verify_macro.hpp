// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/ds41_verify_ultra.hpp"
#include "ops/kernels/vj_ds41_verify_macro.hpp"
#include "ops/kernels/vj_ds41_verify_gu_compact.hpp"
#include "ops/kernels/vj_ds41_verify_sol_v2.hpp"
#include "ops/kernels/vj_ds41_verify_pmc.hpp"
#include "ops/kernels/vj_ds41_verify_router_v2.hpp"
#include "ops/kernels/vj_ds41_verify_dense_v4.hpp"
#include "ops/kernels/vj_ds41_verify_flat.hpp"
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace vjmacro {
// Pruning changes the live gate rows, not the scratch required by the
// cached-sigma router. Its row is [E logits | E sqrtsoftplus values].
inline constexpr uint64_t router_stride(uint64_t experts) {
    constexpr auto capacity = vjds41routerv2::kLogitsStride;
    return experts && experts <= capacity / 2 ? capacity : experts;
}
inline bool moe_prep_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_MOE_PREP_FUSE");
    return v && !std::strcmp(v, "1");
}
inline bool macro_fused_on() {
    const char* v = std::getenv("VJ_DS41_VERIFY_MACRO_FUSED");
    return v && !std::strcmp(v, "1");
}
// VJ_DS41_MLA_DECODE_FUSED=1 (default OFF, requires VJ_DS41_VERIFY_MACRO_FUSE):
// replace the verify MLA decode kernels with the fused flash-latent kernel.
inline bool mla_decode_fused_on() {
    const char* v = std::getenv("VJ_DS41_MLA_DECODE_FUSED");
    return v && !std::strcmp(v, "1");
}
// Fuse only adjacent producers. Their patchable fields stay at the same
// offsets; no scratch ownership spans an intervening packet.
template <class Dispatch, class Kernels>
bool fold_chain(const Dispatch& q, Dispatch& ring, const Kernels& kernels, unsigned M) {
    using namespace vjds41verifyattn;
    const auto ko = [&](const char* name) {
        auto it = kernels.find(name);
        return it == kernels.end() ? uint64_t{} : it->second;
    };
    if (!ko(chain) || !q.kernel_object || q.system_collective || q.grid_y != 1 || q.grid_z != 1 ||
        !ring.kernel_object || ring.grid_z != M)
        return false;
    const bool wrapped = ring.kernel_object == ko(kRopeRingLongMSymbol);
    if ((!wrapped && ring.kernel_object != ko(kRopeRingMSymbol)) ||
        ring.kernarg_bytes != (wrapped ? sizeof(RopeRingLongMArgs) : sizeof(RopeRingMArgs)))
        return false;
    RopeRingLongMArgs r{};
    std::memcpy(&r, ring.kernarg, ring.kernarg_bytes);
    vjsol::DualArgs a{};
    const bool ultra = vjultra::active(M);
    const auto exact = ultra ? ko(M == 2 ? vjsol::dense_m2[0] : vjultra::dense3[0]) : 0;
    const auto dense = ko(M == 1 ? vjsol::dense_m1[0] : M > 6 ? vjburst::dense[0] : vjsol::dense[M > 4][0]);
    if ((q.kernel_object == exact || q.kernel_object == dense) &&
        q.kernarg_bytes == sizeof a) {
        std::memcpy(&a, q.kernarg, sizeof a);
    } else if (M >= 2 && M <= 6 && q.kernel_object == ko(vjdensev4::symbol(M, 0)) && q.kernarg_bytes == sizeof(vjsol::Args)) {
        vjsol::Args s;
        std::memcpy(&s, q.kernarg, sizeof s);
        a = vjsol::single(s);
    } else
        return false;
    const auto& rr = r.rope.ring;
    if (a.rows_b || a.flags || a.format != vjdensev3::kW4A4 || a.M != M || a.cols % 256 || !a.xs ||
        (wrapped ? !r.undo : rr.start_pos + M > kSlots))
        return false;
    Chain c{rr.rope, rr.ring_dst, r.undo, rr.start_pos,  rr.ring_task,   {}, M, a.w_a, a.ws_a,
            a.x,     a.xs,        a.cols, a.x_tok_bytes, a.xs_tok_bytes, 0};
    auto& p = c.rope;
    unsigned query = p.n;
    for (unsigned i = 0; i < p.n; ++i) {
        c.stride[i] = r.rope.x_stride[i];
        if (p.x[i] == a.y_a) {
            if (query != p.n) return false;
            query = i;
        }
    }
    if (query == p.n || query == c.kv || p.dim[query] != 512 || p.pos[query] || p.sign[query] != 1 ||
        a.rows_a != 512ull * p.rows[query] || a.y_a_tok_bytes != c.stride[query])
        return false;
    if (query) {
        if (!c.kv) c.kv = query;
        std::swap(p.x[0], p.x[query]);
        std::swap(p.table[0], p.table[query]);
        std::swap(p.rows[0], p.rows[query]);
        std::swap(p.dim[0], p.dim[query]);
        std::swap(p.pos[0], p.pos[query]);
        std::swap(p.sign[0], p.sign[query]);
        std::swap(c.stride[0], c.stride[query]);
    }
    const uint64_t chain_ko = (vjflat::on() && M >= 1u && M <= 6u && a.cols % 256u == 0u && a.cols / 32u <= 40u &&
                               ko(vjflat::chain)) ? ko(vjflat::chain) : ko(chain);
    ring.kernel_object = ultra && a.cols && a.cols <= 1280 && ko(vjultra::chain) ? ko(vjultra::chain) : chain_ko;
    ring.grid_x = (a.rows_a / 32 + M * (p.n - 1)) * 256;
    ring.grid_z = 1;
    ring.kernarg_bytes = sizeof c;
    std::memcpy(ring.kernarg, &c, sizeof c);
    return true;
}

template <class Dispatch, class Step, class Kernels>
bool fold_woa(Dispatch& d, const Step& prep, const Kernels& kernels) {
    using namespace vjds41verifyattn;
    using namespace vjds41spec;
    const auto ko = [&](const char* name) {
        auto it = kernels.find(name);
        return it == kernels.end() ? uint64_t{} : it->second;
    };
    const bool split = d.kernel_object == ko(kCsaSplitKvReduceMSymbol);
    if (!d.kernel_object || (!split && d.kernel_object != ko(kCsaAttnMSymbol)) ||
        d.kernarg_bytes != (split ? sizeof(CsaSplitKvMArgs) : sizeof(CsaAttnMArgs)) ||
        prep.args.size() != sizeof(vjverify::v3::WoAArgs) || !ko(split ? reduce : attn))
        return false;
    vjverify::v3::WoAArgs p;
    CsaAttnMArgs a;
    std::memcpy(&p, prep.args.data(), sizeof p);
    std::memcpy(&a, d.kernarg, sizeof a);
    const auto& g = p.base;
    const unsigned h0 = (a.csa.flags & kMlaHead0Mask) >> kMlaHead0Shift;
    const unsigned nl = (a.csa.flags >> kMlaClearLeftShift) & kMlaClearCountMask;
    const unsigned nr = (a.csa.flags >> kMlaClearRightShift) & kMlaClearCountMask;
    if (!p.scratch || !g.dg || g.dg % 512 || g.m != d.grid_z || g.o < a.csa.oq || (g.o - a.csa.oq) % 1024 ||
        2ull * g.o_stride != a.out_stride || h0 < nl ||
        prep.kernel_object != ko(g.m > 6 ? vjburst::woa_prep : vjverify::v3::kWoAPrepSymbol))
        return false;
    const uint64_t first = (g.o - a.csa.oq) / 1024;
    if (first < h0 - nl || first + uint64_t(prep.grid_y) * (g.dg / 512) > h0 + d.grid_x / 256 + nr) return false;
    const WoA w{p.scratch, unsigned(first), g.dg / 512, prep.grid_y, 0};
    const unsigned bytes = split ? sizeof(Long) : sizeof(Short);
    std::memset(d.kernarg + d.kernarg_bytes, 0, bytes - d.kernarg_bytes);
    std::memcpy(d.kernarg + (split ? offsetof(Long, woa) : offsetof(Short, woa)), &w, sizeof w);
    d.kernel_object = ko(split ? reduce : attn);
    d.kernarg_bytes = bytes;
    return true;
}

// Shared WoA descriptor validation for the fused MLA path.  Mirrors the
// fold_woa checks (same scratch/group/head-range contract) and adds the
// attention ABI preconditions the fused kernel validates on device.
template <class Dispatch, class Step, class Kernels>
bool mla_fold_woa_desc(const Dispatch& d, const vjds41verifyattn::CsaAttnMArgs& a, const Step& prep, const Kernels& kernels,
                       unsigned M, WoA& w) {
    using namespace vjds41verifyattn;
    using namespace vjds41spec;
    const auto ko = [&](const char* name) {
        auto it = kernels.find(name);
        return it == kernels.end() ? uint64_t{} : it->second;
    };
    if (!a.csa.status || !a.csa.qh || !a.csa.win || !a.csa.cmp || !a.csa.sel || !a.csa.sink || !a.csa.rope ||
        !a.csa.oq || !(a.csa.flags & kMlaFlagBf16Out) || a.csa.lat != 512u || a.csa.rope_dim != 64u ||
        a.csa.window != vjds41verifyattn::kSlots || a.csa.win_slots != vjds41verifyattn::kSlots ||
        a.csa.win_stride != vjds41verifyattn::kWinBytes ||
        a.csa.cmp_stride != 288u || a.csa.heads != 64u || a.csa.n_sel > 512u || a.csa.pad > 16u ||
        !(a.csa.softmax_scale > 0.0f) || !(a.csa.softmax_scale < 1.0f) ||
        d.grid_x == 0u || (d.grid_x % 256u) != 0u)
        return false;
    const uint32_t lh_raw = (a.csa.flags & kMlaHeadsMask) >> kMlaHeadsShift;
    const uint32_t lh = lh_raw ? lh_raw : a.csa.heads;
    const uint32_t h0 = (a.csa.flags & kMlaHead0Mask) >> kMlaHead0Shift;
    if (!lh || h0 + lh > a.csa.heads || d.grid_x / 256u != lh) return false;
    if (prep.args.size() != sizeof(vjverify::v3::WoAArgs)) return false;
    vjverify::v3::WoAArgs p{};
    std::memcpy(&p, prep.args.data(), sizeof p);
    const auto& g = p.base;
    const unsigned nl = (a.csa.flags >> kMlaClearLeftShift) & kMlaClearCountMask;
    const unsigned nr = (a.csa.flags >> kMlaClearRightShift) & kMlaClearCountMask;
    if (!p.scratch || !g.dg || g.dg % 512u || g.m != M || g.o < a.csa.oq || (g.o - a.csa.oq) % 1024u ||
        2ull * g.o_stride != a.out_stride || h0 < nl || h0 + lh + nr > a.csa.heads ||
        !prep.kernel_object || prep.kernel_object != ko(g.m > 6 ? vjburst::woa_prep : vjverify::v3::kWoAPrepSymbol) ||
        !prep.grid_y)
        return false;
    const uint64_t first = (g.o - a.csa.oq) / 1024u;
    if (first < h0 - nl || first + uint64_t(prep.grid_y) * (g.dg / 512u) > h0 + lh + nr) return false;
    w = WoA{p.scratch, unsigned(first), g.dg / 512u, prep.grid_y, 0};
    return true;
}

// Short-context (wph=1) replacement for vj_verify_macro_attn.  Same dispatch and
// grid; writes the 208 B Long image so the fused body has one ABI.
template <class Dispatch, class Step, class Kernels>
bool fold_mla_short(Dispatch& d, const Step& prep, const Kernels& kernels) {
    using namespace vjds41verifyattn;
    const auto ko = [&](const char* name) {
        auto it = kernels.find(name);
        return it == kernels.end() ? uint64_t{} : it->second;
    };
    if (!ko(mla_fused_short) || !d.kernel_object || d.kernel_object != ko(kCsaAttnMSymbol) ||
        d.kernarg_bytes != sizeof(CsaAttnMArgs) || d.grid_y != 1u || !d.grid_z || d.grid_z > kMaxRows ||
        d.grid_x == 0u || (d.grid_x % 256u) != 0u)
        return false;
    CsaAttnMArgs a{};
    std::memcpy(&a, d.kernarg, sizeof a);
    WoA w{};
    if (!mla_fold_woa_desc(d, a, prep, kernels, d.grid_z, w)) return false;
    Long l{};
    l.base.attn = a;
    l.base.wph = 1u;
    l.base.reserved[0] = l.base.reserved[1] = l.base.reserved[2] = 0u;
    l.woa = w;
    std::memset(d.kernarg, 0, sizeof(d.kernarg));
    std::memcpy(d.kernarg, &l, sizeof l);
    d.kernel_object = ko(mla_fused_short);
    d.kernarg_bytes = static_cast<uint32_t>(sizeof l);
    d.wg_x = 256u;
    return true;
}

// Long-context replacement for splitkv partial + macro_rec_reduce: rewrites the
// splitkv packet to the fused Long kernel (same grid (lh,wph,M), wph in 2..4)
// and pops the trailing reduce packet.  Non-spinning last-arrival election in
// the fused kernel supplies the merge; no packet indices of earlier packets
// change (the reduce packet is the immediately preceding WoA producer).
template <class Dispatch, class Step, class Kernels>
bool fold_mla_long(std::vector<Dispatch>& ds, const Step& prep, const Kernels& kernels, uint32_t capacity) {
    using namespace vjds41verifyattn;
    if (ds.size() < 2) return false;
    Dispatch& sp = ds[ds.size() - 2];
    const Dispatch& red = ds.back();
    const auto ko = [&](const char* name) {
        auto it = kernels.find(name);
        return it == kernels.end() ? uint64_t{} : it->second;
    };
    if (!ko(mla_fused_long) || !sp.kernel_object || !red.kernel_object ||
        red.kernel_object != ko(kCsaSplitKvReduceMSymbol) || sp.kernel_object != ko(kCsaSplitKvMSymbol) ||
        red.kernarg_bytes != sizeof(CsaSplitKvMArgs) || sp.kernarg_bytes != sizeof(CsaSplitKvMArgs) ||
        red.grid_y != 1u || sp.grid_y < 2u || sp.grid_y > kMaxWph || !sp.grid_z || sp.grid_z > kMaxRows ||
        red.grid_z != sp.grid_z || sp.grid_x == 0u || (sp.grid_x % 256u) != 0u)
        return false;
    CsaSplitKvMArgs sa{}, sr{};
    std::memcpy(&sa, sp.kernarg, sizeof sa);
    std::memcpy(&sr, red.kernarg, sizeof sr);
    if (std::memcmp(&sa, &sr, sizeof sa) != 0) return false;
    if (sa.wph != sp.grid_y || !sa.attn.csa.os || !sa.attn.q_stride || !sa.attn.out_stride) return false;
    WoA w{};
    if (!mla_fold_woa_desc(sp, sa.attn, prep, kernels, sp.grid_z, w)) return false;
    Long l{};
    l.base = sa;
    // The device addresses counters at os + partial_bytes(M). Right-align the
    // active partials so a smaller speculative width never reads a previous
    // wider dispatch's float payload as a counter. Zero capacity = no tail.
    if (capacity < sp.grid_z || capacity > kMaxRows ||
        sa.attn.csa.os > UINT64_MAX - partial_bytes(capacity) - mla_fused_counter_bytes) return false;
    l.base.attn.csa.os += partial_bytes(capacity) - partial_bytes(sp.grid_z);
    l.woa = w;
    std::memset(sp.kernarg, 0, sizeof(sp.kernarg));
    std::memcpy(sp.kernarg, &l, sizeof l);
    sp.kernel_object = ko(mla_fused_long);
    sp.kernarg_bytes = static_cast<uint32_t>(sizeof l);
    sp.wg_x = 256u;
    ds.pop_back();
    return true;
}

template <class Dispatch, class Step, class Kernels>
bool fold_gu(Dispatch& d, const Step& prep, const Kernels& kernels) {
    const auto ko = [&](const char* name) {
        auto it = kernels.find(name);
        return it == kernels.end() ? uint64_t{} : it->second;
    };
    if (!d.kernel_object || d.kernel_object != ko(vjburst::router) || !ko(router) ||
        (d.kernarg_bytes != sizeof(vjds41verifyonepass::Args) &&
         d.kernarg_bytes != sizeof(vjds41verifyonepass::WideArgs)) || prep.args.size() != sizeof(vjverify::v3::GuArgs))
        return false;
    if (d.kernarg_bytes == sizeof(vjds41verifyonepass::WideArgs)) {
        vjds41verifyonepass::WideArgs w;
        std::memcpy(&w, d.kernarg, sizeof w);
        if (w.groups_out) return false;
    }
    vjverify::v3::GuArgs p;
    std::memcpy(&p, prep.args.data(), sizeof p);
    Router r{};
    auto& a = r.route;
    std::memcpy(&a, d.kernarg, sizeof a);
    const auto& g = p.gu;
    // A tiled selector is only the second half of a barrier-ordered pair.
    if (a.pad != 0u) return false;
    if (!p.scratch || g.M != a.M || g.dim != vjverify::kVerifyDim || a.dim != g.dim || a.x != g.xq ||
        g.flags != vjverify::kVerifyGuInputFp32 || a.slot_stride != 6 || a.ids != g.idx || a.weights != g.w ||
        a.n_experts != g.experts || g.coprune_flags ||
        !(g.M > 6 ? (prep.kernel_object == ko(vjburst::prep) || prep.kernel_object == ko(vjpmc::prep))
                  : prep.kernel_object == ko(vjverify::compact::prep(g.M))))
        return false;
    r.scratch = p.scratch;
    const bool v2 = (macro_fused_on() || vjultra::active(a.M)) && a.M >= 2u && a.M <= 6u && a.n_experts <= 192u &&
                    a.dim == vjverify::kVerifyDim && a.logits_stride >= 2u * a.n_experts && ko(router_v2);
    if (a.M == 1 && !ko(router_m1)) return false;
    d.kernel_object = a.M == 1 ? ko(router_m1) : v2 ? ko(router_v2) : ko(router);
    // v2: one expert row per wave over a (row, token) task; 4 waves per CTA.
    d.grid_x = (v2 ? router_v2_wgs(a.n_experts, a.M) * vjds41verifyonepass::kThreads
                   : vjds41verifyonepass::macro_grid_wgs(a.n_experts, a.M) * vjds41verifyonepass::kThreads);
    d.grid_y = 1u;
    d.wg_x = vjds41verifyonepass::kThreads;
    // The engine binds this object only on explicit ROUTER_V2=1. Each of
    // 17 eight-wave CTAs owns eight experts for one token, no partial waves.
    if (a.M >= 2 && a.M <= 12 && a.n_experts == 136 && a.logits_stride == 384 && ko(router_pipe)) {
        d.kernel_object = ko(router_pipe);
        d.wg_x = 512;
        d.grid_x = 17u * a.M * 512u;
    }
    d.kernarg_bytes = sizeof r;
    std::memcpy(d.kernarg, &r, sizeof r);
    return true;
}

// VJ_DS41_VERIFY_MACRO_FUSED=1: replace the adjacent [pmc_hc6 | macro_router_v2]
// pair with one non-spinning HC-boundary + router launch.  The fused kernel
// recomputes the HC collapse locally (no cross-workgroup wait), writes the
// same FP32 fr image and quantizes GU activations from its own CTA 0 output.
template <class Dispatch, class Kernels>
bool fold_hc_router(const Dispatch& hc, Dispatch& router, const Kernels& kernels, unsigned M) {
    const auto ko = [&](const char* name) {
        auto it = kernels.find(name);
        return it == kernels.end() ? uint64_t{} : it->second;
    };
    // Wide fusion was slower than HC12 + macro router. Keep both packets,
    // even when an older installation still provides the fused12 object.
    if (!M || M > 6u) return false;
    const auto prep_ko = (M == 1 || moe_prep_on()) ? ko(moe_prep) : 0;
    const bool prep = prep_ko != 0;
    const bool v2 = router.kernel_object && router.kernel_object == ko(router_v2);
    const bool compatible = M == 1 ? prep && router.kernel_object == ko(router_m1)
                          : prep ? v2 || router.kernel_object == ko(vjmacro::router)
                                 : v2 && ko(hc_router);
    if (!router.kernel_object || !compatible ||
        router.kernarg_bytes != sizeof(Router) || hc.kernarg_bytes != sizeof(vjds41split::CombinedArgs) ||
        !hc.kernel_object || hc.system_collective || hc.bar0_collective || hc.bar0_tropical || hc.grid_z != 1 ||
        (hc.kernel_object != ko(vjpmc::hc(6)) && hc.kernel_object != ko(vjpmc::hc6_v2) &&
         !(prep && hc.kernel_object == ko(vjflat::hc6))))
        return false;
    Router r;
    vjds41split::CombinedArgs h;
    std::memcpy(&r, router.kernarg, sizeof r);
    std::memcpy(&h, hc.kernarg, sizeof h);
    const auto& a = r.route;
    const auto& c = h.hc;
    if (a.M != M || c.M != M || a.n_experts < 6u || a.n_experts > 192u ||
        a.dim != vjverify::kVerifyDim || a.logits_stride < 2u * a.n_experts || a.slot_stride < 6u ||
        (c.flags & 0xffffu) != 1u || !c.y || a.x != c.y ||
        !c.hc || !c.hc_fn || !c.pre_in || !c.scratch || !c.status || !h.arrivals ||
        !a.x || !a.w || !a.logits || !a.bias || !a.ids || !a.weights || !a.count || !(a.gate_temp > 0.0f))
        return false;
    // Four groups must exist for the striped Q8 pack. The packet pair
    // comes from the disjoint split boundary and validated GU fold above.
    if (prep && (a.n_experts < 16 || !r.scratch || !c.hc_scale || !c.hc_base || !c.pre || !c.post || !c.comb ||
                 (a.x | a.w | c.hc | c.pre_in | c.hc_fn | c.norm_w) % 16 || a.logits % 4 || a.count == h.arrivals ||
                 router.system_collective || router.bar0_collective || router.bar0_tropical)) return false;
    HcRouter out{r, h};
    router.kernel_object = prep ? prep_ko : ko(hc_router);
    const unsigned blocks = hc_router_blocks(a.n_experts, M) + (prep ? (M - 1) * ((a.n_experts + 3) / 4) : 0);
    router.grid_x = blocks * vjds41verifyonepass::kThreads;
    router.grid_y = 1u;
    router.grid_z = 1u;
    router.wg_x = vjds41verifyonepass::kThreads;
    router.kernarg_bytes = sizeof out;
    std::memcpy(router.kernarg, &out, sizeof out);
    router.barrier = true;
    router.system_collective = router.bar0_collective = router.bar0_tropical = 0u;
    return true;
}
} // namespace vjmacro
