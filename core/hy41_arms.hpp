// SPDX-License-Identifier: AGPL-3.0-only
// Fused forms of the whole step ("arms") for tools/hy41_synth.cpp and its CPU proof tests/test_hy41_synth_flow.cpp: both take the list from
// here, so what is proven is what runs. Input is always the plain list of core/hy41_step.hpp.
// An arm is a list of switches joined with '+', each replaces its own launches, the rest stays plain:
//   ffn    MoE half of every layer >= 1 as the four launches of core/hy41_ffn.hpp (joined and packed weights), sites with 8 mixes as vj_hy41_site
//   dense  every other Q8 and BF16 product as vj_hy41_q8_row1 (weights as they are); q_a, kv_a and gate in one launch
//   gate   only with attn: the rows of attn_gate as extra groups of the window and sparse launches; q_a and kv_a in one launch with dense
//   attn   from "query norm" to "out" of every layer as the launches of core/hy41_attn_fuse.hpp (weights as they are, cache of the plain step plus V)
#pragma once
#include "ops/kernels/hy41/vj_hy41_join_abi.hpp"
#include "core/hy41_gu_s64_step.hpp"
#include "core/hy41_attn_fuse.hpp"
#include "core/hy41_forward.hpp"
#include "core/hy41_site4.hpp"
#include "core/hy41_site_next.hpp"
#include "core/hy41_prefold.hpp"
#include <functional>
#include "core/hy41_ffn_early.hpp"
#include "core/hy41_slice_step.hpp"
#include "core/hy41_attn_binding.hpp"
#include "core/hy41_stack_step.hpp"
#include "core/hy41_slice_heads.hpp"
#include "core/hy41_q8_attn_switch.hpp"
#include <map>
#include "core/hy41_head_step.hpp"
#include "core/hy41_head_step6.hpp"
#include "core/hy41_ffn.hpp"
#include "core/hy41_step.hpp"
#include "core/hy41_synth.hpp"

namespace vegajet::hy41 {
struct FusedWeights { Head6Side head6{}; std::map<uint64_t,uint64_t> site4; bool units = false, iq2 = false; uint64_t sh_gu[kLayers], up_down[kLayers], gu[kLayers], down[kLayers]; };      // gu, down: 0 = the format is used as in the file
struct FusedBuffers { uint64_t slots, lz, done, sync; uint32_t site_tag; AttnBuffers attn; uint64_t slice, prefold, ordered, gu64, down64, gux64, join64, downsl; };                  // all zero before the first step
struct Switches { bool engram2 = false, engram2_line = false, engram3 = false, ffn = false, gu64 = false, down64 = false, gux64 = false, join64 = false, downsl = false, downsl384 = false, split_q = false, split_r = false, split_r2 = false, split_r3 = false, deal = false, dense = false, attn = false, gate = false, forward = false, local = false, units = false, screen = false, site4 = false, slice = false, heads = false, early = false, engram = false, q480 = false, grids = false, quartet = false, iq2 = false, prefold = false, q8exact = false, screen6 = false, stack = false, q8attn = false, q8s = false, beside = false, lin = false, stripecore = false; unsigned ordered = 0; };
struct Placed { Launch x; bool barrier; uint32_t covers = 1; };      // covers: plain launches that it replaces, 0 = together with the one before

inline FusedBuffers alloc_fused(const Alloc& get, const Switches& on = {}, uint32_t layers = 0) {
    return {get("slots", kTopK * sizeof(ExpertSlot)), get("lz", (kLatent + kInterShare) * 4u), get("done", 4), get("sync", kSiteSyncAlloc), 0, on.attn ? alloc_attn(get, layers) : AttnBuffers{}, on.slice ? get("slice", kSliceBytes) : 0, on.prefold ? get("prefold",kPrefoldBytes) : 0, on.ordered>1 ? get("ordered scores",kOrderedScratch) : 0, on.gu64 ? get("gu64 sums", kGuS64PartBytes + kGuS64SyncBytes) : 0, on.down64 ? get("down64 sums", kDownX64PartBytes + kDownX64SyncBytes) : 0, on.gux64 ? get("gux64 sums", kGuX64PartBytes + kGuX64SyncBytes) : 0, on.join64 ? get("join64 counters", kJoinReadyBytes) : 0, on.downsl ? get("downsl scratch", kDownSlQaBytes + kDownSlPartBytes + kDownSlSyncBytes) : 0};
}
inline SynthKA synth_share_of(uint32_t l, uint64_t LayerWeights::*field, uint32_t card, uint32_t seed) {
    for (const TensorSpec& t : layer_specs()) if (t.field == field && applies(t, l)) return synth_share({"blk." + std::to_string(l) + "." + t.name, expected(t, l), l}, card, 0, seed);
    return {};
}
inline bool iq2_pair(unsigned l) {
    return l>0 && l<kLayers && gate_fmt(l)==up_fmt(l) && (gate_fmt(l)==kIQ2_S || gate_fmt(l)==kIQ2_XXS);
}
// Calls take(name, slot, weights) for every joined matrix of a card.
template <class F> void fused_weights(FusedWeights& f, uint32_t layers, uint32_t card, uint32_t seed, const F& take) {
    using W = LayerWeights;
    const auto one = [&](const char* name, uint32_t l, uint64_t& slot, uint32_t order, uint64_t W::*a, uint64_t W::*b) {
        SynthJoinKA k{synth_share_of(l, a, card, seed), b ? synth_share_of(l, b, card, seed) : SynthKA{}, 0, 0, order, 0};
        k.words = synth_join_words(order, k.a, k.b);
        take("blk." + std::to_string(l) + "." + name, slot, k);
    };
    for (uint32_t l = 1; l < layers; ++l) {
        one("sh_gu", l, f.sh_gu[l], kSynthRows, &W::sh_gate, &W::sh_up);
        one("up_down", l, f.up_down[l], kSynthSide, &W::routed_up, &W::sh_down);
        if (packed_expert(gate_fmt(l)) || (f.iq2 && iq2_pair(l)) || (f.units && gate_fmt(l) == kIQ3_XXS && up_fmt(l) == kIQ3_XXS)) one("gu units", l, f.gu[l], kSynthUnits, &W::e_gate, &W::e_up);
        if (packed_expert(down_fmt(l)) || (f.units && down_fmt(l) == kIQ3_XXS)) one("down units", l, f.down[l], kSynthUnits, &W::e_down, nullptr);
    }
}
// Tensors that only the plain arm reads (left out when it does not run, or 42 layers do not fit).
inline bool plain_only(const SynthJob& j) {
    using W = LayerWeights;
    const auto f = j.spec.field;
    if (j.layer >= kLayers || j.layer == 0u) return false;
    return f == &W::sh_gate || f == &W::sh_up || f == &W::routed_up || f == &W::sh_down || ((f == &W::e_gate || f == &W::e_up) && packed_expert(gate_fmt(j.layer))) ||
           (f == &W::e_down && packed_expert(down_fmt(j.layer)));
}
inline bool parse_switches(const std::string& name, Switches& s) {
    s = {};
    for (size_t at = 0; at <= name.size();) {
        const size_t end = std::min(name.find('+', at), name.size());
        const std::string x = name.substr(at, end - at);
        if (x == "ffn") s.ffn = true; else if (x == "dense") s.dense = true; else if (x == "attn") s.attn = true; else if (x == "gate") s.gate = true;
        else if (x == "engram") s.engram = true;
        else if (x == "engram2" || x == "engram2l") s.engram2 = true, s.engram2_line = x == "engram2l";    // core/hy41_engram2_step.hpp: product split over the cards, close + engram + site in one launch; needs @lines. engram2l: nothing beside the sites of the layer before, to measure what that is worth
        else if (x == "engram3" || x == "engram3l") s.engram2 = s.engram3 = true, s.engram2_line = x == "engram3l";   // as engram2, but close + mixing + site add in the order of the base arm: same bits (ops/kernels/vj_hy41_engram3.hip)
        else if (x == "gu64") s.gu64 = true;          // lane balance: experts gate/up in tiles of 64 rows, all formats and layer 15 (core/hy41_gu_s64_step.hpp). Needs its own order of the weights: all arms of a load or none
        else if (x == "down64") s.down64 = true;      // lane split: experts down in tiles of 64 rows, same bits (ops/kernels/vj_hy41_down_x64_abi.hpp). Another order of the down weights: the engine reloads them between arms
        else if (x == "join64") s.join64 = true;      // with gu64 and down64: both in one launch, down groups wait for the activations of their expert (ops/kernels/vj_hy41_join_abi.hpp)
        else if (x == "gux64") s.gux64 = true;        // the same for experts gate/up, all layers but 15
        else if (x == "downsl") s.downsl = true;      // lane decode3: scalar-loaded pre-halved activations (gu_s64_sl -> down_sl, 768x128, same bits, ops/kernels/vj_hy41_down_sl_abi.hpp)
        else if (x == "downsl384") s.downsl = s.downsl384 = true;  // same with 384x256 (16 atomics/tile, 2x less kTab L2)
        else if (x == "early") s.early = true;
        else if (x == "grids") s.grids = true;
        else if (x == "quartet") s.quartet = true;
        else if (x == "prefold") s.prefold = true;
        else if (x == "heads") s.heads = true;
        else if (x == "q8exact") s.q8exact = true;
        else if (x == "q480") s.q480 = true;
        else if (x == "q8attn") s.q8attn = true;
        else if (x == "q8s") s.q8s = true;
        else if (x == "split_r2") s.split_r = s.split_r2 = true;      // the same with the shared product in the launch that sends, and the choice without branches: two launches
        else if (x == "split_r3") s.split_r = s.split_r2 = s.split_r3 = true;   // split_r2 with the ranking as loops: less code for the one group that runs it once
        else if (x == "deal") s.deal = true;                          // vj_hy41_ffn_early with the rows dealt out in turn over the groups instead of in blocks: same rows, same sums, other memory channels
        else if (x == "split_r") s.split_r = true;      // lane split: router and routed_down read once over the cards, choice of the experts by 512 lanes (split_r_step_patch)
        else if (x == "split_q") s.split_q = true;      // lane split: q_a, kv_a, index k read once over the cards (core/hy41_split_step.hpp, after q8s_step_patch)
        else if (x == "slice") s.slice = true;
        else if (x == "stripecore") s.stripecore = true;     // core/hy41_stripe_core.hpp, positions from kMirrored on
        else if (x == "beside") s.beside = true;     // core/hy41_beside_step.hpp, applied to the finished list after q8s
        else if (x == "lin") s.lin = true;           // core/hy41_lin_step.hpp, after beside: query_norm, q_b and k_b in one launch
        else if (x=="ordered" || x=="ordered_split" || x=="ordered_pipe") {
            if (s.ordered) return false;
            s.ordered=x=="ordered"?1u:x=="ordered_split"?2u:3u;
        }
        else if (x == "site4") s.site4 = true;
        else if (x == "screen") s.screen = true;
        else if (x == "screen6") s.screen6 = true;
        else if (x == "stack") s.stack = true;
        else if (x == "units") s.units = true;
        else if (x == "iq2") s.iq2 = true;
        else if (x == "forward" || x == "forward_local") { s.forward = true; s.local = x == "forward_local"; }
        else return false;
        at = end + 1;
    }
    if (s.downsl && (!s.gu64 || !s.units || !s.iq2 || s.down64 || s.gux64 || s.join64)) return false;
    if (s.split_r && (!s.ffn || !s.early || s.stack)) return false;
    if ((s.down64 || s.gux64) && (!s.units || !s.iq2)) return false;
    if (s.gux64 && s.gu64) return false;
    if (s.join64 && (!s.gu64 || !s.down64)) return false;
    if (s.split_q && (!s.q8s || s.stack || s.attn || s.gate)) return false;
    if (s.stack && (!s.dense || s.attn || s.gate)) return false;
    if (s.screen6 && (!s.dense || s.screen)) return false;
    if (s.ordered && (s.attn || s.slice)) return false;
    if (s.lin && (!s.beside || s.split_q || s.stripecore)) return false;
    if (s.beside && (!s.q8s || !s.slice)) return false;
    if (s.engram2 && (!s.engram || !s.q8s || !s.site4 || s.stack)) return false;
    if (s.q8exact && (!s.dense || s.heads || s.q480 || s.attn)) return false;
    return (!s.prefold || (s.site4 && s.dense && !s.quartet && !s.forward && !s.attn)) && (!s.iq2 || s.ffn) && (!s.quartet || s.site4) && (!s.grids || s.ffn) && (!s.early || s.ffn) && !(s.heads && s.q480) && !((s.heads || s.q480) && (!s.dense || s.attn)) && !(s.slice && s.attn) && (!s.site4 || s.ffn) && (!s.screen || s.dense) && (!s.units || s.ffn) && (s.attn || !s.gate) && (!s.forward || (s.ffn && s.dense)) && !(s.q8attn && (s.q480 || s.q8exact || s.attn || s.gate));
}
// One launch for plain products of one width that are independent of each other. False: not a shape of vj_hy41_q8_row1.
inline bool dense_fast(const std::vector<const Launch*>& xs, Launch& out, uint32_t groups=120) {
    std::vector<Q8Mat> m;
    std::string what;
    uint32_t cols = 0;
    for (const Launch* x : xs) {
        DenseKA a;
        if (std::strcmp(x->kernel, "vj_hy41_dense") != 0 || x->bytes != sizeof a) return false;
        std::memcpy(&a, x->ka, sizeof a);
        if (a.M != 1u || a.flags || (a.fmt != kQ8_0 && a.fmt != kBF16) || a.cols % 256u || a.cols > 24u * 256u || (cols && a.cols != cols)) return false;
        cols = a.cols;
        m.push_back({a.rows, 1, kQ8Store, a.fmt == kQ8_0 ? uint32_t(kFmtQ8) : uint32_t(kFmtBf16), a.w, a.x, a.y});
        if (a.fmt == kBF16 && cols > 12u * 256u) return false;               // only the module nb12 has the format
    }
    const uint32_t nb = cols / 256u, room = nb <= 8u ? 8u : nb <= 12u ? 12u : 24u;
    if (m[0].fmt == kFmtBf16 && room != 12u) return false;
    Q8Args q{};
    uint32_t used = 0;
    while (!q8_plan(m, nb, groups, q, used)) if ((groups += 60) > 960u) return false;
    out = ffn_launch(room == 8u ? "vj_hy41_q8_row1_nb8" : room == 12u ? "vj_hy41_q8_row1_nb12" : "vj_hy41_q8_row1_nb24", xs.size() == 1 ? xs[0]->what : xs.size() == 2 ? "q_a+kv_a" : "q_a+kv_a+gate", xs[0]->layer, used, room * 16u, q);
    return true;
}
// Controls for +heads in traced (untimed) steps. Leave x and its result untouched.
constexpr unsigned kProjectionWords=kMaxHeads*(2*kHeadDim+kKvRow);
inline Launch projection_control(Launch x, uint64_t base, uint64_t& src, uint64_t& dst, uint32_t& n) {
    if (!std::strcmp(x.what,"q_b")) {
        Q8Args q; std::memcpy(&q,x.ka,sizeof q);
        src=q.s[0].y; dst=base; n=q.s[0].rows;
        Q8Args ref{}; uint32_t grid=0;
        if (!q8_plan({{n,1,kQ8Store,kFmtQ8,q.s[0].w,q.s[0].x,dst}},4,120,ref,grid)) return {};
        x.kernel="vj_hy41_q8_row1_nb8"; x.block=128; x.gx=grid;
        std::memcpy(x.ka,&ref,sizeof ref);
    } else if (!std::strcmp(x.what,"k_b")) {
        AbsorbKA k; std::memcpy(&k,x.ka,sizeof k);
        src=k.qh; dst=k.qh=base+4*kMaxHeads*kHeadDim; n=k.nh*kKvRow;
        x.kernel="vj_hy41_absorb"; x.gx=k.nh; x.block=1024; std::memcpy(x.ka,&k,sizeof k);
    } else if (!std::strcmp(x.what,"values")) {
        ValuesKA k; std::memcpy(&k,x.ka,sizeof k);
        src=k.o; dst=k.o=base+4*kMaxHeads*(kHeadDim+kKvRow); n=k.nh*kHeadDim;
        x.kernel="vj_hy41_values"; x.gx=k.nh*64; x.block=256; std::memcpy(x.ka,&k,sizeof k);
    } else return {};
    return x;
}
// Trace-only control. Reuse the raw slots retained by ffn_in, not the packed
// weights. Neither launch modifies activations consumed by the rest of the arm.
constexpr uint32_t kUnitTraceWords = kTopK * kInterShare;
inline Launch unit_control(const Launch& x, const StepBuffers& b, const FusedBuffers& s,
                           uint64_t dst, uint64_t& got, uint32_t& words) {
    if (!std::strcmp(x.kernel,"vj_hy41_gu_unit_iq3xxs") || !std::strcmp(x.kernel,"vj_hy41_gu_unit_iq2s") || !std::strcmp(x.kernel,"vj_hy41_gu_unit_iq2xxs")) {
        got = b.a; words = kUnitTraceWords;
        return ffn_launch(gu_kernel(gate_fmt(x.layer),up_fmt(x.layer)),x.what,x.layer,kInterShare/16u,192,
            dsexp::GuM1Args{s.slots,b.u,dst,kLatent,kTopK,kInterShare,kExpertClamp,dsexp::kAbiMagic,0},kTopK);
    }
    if (!std::strcmp(x.kernel,"vj_hy41_down_unit_iq3xxs")) {
        got = s.lz; words = kLatent;
        return ffn_launch("vj_hy41_down_row1_iq3xxs",x.what,x.layer,kLatent/4u,512,
            dsexp::DownM1Args{s.slots,b.a,dst,kLatent,kTopK,0,kInterShare,dsexp::kAbiMagic,0});
    }
    return {};
}
// Empty: no plan (the reason is in *why).
inline std::vector<Placed> fused_arm(const Switches& on, const std::vector<Launch>& plain, const CardWeights& w, const FusedWeights& f, const StepBuffers& b, FusedBuffers& s, float scale, std::string* why,
                                    const HeadSide* side = nullptr, uint32_t rank = kCards, Launch* replay = nullptr,
                                    const std::function<bool(std::vector<Placed>&)>& prefold = {},
                                    const std::function<bool(std::vector<Placed>&)>& ordered = {},
                                    const std::function<bool(std::vector<Placed>&)>& stack = {}) {
    std::vector<Placed> out;
    size_t first = 0;
    for (const Launch& x : plain) if (x.kernel && !std::strcmp(x.kernel, "vj_hy41_stripe_score")) {
        out.reserve(plain.size());
        for (const Launch& q : plain) out.push_back({q, true, 1});
        return out;
    }
    std::vector<uint8_t> q8_skip;
    if (on.q8attn) q8_skip.assign(plain.size(), 0);
    for (size_t at = 0; at < plain.size(); ++at) {
        if (on.q8attn && q8_skip[at]) continue;
        const Launch& x = plain[at];
        const std::string n = x.what;
        const uint32_t l = x.layer;
        if (on.ffn && site_fits(x)) { s.site_tag = s.site_tag == 65535u ? 1u : s.site_tag + 1u; out.push_back({site_fast(x, s.sync, s.site_tag), true}); continue; }
        if (on.q8exact && n=="q_a") {
            // index k consumes cur, not qr. Move only that projection; the
            // subsequent store still sees the same layer and cache position.
            const unsigned take=is_sparse(l)?7:6;
            const char* names[]={"q_a","kv_a","gate","query norm","q_b","k_b","index k"};
            if (at+take>plain.size()) { *why="missing attention input"; return {}; }
            for (unsigned j=0;j<take;++j) if (plain[at+j].layer!=l || std::strcmp(plain[at+j].what,names[j])) {
                *why="attention input order changed"; return {};
            }
            Launch in{},q{},k{};
            bool ready=is_sparse(l)?q8_attn_in_launch({&x,&plain[at+1],&plain[at+2],&plain[at+6]},in,0):
                                     dense_fast({&x,&plain[at+1],&plain[at+2]},in,180);
            if (!ready || !q8_attn_qb_launch(plain[at+4],q,4) || !q8_attn_kb_launch(plain[at+5],k,0)) {
                *why="invalid exact attention grid"; return {};
            }
            out.push_back({in,true,take}); out.push_back({plain[at+3],true,0});
            out.push_back({q,true,0}); out.push_back({k,true,0});
            at+=take-1; continue;
        }
        if (on.engram && n=="engram") {
            if (std::strcmp(x.kernel,"vj_hy41_engram_apply") || x.bytes!=sizeof(EngramKA) || x.gx!=1 || x.gy!=1 || x.block!=1024) {
                *why="unexpected Engram projection epilogue"; return {};
            }
            Launch y=x; y.kernel="vj_hy41_engram_parallel";
            out.push_back({y,true});
            continue;
        }
        if ((on.q480 && n=="q_b") || (on.heads && (n=="q_b" || n=="k_b" || n=="values"))) {
            Launch y=x;
            if (!slice_head(y)) { *why="invalid head projection"; return {}; }
            out.push_back({y,true});
            continue;
        }
        if (on.slice && n == "attend") {
            Launch pair[2];
            const auto count=slice_step(x,s.slice,kSliceBytes,pair);
            if (!count) { *why="invalid slice plan"; return {}; }
            for (unsigned i=0;i<count;++i) out.push_back({pair[i],true,i?0u:1u});
            continue;
        }
        if (on.attn && n == "query norm") {
            std::vector<Launch> v;
            const Launch* g = on.gate && at && !std::strcmp(plain[at - 1].what, "gate") ? &plain[at - 1] : nullptr;
            const size_t used = attn_fast(plain, at, s.attn, v, why, g, g ? (is_sparse(l) ? 72u : 120u) : 0u);
            if (!used) return {};
            for (size_t i = 0; i < v.size(); ++i) { Launch y; out.push_back({on.dense && dense_fast({&v[i]}, y) ? y : v[i], true, i ? 0u : uint32_t(used) + (g ? 1u : 0u)}); }
            at += used - 1;
            continue;
        }
        const bool moe = on.ffn && l > 0u && l < kLayers && (n == "router" || n == "routed down" || n == "shared gate" || n == "shared up" || n == "top 16" || n == "act" || n == "expert up" ||
                                                   n == "expert down" || n == "routed up" || n == "shared down");
        if (!moe) {
            Launch y;
            if (on.q8attn && n == "q_a" && at + 2 < plain.size() && !std::strcmp(plain[at + 1].what, "kv_a") && !std::strcmp(plain[at + 2].what, "gate")) {
                std::vector<const Launch*> xs{&x, &plain[at + 1], &plain[at + 2]};
                if (is_sparse(l)) {
                    size_t j = at + 3;
                    while (j < plain.size() && plain[j].layer == l && std::strcmp(plain[j].what, "index k")) ++j;
                    if (j >= plain.size() || plain[j].layer != l) { *why = "q8attn: no index k in sparse layer " + std::to_string(l); return {}; }
                    xs.push_back(&plain[j]); q8_skip[j] = 1;
                }
                if (!q8_attn_in_launch(xs, y, 0)) { *why = "q8attn: q_a group unsupported in layer " + std::to_string(l); return {}; }
                q8_skip[at + 1] = q8_skip[at + 2] = 1;
                out.push_back({y, true, uint32_t(xs.size())});
                continue;
            }
            if (on.q8attn && n == "q_b") {
                if (!q8_attn_qb_launch(x, y, 4)) { *why = "q8attn: q_b unsupported in layer " + std::to_string(l); return {}; }
                out.push_back({y, true});
                continue;
            }
            if (on.q8attn && n == "k_b") {
                if (!q8_attn_kb_launch(x, y, 0)) { *why = "q8attn: k_b unsupported in layer " + std::to_string(l); return {}; }
                out.push_back({y, true});
                continue;
            }
            if (on.gate && n == "gate" && at + 1 < plain.size() && !std::strcmp(plain[at + 1].what, "query norm")) continue;      // runs inside the next launch
            if (on.gate && on.dense && n == "q_a" && at + 1 < plain.size() && !std::strcmp(plain[at + 1].what, "kv_a") && dense_fast({&x, &plain[at + 1]}, y)) out.push_back({y, true, 2}), at += 1;
            else if (on.dense && n == "q_a" && at + 2 < plain.size() && !std::strcmp(plain[at + 1].what, "kv_a") && !std::strcmp(plain[at + 2].what, "gate") && dense_fast({&x, &plain[at + 1], &plain[at + 2]}, y))
                out.push_back({y, true, 3}), at += 2;
            else if (on.dense && dense_fast({&x}, y)) out.push_back({y, true});
            else out.push_back({x, true});
            continue;
        }
        if (n != "router") { ++out[first].covers; continue; }                  // the launches of a MoE half stand together in the plain list
        first = out.size();
        const LayerWeights& L = w.layer[l];
        // e_up: 0 when the loader joined gate and up. The small formats still get a slot address from ffn_in; the unit kernels do not read it.
        const uint64_t gate = f.gu[l] ? f.gu[l] : L.e_gate;
        FfnWeights fw{f.sh_gu[l], L.routed_down, L.router, L.bias, gate, L.e_up || packed_expert(gate_fmt(l)) ? L.e_up : gate, f.down[l] ? f.down[l] : L.e_down, f.up_down[l]};
        fw.router_bf16 = w.router_bf16;
        const FfnBuffers fb{b.cur, b.logits_r, b.ids, b.w, s.slots, b.u, s.lz, b.a, b.partial, s.done};
        std::vector<Launch> v;
        std::vector<uint32_t> level;
        FfnGrid grid{};
        if (on.grids) {
            if (gate_fmt(l) == kIQ4_XS) grid.gu_per_slot = 18;
            if (gate_fmt(l) == kIQ3_S) grid.gu_per_slot = 45;
            if (down_fmt(l) == kIQ4_XS) grid.down = 60;
            if (down_fmt(l) == kIQ3_S) grid.down = 120;
        }
        if (!ffn_fast(v, level, l, fw, fb, scale, nullptr, grid)) { *why = "no fused MoE half for layer " + std::to_string(l); return {}; }
        if (on.early && (v.empty() || !ffn_early_plan(v.front()))) { *why="invalid early router plan"; return {}; }
        // Keep raw pointers in ExpertSlot for the baseline and mixed layer. Unit kernels
        // index their own packed storage directly, using exactly the same chosen ids.
        if (on.iq2 && iq2_pair(l)) {
            if (!f.iq2 || !f.gu[l] || v.size()!=4) { *why="missing paired IQ2 units"; return {}; }
            const unsigned fmt=gate_fmt(l), p=fmt==kIQ2_S?18u:30u;
            if ((kGuUnits+p-1)/p>kGuPart) { *why="IQ2 tile overflow"; return {}; }
            v[1]=ffn_launch(fmt==kIQ2_S?"vj_hy41_gu_unit_iq2s":"vj_hy41_gu_unit_iq2xxs","expert gate/up",l,p*kTopK,192,
                GuArgs{f.gu[l],fb.ids,fb.u,fb.a,uint32_t(2*expert_gate_stride(fmt)),kExpertClamp,kGuUnits/p,kGuUnits%p,p,kExpAbi});
        }
        if (on.units) {
            if (!f.units || v.size() != 4) { *why = "units require packed weights and four FFN launches"; return {}; }
            if (gate_fmt(l) == kIQ3_XXS && up_fmt(l) == kIQ3_XXS) {
                constexpr uint32_t p = 45;
                if (!f.gu[l]) { *why = "missing IQ3_XXS gate/up"; return {}; }
                v[1] = ffn_launch("vj_hy41_gu_unit_iq3xxs", "expert gate/up", l, p * kTopK, 192,
                    GuArgs{f.gu[l], fb.ids, fb.u, fb.a, uint32_t(2 * expert_gate_stride(kIQ3_XXS)), kExpertClamp, kGuUnits / p, kGuUnits % p, p, kExpAbi});
            }
            if (down_fmt(l) == kIQ3_XXS) {
                constexpr uint32_t p = 120;
                static_assert((kDownUnits + p - 1) / p <= kDownPart);
                if (!f.down[l]) { *why = "missing IQ3_XXS down"; return {}; }
                v[2] = ffn_launch("vj_hy41_down_unit_iq3xxs", "expert down", l, p, 512,
                    DownArgs{f.down[l], fb.ids, fb.w, fb.a, fb.lz, uint32_t(expert_down_stride(kIQ3_XXS)), kDownUnits / p, kDownUnits % p, kExpAbi});
            }
        }
        if (on.gu64) {
            GuS64Buffers g{s.gu64, s.gu64 ? s.gu64 + kGuS64PartBytes : 0, l};      // epoch: a number the kernel does not use, fixed per layer so that the lists stay equal
            if (on.downsl) {
                const uint64_t qa = s.downsl, dpart = s.downsl ? s.downsl + kDownSlQaBytes : 0, dsync = dpart ? dpart + kDownSlPartBytes : 0;
                const uint64_t d = f.down[l] ? f.down[l] : packed_expert(down_fmt(l)) ? L.e_down : 0;
                if (L.e_up || !d || !s.downsl || v.size() != 4 || std::strcmp(v[1].what, "expert gate/up") || std::strcmp(v[2].what, "expert down") ||
                    !make_gu_s64_sl_launch(l, gate, fb.ids, fb.u, fb.w, qa, g, v[1]) ||
                    !make_down_sl_launch(l, d, fb.ids, qa, dpart, dsync, fb.lz, on.downsl384, v[2])) {
                    *why = "downsl: weights or buffers missing in layer " + std::to_string(l); return {};
                }
            } else {
                if (L.e_up || v.size() != 4 || std::strcmp(v[1].what, "expert gate/up") || !make_gu_s64_launch(l, gate, fb.ids, fb.u, fb.a, g, v[1])) { *why = "gu64: weights or buffers missing in layer " + std::to_string(l); return {}; }
            }
        }
        if (on.gux64 && gate_fmt(l) == up_fmt(l)) {
            const char* name = gu_x64_kernel(gate_fmt(l), up_fmt(l));
            if (L.e_up || !gate || !s.gux64 || !name || v.size() != 4 || std::strcmp(v[1].what, "expert gate/up")) { *why = "gux64: weights or buffers missing in layer " + std::to_string(l); return {}; }
            v[1] = ffn_launch(name, "expert gate/up", l, kGuX64Waves / 2u, 128, GuX64Args{gate, fb.ids, fb.u, s.gux64, s.gux64 + kGuX64PartBytes, fb.a, gu_x64_stride(gate_fmt(l)), kExpertClamp, kGuX64Abi, 0u});
        }
        if (on.down64) {
            const uint64_t d = f.down[l] ? f.down[l] : packed_expert(down_fmt(l)) ? L.e_down : 0;
            if (!d || !s.down64 || !down_x64_kernel(down_fmt(l)) || v.size() != 4 || std::strcmp(v[2].what, "expert down")) { *why = "down64: weights or buffers missing in layer " + std::to_string(l); return {}; }
            v[2] = ffn_launch(down_x64_kernel(down_fmt(l)), "expert down", l, kDownX64Groups, kDownX64Threads,
                DownX64Args{d, fb.ids, fb.w, fb.a, s.down64, s.down64 + kDownX64PartBytes, fb.lz, down_x64_stride(down_fmt(l)), kDownX64Abi});
        }
        if (on.join64) {
            const char* name = join_kernel(gate_fmt(l), up_fmt(l), down_fmt(l));
            GuLutArgs g{}; DownX64Args d{};
            if (!name || !s.join64 || !b.status || v.size() != 4 || v[1].bytes != sizeof g || v[2].bytes != sizeof d) { *why = "join64: no kernel or no buffers in layer " + std::to_string(l); return {}; }
            std::memcpy(&g, v[1].ka, sizeof g); std::memcpy(&d, v[2].ka, sizeof d);
            v[1] = ffn_launch(name, "expert gate/up+down", l, kJoinGroups, kJoinThreads,
                JoinKA{g.w, g.ids, g.u, g.part, g.a, g.sync, d.w, d.wt, d.part, d.sync, d.out, s.join64, b.status, g.stride, d.stride, g.clamp, kJoinAbi});
            v.erase(v.begin() + 2); level.erase(level.begin() + 2);
        }
        for (size_t i = 0; i < v.size(); ++i) out.push_back({v[i], i == 0 || level[i] != level[i - 1], i == 0 ? 1u : 0u});
    }
    if (on.forward) {
        unsigned sent = 0, expected = 0;
        for (size_t i = 1; i < out.size(); ++i) {
            Launch& product = out[i-1].x;
            Launch& site = out[i].x;
            if (!std::strcmp(product.what, "ffn out") || !std::strcmp(product.what, "out")) ++expected;
            Launch consumer = site;
            if (!forward_pair(product, consumer)) continue;
            ++sent;
            if (on.local) { // identical projection but defer the sends to the original site
                attn::OutKA a;
                std::memcpy(&a, product.ka, sizeof a);
                a.tx[0] = a.tx[1] = a.tag = 0;
                std::memcpy(product.ka, &a, sizeof a);
            } else site = consumer;
            out[i].barrier = true;
        }
        if (!expected || sent != expected) { *why = "forwarded " + std::to_string(sent) + " of " + std::to_string(expected); return {}; }
    }
    if (on.site4) {
        size_t used=0;
        for (auto& p:out) if (!std::strcmp(p.x.kernel,"vj_hy41_site")) {
            SiteKA k; std::memcpy(&k,p.x.ka,sizeof k);
            if (!k.s.partial) continue;
            const auto it=f.site4.find(k.s.fn);
            if (it==f.site4.end() || !site4_plan(p.x,it->first,it->second) || (on.quartet && !site_quartet_plan(p.x))) { *why="missing packed HC matrix"; return {}; }
            ++used;
        }
        if (!used || used!=f.site4.size()) { *why="wrong number of site4 launches"; return {}; }
    }
    if (on.stack && (!stack || !stack(out))) { *why="split input requires a complete stack plan"; return {}; }
    if (on.prefold && (!prefold || !prefold(out))) { *why="prefold requires all 79 checked projection/site pairs"; return {}; }
    if (on.screen || on.screen6) {
        std::array<Launch,2> pair;
        if (!replay || out.size() < 2 || (on.screen6 ? !head6_pair(f.head6,rank,1,out[out.size()-2].x,pair)
                                                     : !side || !head_pair(*side,rank,1,out[out.size()-2].x,pair))) {
            *why = "screen requires h1 and a validated rank-local matrix"; return {};
        }
        *replay = out[out.size()-2].x;
        out[out.size()-2] = {pair[0],true,1};
        out.insert(out.end()-1,Placed{pair[1],true,0});
    }
    if (on.ordered && (!ordered || !ordered(out))) { *why="ordered attention requires a checked binding"; return {}; }
    return out;
}
}  // namespace vegajet::hy41
