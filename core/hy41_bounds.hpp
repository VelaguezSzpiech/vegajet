// SPDX-License-Identifier: AGPL-3.0-only
// Address proof of a launch list without running it: the exact bytes that each plain kernel reads and writes, checked against the buffers.
// tests/test_hy41_bounds.cpp does it for all layers, cards and kinds of positions.
#pragma once
#include "core/hy41_step.hpp"
#include "core/hy41_stripe_core.hpp"
#include <map>

namespace vegajet::hy41 {
struct Extent { uint64_t va, bytes; bool write; };
inline std::vector<Extent> extents(const Launch& x) {
    std::vector<Extent> e;
    const std::string k = x.kernel;
    const auto rd = [&](uint64_t va, uint64_t n) { e.push_back({va, n, false}); };
    const auto wr = [&](uint64_t va, uint64_t n) { e.push_back({va, n, true}); };
    const auto refuse = [&](bool bad) { if (bad) e.push_back({0, 1, true}); };       // address 0 is in no buffer
    const auto is = [&](const char* name, auto& a) { if (k != name) return false; refuse(x.bytes != sizeof a); std::memcpy(&a, x.ka, sizeof a); return true; };
    const auto cache = [&](uint64_t base, uint32_t pos, bool sparse, bool write) {      // one row; sparse: every fourth element of the tile
        const uint64_t at = sparse ? sparse_at(pos, 0) : uint64_t(pos % kWindowRing) * kKvRow;
        e.push_back({base + at * 2u, sparse ? ((kKvRow - 1u) * kPool + 1u) * 2ull : kCacheRowBytes, write});
    };
    
    
    
    
    

    { DenseKA a; if (is("vj_hy41_dense", a)) {
        rd(a.w, uint64_t(a.rows) * row_bytes(a.fmt, a.cols)), rd(a.x, (uint64_t(a.M - 1u) * a.x_stride + a.cols) * 4u), wr(a.y, (uint64_t(a.M - 1u) * a.y_stride + a.rows) * 4u);
        refuse(uint64_t(x.gx) * a.rows_per_group < a.rows || x.gy != a.M); return e; } }
    { ActKA a; if (is("vj_hy41_act", a)) { rd(a.g, a.n * 4u), rd(a.v, a.n * 4u), wr(a.z, a.n * 4u), refuse(x.gx * 256u < a.n); return e; } }
    { HcSiteKA a; if (is("vj_hy41_hc_site", a)) {
        wr(a.streams, uint64_t(a.M) * kWide * 4u), rd(a.scale, a.mixes == 4u ? 4u : 8u), rd(a.base, a.mixes == 4u ? 16u : 32u), rd(a.next_norm, kDim * 4u), wr(a.out, uint64_t(a.M) * kDim * 4u);
        if (a.mixes) rd(a.fn, uint64_t(a.mixes) * kWide * 4u);
        if (a.partial) rd(a.partial, uint64_t(a.M) * kDim * 4u), rd(a.post_norm, kDim * 4u), rd(a.post, a.M * 16u);
        if (a.mixes == 8u) wr(a.post, a.M * 16u);
        if (a.ex.status) wr(a.ex.status, 4);
        for (uint32_t p = 0; p < kCards; ++p) if (a.ex.tx[p]) wr(a.ex.tx[p], uint64_t(a.M) * kCells * sizeof(Cell)), rd(a.ex.rx[p], uint64_t(a.M) * kCells * sizeof(Cell));
        return e; } }
    { GatherKA a; if (is("vj_hy41_gather", a)) {               // core/hy41_balance.hpp
        uint64_t n[kCards] = {};
        for (uint32_t s = 0; s < a.n_segs; ++s) for (uint32_t p = 0; p < kCards; ++p) {
            n[p] += a.seg[s].count[p];
            refuse(a.seg[s].begin[p] + a.seg[s].count[p] > a.seg[s].stride);
            if (a.seg[s].count[p]) wr(a.seg[s].y + a.seg[s].begin[p] * 4u, ((a.M - 1u) * uint64_t(a.seg[s].stride) + a.seg[s].count[p]) * 4u);
        }
        const uint32_t me = a.ex.card;
        rd(a.mine, ((a.M - 1u) * uint64_t(a.mine_stride) + n[me]) * 4u), refuse(a.mine_stride < n[me] || x.gx != 1u || x.gy != a.M || a.n_segs > kGatherSegs);
        if (a.ex.status) wr(a.ex.status, 4);
        for (uint32_t p = 0; p < kCards; ++p) {
            refuse((n[p] + 2u) / 3u > a.cells);
            if (a.ex.tx[p]) wr(a.ex.tx[p], ((a.M - 1u) * uint64_t(a.cells) + (n[me] + 2u) / 3u) * sizeof(Cell)), rd(a.ex.rx[p], ((a.M - 1u) * uint64_t(a.cells) + (n[p] + 2u) / 3u) * sizeof(Cell));
        }
        return e; } }
    { TopkKA a; if (is("vj_hy41_topk", a)) { rd(a.logits, kExperts * 4u), rd(a.bias, kExperts * 4u), wr(a.ids, kTopK * 4u), wr(a.w, kTopK * 4u); if (a.slots) wr(a.slots, kTopK * sizeof(ExpertSlot)); return e; } }
    { ExpertUpKA a; if (is("vj_hy41_expert_up", a)) {
        rd(a.gate, uint64_t(kExperts) * a.gate_stride), rd(a.up, uint64_t(kExperts) * a.up_stride), rd(a.ids, kTopK * 4u), rd(a.u, kLatent * 4u), wr(a.a, kTopK * kInterShare * 4u);
        refuse(a.gate_stride != kInterShare * row_bytes(a.gate_fmt, kLatent) || a.up_stride != kInterShare * row_bytes(a.up_fmt, kLatent) || x.gx * 4u != kInterShare || x.gy != kTopK);
        return e; } }
    { ExpertDownKA a; if (is("vj_hy41_expert_down", a)) {
        rd(a.down, uint64_t(kExperts) * a.down_stride), rd(a.ids, kTopK * 4u), rd(a.w, kTopK * 4u), rd(a.a, kTopK * kInterShare * 4u), wr(a.out, kLatent * 4u);
        refuse(a.down_stride != kLatent * row_bytes(a.down_fmt, kInterShare) || x.gx * 4u != kLatent); return e; } }
    { QueryNormKA a; if (is("vj_hy41_query_norm", a)) { rd(a.qa, kQRank * 4u), rd(a.kv, kKvRow * 4u), rd(a.qa_norm, kQRank * 4u), rd(a.kv_norm, kKvRank * 4u), rd(a.rope, kRot * 4u); if (a.cache) cache(a.cache, a.pos, a.sparse, true); else refuse(!a.sparse || a.pos < kMirrored); wr(a.qr, kQRank * 4u); return e; } }
    { AbsorbKA a; if (is("vj_hy41_absorb", a)) { rd(a.q, a.nh * kHeadDim * 4u), rd(a.k_b, uint64_t(a.nh) * kKvRank * q8_stride(kNope)), rd(a.rope, kRot * 4u), wr(a.qh, a.nh * kKvRow * 4u), refuse(x.gx != a.nh); return e; } }
    { AttendKA a; if (is("vj_hy41_attend", a)) {
        rd(a.qh, a.nh * kKvRow * 4u), rd(a.sinks, a.nh * 4u), wr(a.lat, a.nh * kKvRank * 4u), refuse(x.gx != a.nh);
        if (a.sel) rd(a.sel, kTopPools * 4u), rd(a.cache, uint64_t(key_row(a.pos / kPool) + 1u) * kPool * kCacheRowBytes);   // any tile up to the own one
        else { refuse(a.sparse && a.pos >= kTopPositions); for (uint32_t p = a.sparse || a.pos < kWindow ? 0u : a.pos + 1u - kWindow; p <= a.pos; ++p) cache(a.cache, p, a.sparse, false); }
        return e; } }
    { ValuesKA a; if (is("vj_hy41_values", a)) { const uint64_t n = a.nh * kHeadDim; rd(a.lat, a.nh * kKvRank * 4u), rd(a.v_b, n * q8_stride(kKvRank)), rd(a.gate, n * 4u), wr(a.o, n * 4u), refuse(x.gx * 4u != n); return e; } }
    { IndexStoreKA a; if (is("vj_hy41_index_store", a)) {
        rd(a.ik, kIdxDim * 4u), rd(a.k_norm, kIdxDim * 4u), rd(a.value, kIdxDim * kIdxDim * 4u), rd(a.gate, kIdxDim * kIdxDim * 4u), wr(a.raw + uint64_t(a.pos % kRawRing) * 512u, 512);
        if (a.reset_sync) { refuse(a.pad != attn::kISync || a.pad > x.block); wr(a.reset_sync,4*a.pad); }
        if (!a.keys) refuse(a.pos < kMirrored);
        if (a.keys && a.pos % kPool == kPool - 1u) {
            if (a.screen) wr(a.screen+uint64_t(key_row(a.pos/kPool))*kScreenBytes,kScreenBytes);
            rd(a.ape, kPool * kIdxDim * 4u), rd(a.c_norm, kIdxDim * 4u), rd(a.pool_rope, kRot * 4u), wr(a.keys + uint64_t(key_row(a.pos / kPool)) * kIdxDim * 4u, kIdxDim * 4u);
            for (uint32_t i = 1; i < kPool; ++i) rd(a.raw + uint64_t((a.pos - i) % kRawRing) * 512u, 512);
        }
        return e; } }
    { attn::IndexScanKA a; if (is("vj_hy41_index_scan",a)) {
        refuse(x.gx!=attn::kIGroups || x.block!=256 || a.n<a.n0 || a.n0<attn::kPick || a.card>=3 || a.epoch!=0 || !a.list);
        rd(a.qa,4096); rd(a.qa_norm,4096); rd(a.w,64); rd(a.q_b,kIdxHeads*kIdxDim*q8_stride(kQRank)); rd(a.rope,256);
        auto span=[&](uint64_t start,uint64_t count){ if (count) {rd(a.keys+start*512,count*512); rd(a.screen+start*kScreenBytes,count*kScreenBytes);} };
        span(a.t0,a.n0); span(a.t1,a.n-a.n0);
        wr(a.tmp,4*attn::scan_tmp(a.n)); wr(a.sync,4*attn::kISync); wr(a.list,stripe::kList);
        for (auto v:a.tx) wr(v,stripe::kList);
        return e; } }
    { attn::IndexMergeKA a; if (is("vj_hy41_index_merge",a)) {
        refuse(x.gx!=1 || x.block!=256 || a.card>=3 || a.own<kMirroredPools || a.own>=kMaxContext/kPool);
        rd(a.list,stripe::kList); for (auto v:a.rx) rd(v,stripe::kList);
        wr(a.sel,4*(kTopPools+2)); wr(a.status,4); if (a.sel_flag) wr(a.sel_flag,4); return e; } }
    { stripe::Score a; if (is("vj_hy41_stripe_score",a)) {
        refuse(x.gx!=32 || x.block!=512 || a.card>=3 || a.tiles>kCacheTiles || a.tiles<=key_row(a.pos/kPool));
        rd(a.qh,32*kKvRow*4); rd(a.sel,4*(kTopPools+2)); rd(a.cache,uint64_t(a.tiles)*kPool*kCacheRowBytes);
        rd(a.scan_status,4); wr(a.status,4);
        for (unsigned c=0;c<3;c++) wr(a.dst[c],head_range(0,c).count*stripe::kPerHead*sizeof(Cell));
        return e; } }
    { StripeCoreKA a; if (is("vj_hy41_stripe_core",a)) {                       // the rule of the launch it replaces, plus its own two buffers
        Launch s{};
        if (!stripe_core_spans(x,s,[&](uint64_t va,uint64_t n,const char*){wr(va,n);return true;})) { refuse(true); return e; }
        for (const Extent& q:extents(s)) e.push_back(q);
        return e; } }
    { stripe::Values a; if (is("vj_hy41_stripe_values",a)) {
        const uint64_t nh=a.groups ? x.gx/a.groups : 0;
        refuse(nh<10 || nh>11 || a.groups>64 || x.gx!=nh*a.groups || x.block!=256);
        for (auto v:a.src) rd(v,nh*stripe::kPerHead*sizeof(Cell));
        rd(a.sinks,4*nh); rd(a.v_b,nh*kHeadDim*q8_stride(kKvRank)); rd(a.gate,4*nh*kHeadDim); wr(a.o,4*nh*kHeadDim); wr(a.status,4); return e; } }
    { IndexQueryKA a; if (is("vj_hy41_index_query", a)) { wr(a.iq, kIdxHeads * kIdxDim * 4u), rd(a.rope, kRot * 4u); return e; } }
    { IndexScoreKA a; if (is("vj_hy41_index_score", a)) { rd(a.iq, kIdxHeads * kIdxDim * 4u), rd(a.w, kIdxHeads * 4u), rd(a.keys, uint64_t(key_row(a.n - 1u) + 1u) * kIdxDim * 4u), wr(a.score, a.n * 4ull), refuse(x.gx * 256u < a.n); return e; } }
    { IndexPickKA a; if (is("vj_hy41_index_pick", a)) { rd(a.score, a.n * 4ull), wr(a.sel, kTopPools * 4u), refuse(a.n < kTopPools - 1u); return e; } }
    { EngramKA a; if (is("vj_hy41_engram_rows", a)) { rd(a.rows, 6144), rd(a.norm, 6144), wr(a.rn, 6144); return e; }
      if (is("vj_hy41_engram_apply", a)) { rd(a.kv, 61440), rd(a.kv_b, 61440), rd(a.gate, kWide * 4u), rd(a.scale, kWide * 4u), rd(a.gamma, kDim * 4u), wr(a.streams, kWide * 4u); return e; } }
    { BeginKA a; if (is("vj_hy41_begin", a)) { rd(a.embedding, kDim * 4u), wr(a.streams, kWide * 4u); return e; } }
    { ArgmaxKA a; if (is("vj_hy41_argmax", a)) { rd(a.logits, a.n * 4ull), wr(a.best, 8); return e; } }
    { CopyKA a; if (is("vj_hy41_copy", a)) { if (a.src) rd(a.src, a.words * 4u); wr(a.dst, a.words * 4u); return e; } }
    refuse(true);                                            // a kernel without a rule
    return e;
}

struct Region { uint64_t bytes; std::string name; bool weight; std::map<uint64_t, uint64_t> used; bool track = false; };   // used: ranges [begin, end) that launches touch, merged; for weights and with track
class Bounds {
public:
    std::string error;
    std::map<uint64_t, Region> regions;                      // by address, one map per card (with the inboxes of its peers)
    void add(uint64_t va, uint64_t bytes, const std::string& name, bool weight) { regions[va] = {bytes, name, weight, {}}; }
    bool check(const std::vector<Launch>& list) {
        for (size_t i = 0; i < list.size(); ++i) for (const Extent& e : extents(list[i])) {
            auto r = regions.upper_bound(e.va);
            const auto say = [&](const std::string& m) { error = "launch " + std::to_string(i) + " (" + list[i].what + ", layer " + std::to_string(list[i].layer) + "): " + m; return false; };
            if (r == regions.begin()) return say("address outside every buffer, or a grid or stride that does not fit");
            --r;
            if (e.va + e.bytes > r->first + r->second.bytes) return say("leaves " + r->second.name);
            if (e.write && r->second.weight) return say("writes into the weights " + r->second.name);
            if (!r->second.weight && !r->second.track) continue;
            uint64_t a = e.va, b = e.va + e.bytes;
            auto& u = r->second.used;
            for (auto n = u.begin(); n != u.end();) if (n->first <= b && a <= n->second) a = std::min(a, n->first), b = std::max(b, n->second), n = u.erase(n); else ++n;
            u[a] = b;
        }
        return true;
    }
};
}  // namespace vegajet::hy41
