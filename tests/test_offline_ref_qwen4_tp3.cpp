// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU reference oracle for Qwen4 Flash-Next (qwen4exp) at TP=3.
//
// The header is the real one: tests/fixtures/gguf_headers/qwen4exp_flash_next.manifest is rebuilt as a sparse GGUF
// of the real logical size (4 shards, 1224 tensors, no payload), so every dimension and every per-layer mixer this
// oracle reasons about is read from the file, never hard-coded.
//
//   * TP=3 split arithmetic (core/vm_split_policy.cpp) against an independent Hamilton apportionment: the 12 gated
//     GQA layers split by whole heads (24 q heads -> 8/8/8, and since 2 KV heads cannot cover 3 ranks the head
//     adjacent to a rank boundary is replicated: 1/2/1), the FF ranks split in 32-row policy units (or 64 in this
//     fixture), and the GDN layers' q|k|v bands (16 K groups -> 5/5/6, each owning 3 of the 48 V heads) tile exactly;
//   * the multi-range inventory: which tensors the policy splits into several disjoint row bands per rank (the GDN
//     family), asserted exactly so the engine's adapter work has a precise target and nothing else hides in it;
//   * the math the Qwen4-specific pieces depend on: partial RoPE (base 1e7 over 64 of 256 dims), the
//     ffn_gate_inp_shexp scalar sigmoid gate, one GDN step, RMS / L2 norm, and the PLE n-gram row hash.
//
// No device node, no /sys path, no network, nothing written outside a temporary directory.
#include "core/gguf_reader.hpp"
#include "core/sharder.hpp"
#include "core/tp_shares.hpp"
#include "core/vm_split_policy.hpp"
#include "models/model_blueprints.hpp"
#include "models/qwen4exp/qwen4exp_ref.hpp"
#include "tests/offline_qa_manifest.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

namespace {

using vegajet::blueprint::Dims;
using vegajet::blueprint::Description;
using vegajet::blueprint::Mixer;
using vegajet::shard::Range;

int failures = 0;

void check(bool ok, const std::string& what, const std::string& detail = std::string()) {
    if (!ok) ++failures;
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
}

std::string join(const std::vector<uint64_t>& v) {
    std::string s;
    for (size_t i = 0; i < v.size(); ++i) {
        if (i) s += '/';
        s += std::to_string(v[i]);
    }
    return s;
}

std::vector<uint64_t> sizes(const std::vector<Range>& r) {
    std::vector<uint64_t> s;
    for (const auto& x : r) s.push_back(x.size());
    return s;
}

std::vector<uint64_t> sizes(const std::vector<std::vector<Range>>& p) {
    std::vector<uint64_t> s;
    for (const auto& rank : p) {
        uint64_t n = 0;
        for (const auto& x : rank) n += x.size();
        s.push_back(n);
    }
    return s;
}

// tiles / covers / same_ranges / split_shape live in tests/offline_qa_manifest.hpp, so the qwen4exp and HY4 oracles
// reason about the same "what the engine hands the policy" rule instead of each keeping its own copy.
using vjqa::covers;
using vjqa::same_ranges;
using vjqa::tiles;

std::vector<Range> flatten(const vegajet::vmsplit::Split& sp, uint32_t tp) {
    std::vector<Range> all;
    for (uint32_t r = 0; r < tp; ++r)
        for (const auto& x : sp.of_rank(r)) all.push_back(x);
    return all;
}

// measured sustained bandwidth of the three cards (2026-12-01): the card on the x8 slot is the slow one
std::vector<double> rig_weights() { return {839.772, 745.105, 841.528}; }

vegajet::vmsplit::Context ctx_of(const Description& d, uint32_t tp) {
    vegajet::vmsplit::Context c;
    c.dims = &d.dims;
    c.desc = &d;
    c.tp = tp;
    c.weights = rig_weights();
    return c;
}

// The layer-relative role: "blk.12.ssm_out.weight" -> "ssm_out.weight"
std::string role_of(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return name;
    const size_t dot = name.find('.', 4);
    return dot == std::string::npos ? name : name.substr(dot + 1);
}

using vjqa::split_shape;

// deterministic sample in [0, 1): the oracles need a fixed input, not randomness
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    double next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return double((s >> 11) & ((1ull << 53) - 1)) / double(1ull << 53);
    }
    float f(float lo, float hi) { return lo + float(next()) * (hi - lo); }
};

// ---- header --------------------------------------------------------------------------------------------------
void header(const Description& d) {
    const Dims& D = d.dims;
    check(d.arch == "qwen4exp", "the fixture binds qwen4exp", d.arch);
    check(D.n_layers == 48 && D.nextn_layers == 0, "48 trunk layers, no MTP block", std::to_string(D.n_layers));
    check(d.count(Mixer::Gdn) == 36 && d.count(Mixer::Gqa) == 12, "36 GDN + 12 gated-GQA layers",
          std::to_string(d.count(Mixer::Gdn)) + " + " + std::to_string(d.count(Mixer::Gqa)));
    bool pattern = true;
    for (uint32_t L = 0; L < D.n_layers; ++L) pattern = pattern && (d.mixer[L] == Mixer::Gqa) == ((L + 1) % 4 == 0);
    check(pattern, "full attention every 4th layer (full_attention_interval 4)");
    bool idx = true;
    for (uint32_t L = 0; L < D.n_layers; ++L) idx = idx && d.sparse_indexer[L] == (d.mixer[L] == Mixer::Gqa);
    check(idx, "the QSA indexer rides on the attention layers only");
    check(D.d_model == 2560 && D.vocab == 248320, "d_model 2560, vocab 248320",
          std::to_string(D.d_model) + " / " + std::to_string(D.vocab));
    check(D.n_q_heads == 24 && D.n_kv_heads == 2 && D.head_dim == 256, "24 q heads / 2 KV heads / 256 dims",
          std::to_string(D.n_q_heads) + "/" + std::to_string(D.n_kv_heads) + "/" + std::to_string(D.head_dim));
    check(D.gdn_k_groups == 16 && D.gdn_v_heads == 48 && D.gdn_k_dim == 128 && D.gdn_v_dim == 128,
          "GDN 16 K groups x 128, 48 V heads x 128",
          std::to_string(D.gdn_k_groups) + "x" + std::to_string(D.gdn_k_dim) + ", " + std::to_string(D.gdn_v_heads) +
              "x" + std::to_string(D.gdn_v_dim));
    check(D.conv_kernel == 4, "ssm conv kernel 4", std::to_string(D.conv_kernel));
    check(D.n_experts == 512 && D.top_k == 10 && D.expert_ff == 640 && D.shared_ff == 640,
          "512 experts, top 10, 640 wide (shared expert 640)");
    check(D.expert_gating == 1 && D.expert_norm == 0, "softmax router, no renormalisation",
          std::to_string(D.expert_gating) + "/" + std::to_string(D.expert_norm));
    check(D.hc_streams == 4 && D.hc_rank == 320, "4-stream hyper-connections, rank 320",
          std::to_string(D.hc_streams) + "/" + std::to_string(D.hc_rank));
    check(D.idx_heads == 4 && D.idx_dim == 128 && D.idx_top_k == 2048, "QSA 4 x 128, top 2048");
    check(D.rope_base == 1e7f && D.rope_dims == 64, "RoPE base 1e7 over 64 of 256 dims",
          std::to_string(double(D.rope_base)) + " / " + std::to_string(D.rope_dims));
    check(D.ple_dim == 160 && D.engram_ngram == 3 && D.ngram_lookups == 16, "PLE 160 wide, 3-gram, 16 lookups",
          std::to_string(D.ple_dim) + "/" + std::to_string(D.engram_ngram) + "/" + std::to_string(D.ngram_lookups));
    check(d.table_layers == std::vector<uint32_t>{1}, "the n-gram table injects on layer 1");
    check(D.engram_rows == 320001536ull, "the table is 320001536 rows", std::to_string(D.engram_rows));
    check(!d.engram.present(), "the PLE form carries no Engram hash (that is HY4's shape)");
}

// ---- TP=3 split ----------------------------------------------------------------------------------------------
void split(const Description& d, const vegajet::GgufFile& f, bool verbose) {
    const vegajet::vmsplit::Context c = ctx_of(d, 3);
    const auto disk = vjqa::with_disk_blocks(c, f);
    const Dims& D = d.dims;
    const std::vector<double> w = rig_weights();
    check(disk.ff_unit == 64 && disk.attn_out_block == 256,
          "fixture context: Q2_0 FF down gives 64; Q6_K attention output gives 256",
          std::to_string(disk.ff_unit) + "/" + std::to_string(disk.attn_out_block));

    // (a) the 32-row policy-only MoE check (plan_rows -> apportion_min_one).
    const auto want_ff = vjqa::apportion_min_one(D.expert_ff / 32, w);
    std::vector<uint64_t> ff_rows;
    for (uint64_t u : want_ff) ff_rows.push_back(u * 32);
    check(ff_rows == std::vector<uint64_t>{224, 192, 224}, "640 FF rows apportion to 224/192/224", join(ff_rows));
    const auto gate = vegajet::vmsplit::split_for(c, "blk.0.ffn_gate_exps.weight", D.expert_ff, D.d_model, false);
    check(gate.mode == vegajet::vmsplit::Mode::Rows && !gate.multi_range() && !gate.gap,
          "expert gate rows split in 32-row units", gate.why);
    check(sizes(gate.ranges) == ff_rows, "the expert gate ranks match the apportionment", join(sizes(gate.ranges)));
    check(tiles(gate.ranges, D.expert_ff), "the FF ranks tile all 640 rows");
    const auto down = vegajet::vmsplit::split_for(c, "blk.0.ffn_down_exps.weight", D.d_model, D.expert_ff, false);
    check(down.mode == vegajet::vmsplit::Mode::Cols && sizes(down.ranges) == ff_rows,
          "the down projection takes the same FF columns", join(sizes(down.ranges)));
    check(tiles(down.ranges, D.expert_ff), "the down projection's K slices tile all 640 columns");
    const auto up = vegajet::vmsplit::split_for(c, "blk.0.ffn_up_shexp.weight", D.shared_ff, D.d_model, false);
    check(sizes(up.ranges) == ff_rows, "the shared expert splits the same way", join(sizes(up.ranges)));

    // the rig's documented 1024-row case: a plain 352/320/352
    const auto doc = vegajet::vmsplit::split_for(c, "blk.0.ffn_gate.weight", 1024, D.d_model, false);
    check(sizes(doc.ranges) == std::vector<uint64_t>{352, 320, 352}, "a 1024-row FF -> 352/320/352",
          join(sizes(doc.ranges)));

    // (b) whole-head splits on the 12 GQA layers: 24 query heads -> 8/8/8. The GGUF packs a query and gate
    // for every head, whereas the output projection consumes just the query-head-width activations.
    const auto want_q = vjqa::apportion_min_one(D.n_q_heads, w);
    check(want_q == std::vector<uint64_t>{8, 8, 8}, "24 query heads apportion to 8/8/8", join(want_q));
    std::vector<Range> want_qr, want_out;
    uint64_t at = 0;
    for (uint64_t h : want_q) {
        want_out.push_back({at, at + h * D.head_dim});
        want_qr.push_back({2 * at, 2 * want_out.back().end});
        at += h * D.head_dim;
    }
    const auto* q_tensor = f.tensor("blk.3.attn_q.weight");
    check(q_tensor && q_tensor->n_dims == 2 && q_tensor->ne[0] == 2560 && q_tensor->ne[1] == 12288,
          "blk.3.attn_q is stored [2560, 12288] (query + gate)");
    if (!q_tensor) return;
    const auto q_shape = split_shape(*q_tensor);
    const auto q = vegajet::vmsplit::split_for(disk, q_tensor->name, q_shape.rows, q_shape.cols, q_shape.vector);
    check(q.mode == vegajet::vmsplit::Mode::Rows && !q.gap && same_ranges(q.ranges, want_qr) &&
              same_ranges(q.ranges, {{0, 4096}, {4096, 8192}, {8192, 12288}}) && tiles(q.ranges, q_shape.rows),
          "packed attn_q rows: [0,4096)/[4096,8192)/[8192,12288)", q.why + ": " + join(sizes(q.ranges)));

    // 2 KV heads cannot cover 3 ranks (split_q_kv refuses), so head_ranges gives each rank the KV heads that
    // cover its query heads: group = 24/2 = 12, q [0,8)/[8,16)/[16,24) -> KV 1/2/1, both heads held by rank 1.
    // That replication is the documented cost of the geometry, not a silent gap.
    const auto k = vegajet::vmsplit::split_for(c, "blk.3.attn_k.weight", uint64_t(D.n_kv_heads) * D.head_dim,
                                               D.d_model, false);
    check(k.mode == vegajet::vmsplit::Mode::Rows && !k.gap, "attn_k splits its 2 KV heads", k.why);
    std::vector<uint64_t> kv;
    for (const auto& x : k.ranges) kv.push_back(x.size() / D.head_dim);
    check(kv == std::vector<uint64_t>{1, 2, 1}, "KV heads 1/2/1 (the boundary head is replicated)", join(kv));
    check(covers(k.ranges, uint64_t(D.n_kv_heads) * D.head_dim), "every KV head is held by at least one rank");
    check(!tiles(k.ranges, uint64_t(D.n_kv_heads) * D.head_dim),
          "the KV ranges deliberately do not tile: rank 1 overlaps its neighbours");

    const auto* out_tensor = f.tensor("blk.3.attn_output.weight");
    check(out_tensor && out_tensor->n_dims == 2 && out_tensor->ne[0] == 6144 && out_tensor->ne[1] == 2560,
          "blk.3.attn_output is stored [6144, 2560] (no gate columns)");
    if (!out_tensor) return;
    const auto out_shape = split_shape(*out_tensor);
    const auto out = vegajet::vmsplit::split_for(disk, out_tensor->name, out_shape.rows, out_shape.cols,
                                                out_shape.vector);
    check(out.mode == vegajet::vmsplit::Mode::Cols && !out.gap && same_ranges(out.ranges, want_out) &&
              same_ranges(out.ranges, {{0, 2048}, {2048, 4096}, {4096, 6144}}) && tiles(out.ranges, out_shape.cols),
          "attn_output columns: [0,2048)/[2048,4096)/[4096,6144)", out.why + ": " + join(sizes(out.ranges)));

    // (c) GDN: K groups by bandwidth (shard::apportion, not the min-one variant), each owning 3 V heads
    const uint64_t qk = uint64_t(D.gdn_k_groups) * D.gdn_k_dim, v = uint64_t(D.gdn_v_heads) * D.gdn_v_dim;
    const auto want_kg = vjqa::apportion_units(D.gdn_k_groups, w);
    check(want_kg == std::vector<uint64_t>{5, 5, 6}, "16 K groups apportion to 5/5/6", join(want_kg));
    const auto qkv = vegajet::vmsplit::split_for(c, "blk.0.attn_qkv.weight", 2 * qk + v, D.d_model, false);
    check(qkv.mode == vegajet::vmsplit::Mode::Rows && qkv.multi_range(),
          "attn_qkv is a multi-range (q|k|v band) split", qkv.why);
    check(qkv.pieces.size() == 3, "one piece list per rank", std::to_string(qkv.pieces.size()));
    check(tiles(flatten(qkv, 3), 2 * qk + v), "the q|k|v bands tile all 10240 rows");
    const uint64_t per = D.gdn_v_heads / D.gdn_k_groups;  // 3 V heads per K group
    bool shape_ok = true, bands_ok = true;
    for (uint32_t r = 0; r < 3 && r < qkv.pieces.size(); ++r) {
        const auto& p = qkv.pieces[r];
        shape_ok = shape_ok && p.size() == 2 + per;
        bands_ok = bands_ok && p.size() >= 2 && p[0].size() == want_kg[r] * D.gdn_k_dim &&
                   p[1].begin == qk + p[0].begin && p[1].size() == p[0].size();
        for (size_t b = 2; b < p.size(); ++b) {
            // V head h lives in K group h % 16, so slot s of this rank starts at (s * 16 + first group) * v_dim
            bands_ok = bands_ok && p[b].begin == 2 * qk + (uint64_t(b - 2) * D.gdn_k_groups + p[0].begin / D.gdn_k_dim) *
                                                                D.gdn_v_dim;
        }
    }
    check(shape_ok, "each rank takes its K groups' q and k rows plus one v band per V slot");
    check(bands_ok, "the v bands start at their slot's global head offset");
    const auto conv = vegajet::vmsplit::split_for(c, "blk.0.ssm_conv1d.weight", 2 * qk + v, D.conv_kernel, false);
    check(conv.why.find("conv channels") != std::string::npos && tiles(flatten(conv, 3), 2 * qk + v),
          "ssm_conv1d follows the same q|k|v pieces (depthwise, no reduction)", conv.why);
    const auto ssm_out = vegajet::vmsplit::split_for(c, "blk.0.ssm_out.weight", D.d_model, v, false);
    check(ssm_out.mode == vegajet::vmsplit::Mode::Cols && ssm_out.multi_range(),
          "ssm_out takes the V-head bands of its input columns", ssm_out.why);
    check(tiles(flatten(ssm_out, 3), v), "the ssm_out K bands tile all 6144 V columns");
    bool aligned = true;
    for (const auto& x : flatten(ssm_out, 3)) aligned = aligned && x.begin % 32 == 0 && x.end % 32 == 0;
    check(aligned, "ssm_out K slices align under the 32-element policy context (fixture gap checked below)");
    const auto dt = vegajet::vmsplit::split_for(c, "blk.0.ssm_dt.bias", D.gdn_v_heads, 1, true);
    check(dt.mode == vegajet::vmsplit::Mode::Vector && dt.multi_range(), "ssm_dt.bias splits per V head", dt.why);
    check(sizes(dt.pieces) == std::vector<uint64_t>{uint64_t(per) * want_kg[0], uint64_t(per) * want_kg[1],
                                                    uint64_t(per) * want_kg[2]},
          "one dt scalar per V head of the rank's K groups", join(sizes(dt.pieces)));
    check(vegajet::vmsplit::split_for(c, "blk.0.ssm_norm.weight", D.gdn_v_dim, 1, true).mode ==
              vegajet::vmsplit::Mode::Replicate,
          "ssm_norm is one gamma shared by every V head (replicated)");

    // (d) replicated families: the router, the head, the embedding, the indexer, the stream mixers, PLE
    for (const char* n : {"blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_inp_shexp.weight", "token_embd.weight",
                          "output.weight", "blk.3.indexer.q_proj.weight", "blk.3.indexer.k_proj.weight",
                          "blk.0.hc_attn_down.weight", "blk.0.hc_ffn_up.weight", "output_hc_down.weight",
                          "blk.1.ple_key.weight", "blk.1.ple_conv1d.weight"}) {
        const auto sp = vegajet::vmsplit::split_for(c, n, 8, 8, false);
        check(sp.mode == vegajet::vmsplit::Mode::Replicate && !sp.gap, std::string(n) + " is replicated", sp.why);
    }

    // (e) Query actual GGUF records, not the blueprint's allowed alternatives. With the engine's global
    // attention-output block setting, ssm_out falls back despite the 32-element policy split above.
    std::map<std::string, uint32_t> multi, gaps;
    uint32_t split_tensors = 0, replicated = 0, priced = 0, packed_q = 0;
    const std::vector<Range> want_disk_ff{{0, 192}, {192, 384}, {384, 640}};
    std::vector<std::string> table_names;
    for (const auto& t : d.tables) table_names.push_back(t.tensor);
    for (const auto& t : f.tensors()) {
        if (std::find(table_names.begin(), table_names.end(), t.name) != table_names.end()) continue;
        const vjqa::SplitShape sh = split_shape(t);
        ++priced;
        const auto sp = vegajet::vmsplit::split_for(disk, t.name, sh.rows, sh.cols, sh.vector);
        const std::string role = role_of(t.name);
        if (role == "attn_q.weight") {
            ++packed_q;
            check(t.n_dims == 2 && sh.cols == 2560 && sh.rows == 12288 && sp.mode == vegajet::vmsplit::Mode::Rows &&
                      !sp.gap && same_ranges(sp.ranges, want_qr), t.name + " keeps the packed query/gate head ranges",
                  sp.why + ": " + join(sizes(sp.ranges)));
        }
        if (role == "ffn_down_exps.weight")
            check(!sp.gap && sh.cols == 640 && sp.mode == vegajet::vmsplit::Mode::Cols &&
                      same_ranges(sp.ranges, want_disk_ff),
                  t.name + " fixture K slices: [0,192)/[192,384)/[384,640)", join(sizes(sp.ranges)));
        if (sp.gap) {
            ++gaps[role];
            check(role == "ssm_out.weight" && sp.mode == vegajet::vmsplit::Mode::Rows &&
                      sp.why.find("not aligned to its 256-element disk block") != std::string::npos &&
                      sp.ranges.size() == 3 && tiles(sp.ranges, sh.rows),
                  t.name + " reports the fixture's planner fallback", sp.why);
            continue;
        }
        if (sp.mode == vegajet::vmsplit::Mode::Replicate) {
            ++replicated;
            check(sp.why.find("replicated") != std::string::npos, t.name + " says why it is replicated", sp.why);
            continue;
        }
        if (sp.mode == vegajet::vmsplit::Mode::Vector || sp.multi_range()) {
            ++multi[role];
            const uint64_t limit = sp.mode == vegajet::vmsplit::Mode::Cols ? sh.cols : sh.rows;
            check(tiles(flatten(sp, 3), limit), t.name + " bands tile their dimension", join(sizes(sp.pieces)));
            continue;
        }
        ++split_tensors;
        const uint64_t limit = sp.mode == vegajet::vmsplit::Mode::Cols ? sh.cols : sh.rows;
        check(sp.ranges.size() == 3, t.name + " covers 3 ranks", std::to_string(sp.ranges.size()));
        if (sp.ranges.empty()) continue;
        // The 2 KV heads at TP=3 land on a rank boundary, so attn_k / attn_v replicate one head instead of
        // partitioning: coverage is the right law there, exact tiling everywhere else.
        if (role == "attn_k.weight" || role == "attn_v.weight")
            check(covers(sp.ranges, limit), t.name + " covers every KV head (one is replicated)",
                  join(sizes(sp.ranges)));
        else
            check(tiles(sp.ranges, limit), t.name + " tiles its split dimension", join(sizes(sp.ranges)));
    }
    std::map<std::string, uint32_t> want_multi;
    for (const char* r : {"attn_qkv.weight", "attn_gate.weight", "ssm_conv1d.weight",
                          "ssm_alpha.weight", "ssm_beta.weight", "ssm_dt.bias", "ssm_a"})
        want_multi[r] = d.count(Mixer::Gdn);
    check(priced == 1223 && packed_q == 12, "inventory covers 1223 non-table tensors and all 12 packed Q records");
    check(gaps == std::map<std::string, uint32_t>{{"ssm_out.weight", 36}},
          "fixture planner gap inventory: exactly 36 ssm_out projections fall back on 256-element alignment");
    check(multi == want_multi, "the fixture TP=3 multi-range inventory is exactly seven tensors per GDN layer",
          std::to_string(multi.size()) + " roles");
    for (const auto& entry : multi)
        if (want_multi.find(entry.first) == want_multi.end())
            std::printf("  unexpected multi-range role: %s\n", entry.first.c_str());
    std::printf("  qwen4exp TP=3: %u tensors priced, %u row/column splits, %u replicated, %u multi-range roles\n", priced,
                split_tensors, replicated, uint32_t(multi.size()));
    if (verbose)
        for (const auto& entry : multi)
            std::printf("  multi-range (engine adapter pending): %-20s x %u\n", entry.first.c_str(), entry.second);
}

// ---- partial RoPE: base 1e7, 64 of 256 dims -------------------------------------------------------------------
void rope_oracle() {
    const int n_rot = 64, head = 256;
    Rng rng(0x51574e34u);
    std::vector<float> x(head);
    for (int i = 0; i < head; ++i) x[i] = rng.f(-1.5f, 1.5f);

    // pos 0 is the identity, exactly: cos = 1, sin = 0
    std::vector<float> y = x;
    vegajet::qwen4exp::refops::rope_neox(y.data(), n_rot, 0, 1e7f);
    check(y == x, "RoPE at position 0 is bit-exact identity");

    for (int64_t pos : {1, 7, 64}) {
        y = x;
        vegajet::qwen4exp::refops::rope_neox(y.data(), n_rot, pos, 1e7f);
        bool tail = true;
        for (int i = n_rot; i < head; ++i) tail = tail && y[i] == x[i];
        check(tail, "dims past the rotary width are untouched (pos " + std::to_string(pos) + ")");
        // independent table: pair i <-> i + n_rot/2 (neoX), theta_i = pos * base^(-2i/n_rot)
        double worst = 0.0;
        bool norm = true;
        const double scale = std::pow(1e7, -2.0 / double(n_rot));
        double theta = double(pos);
        for (int i = 0; i < n_rot / 2; ++i) {
            const double c = std::cos(theta), s = std::sin(theta);
            const double e0 = double(x[i]) * c - double(x[i + n_rot / 2]) * s;
            const double e1 = double(x[i]) * s + double(x[i + n_rot / 2]) * c;
            worst = std::max(worst, std::fabs(e0 - double(y[i])));
            worst = std::max(worst, std::fabs(e1 - double(y[i + n_rot / 2])));
            const double p0 = std::hypot(double(x[i]), double(x[i + n_rot / 2]));
            const double p1 = std::hypot(double(y[i]), double(y[i + n_rot / 2]));
            norm = norm && std::fabs(p0 - p1) <= 1e-5 * std::max(1.0, p0);
            theta *= scale;
        }
        // the angle is accumulated in float by both ggml's table and this kernel, so 1e-3 is the float bound
        check(worst <= 1e-3, "the rotation matches the independent theta table (max |diff| " + std::to_string(worst) + ")");
        check(norm, "each rotated pair keeps its norm (pos " + std::to_string(pos) + ")");
    }

    // the base is not decorative: at pos 64 the 1e4 default would rotate visibly differently
    std::vector<float> a = x, b = x;
    vegajet::qwen4exp::refops::rope_neox(a.data(), n_rot, 64, 1e7f);
    vegajet::qwen4exp::refops::rope_neox(b.data(), n_rot, 64, 1e4f);
    double diff = 0.0;
    for (int i = 0; i < n_rot; ++i) diff = std::max(diff, std::fabs(double(a[i] - b[i])));
    check(diff > 1e-2, "base 1e7 and base 1e4 are distinguishable at pos 64 (max |diff| " + std::to_string(diff) + ")");
}

// ---- ffn_gate_inp_shexp: one scalar sigmoid per token ---------------------------------------------------------
void shexp_gate_oracle(const Description& d, const vegajet::GgufFile& f) {
    const int dim = 64;
    Rng rng(0x1234u);
    std::vector<float> w(dim), x(dim);
    double dot = 0.0;
    for (int i = 0; i < dim; ++i) {
        w[i] = rng.f(-0.5f, 0.5f);
        x[i] = rng.f(-1.0f, 1.0f);
        dot += double(w[i]) * double(x[i]);
    }
    const double want = 1.0 / (1.0 + std::exp(-dot));
    const float got = vegajet::qwen4exp::refops::sigmoid(float(dot));
    check(std::fabs(double(got) - want) <= 1e-7, "sigmoid(w.x) matches 1/(1+exp(-w.x))",
          std::to_string(double(got)) + " vs " + std::to_string(want));
    check(got > 0.0f && got < 1.0f, "the shared-expert gate is a probability");
    const float lo = vegajet::qwen4exp::refops::sigmoid(-40.0f), hi = vegajet::qwen4exp::refops::sigmoid(40.0f);
    // At +40 the true value is 1 - 4.2e-18, which float rounds to exactly 1.0f; at -40 it is 4.2e-18.
    check(lo < 1e-15f && hi == 1.0f, "sigmoid saturates at both ends (+40 is exactly 1.0f, -40 is 4e-18)",
          std::to_string(double(lo)) + " / " + std::to_string(double(hi)));
    // Strictly increasing only where float still resolves the step: sigmoid(17) already rounds to 1.0f, and
    // consecutive floats are 1 ulp apart near the ends of the walk.
    bool mono = true;
    for (int i = -15; i < 16; ++i)
        mono = mono && vegajet::qwen4exp::refops::sigmoid(float(i)) < vegajet::qwen4exp::refops::sigmoid(float(i + 1));
    check(mono, "sigmoid is strictly increasing over [-15, 16]");
    // the tensor is one output row, replicated: every rank needs the same scalar
    const auto* t = f.tensor("blk.0.ffn_gate_inp_shexp.weight");
    check(t && t->n_dims == 1 && t->ne[0] == d.dims.d_model,
          "ffn_gate_inp_shexp is stored as a single d_model dot product");
}

// ---- one GDN step, RMS / L2 norm, PLE rows -------------------------------------------------------------------
void math_oracle() {
    const int dfl = 16;
    Rng rng(0x9e37u);
    std::vector<float> q(dfl), k(dfl), v(dfl);
    std::vector<double> sd(double(dfl) * dfl);
    for (int i = 0; i < dfl; ++i) {
        q[i] = rng.f(-1, 1);
        k[i] = rng.f(-1, 1);
        v[i] = rng.f(-1, 1);
        for (int j = 0; j < dfl; ++j) sd[size_t(j) * dfl + i] = rng.f(-0.5f, 0.5f);
    }
    std::vector<float> sf(sd.begin(), sd.end()), out(dfl);
    const float g = -0.3f, beta = 0.4f;
    vegajet::qwen4exp::refops::gdn_step(sf.data(), q.data(), k.data(), v.data(), g, beta, out.data(), dfl);
    // reference: the same op order, accumulated in double
    std::vector<double> ref_state(sd);
    const double decay = std::exp(double(g));
    for (auto& z : ref_state) z *= decay;
    std::vector<double> delta(dfl);
    for (int j = 0; j < dfl; ++j) {
        double sum = 0.0;
        for (int i = 0; i < dfl; ++i) sum += ref_state[size_t(j) * dfl + i] * double(k[i]);
        delta[j] = (double(v[j]) - sum) * double(beta);
    }
    for (int j = 0; j < dfl; ++j)
        for (int i = 0; i < dfl; ++i) ref_state[size_t(j) * dfl + i] += double(k[i]) * delta[j];
    double worst = 0.0, worst_state = 0.0;
    for (int j = 0; j < dfl; ++j) {
        double sum = 0.0;
        for (int i = 0; i < dfl; ++i) sum += ref_state[size_t(j) * dfl + i] * double(q[i]);
        worst = std::max(worst, std::fabs(sum / std::sqrt(double(dfl)) - double(out[j])));
    }
    for (size_t i = 0; i < sd.size(); ++i) worst_state = std::max(worst_state, std::fabs(ref_state[i] - double(sf[i])));
    check(worst <= 2e-5 && worst_state <= 2e-6, "one GDN step matches the double reference",
          "out " + std::to_string(worst) + ", state " + std::to_string(worst_state));

    // RMS norm: double-accumulated mean square, then a per-channel gamma
    std::vector<float> x(dfl), w(dfl), y(dfl);
    for (int i = 0; i < dfl; ++i) {
        x[i] = rng.f(-2, 2);
        w[i] = rng.f(0.5f, 1.5f);
    }
    const float eps = 1e-6f;
    vegajet::qwen4exp::refops::rms_norm(x.data(), y.data(), dfl, eps, w.data());
    double ss = 0.0;
    for (float z : x) ss += double(z) * z;
    const double rn = 1.0 / std::sqrt(ss / dfl + eps);
    double dmax = 0.0;
    for (int i = 0; i < dfl; ++i) dmax = std::max(dmax, std::fabs(double(x[i]) * rn * double(w[i]) - double(y[i])));
    check(dmax <= 1e-6, "rms_norm matches the double reference", std::to_string(dmax));

    // L2 norm is the GDN q/k normalisation: x / sqrt(sum(x^2) + eps)
    std::vector<float> l(x);
    vegajet::qwen4exp::refops::l2_norm(l.data(), dfl, eps);
    double sql = 0.0;
    for (float z : x) sql += double(z) * z;
    const double il = 1.0 / std::sqrt(sql + eps);
    dmax = 0.0;
    for (int i = 0; i < dfl; ++i) dmax = std::max(dmax, std::fabs(double(x[i]) * il - double(l[i])));
    check(dmax <= 1e-6, "l2_norm matches x / sqrt(sum(x^2) + eps)", std::to_string(dmax));

    // PLE: an EOS in the window resets everything at or before it; its own EOS does not cut its context
    const int32_t toks[5] = {5, 6, 9, 7, 8};
    int64_t ctx[3];
    vegajet::qwen4exp::refops::ple_context(toks, 4, 3, 9, ctx);
    check(ctx[0] == 8 && ctx[1] == 7 && ctx[2] == 9,
          "PLE context: the current token, its predecessor, then the EOS reset",
          std::to_string(ctx[0]) + "," + std::to_string(ctx[1]) + "," + std::to_string(ctx[2]));
    vegajet::qwen4exp::refops::ple_context(toks, 1, 3, 9, ctx);
    check(ctx[0] == 6 && ctx[1] == 5 && ctx[2] == 9, "PLE context before the sequence start pads with EOS",
          std::to_string(ctx[0]) + "," + std::to_string(ctx[1]) + "," + std::to_string(ctx[2]));
    vegajet::qwen4exp::refops::ple_context(toks, 2, 3, 9, ctx);
    check(ctx[0] == 9 && ctx[1] == 6 && ctx[2] == 5, "the token's own EOS does not cut its own context",
          std::to_string(ctx[0]) + "," + std::to_string(ctx[1]) + "," + std::to_string(ctx[2]));

    // PLE rows: level n hashes ctx[0..n-1] (xor-rolling) and picks one bucket per head from that level's band
    const uint64_t mult[3] = {0x9e3779b97f4a7c15ull, 0xff51afd7ed558ccdull, 0xc4ceb9fe1a85ec53ull};
    const uint32_t off[6] = {0, 10, 100, 200, 1000, 5000};
    const uint32_t voc[6] = {100003, 100019, 100043, 100049, 100057, 100069};
    int32_t rows[6] = {0, 0, 0, 0, 0, 0};
    const int64_t pctx[3] = {41, 42, 43};
    vegajet::qwen4exp::refops::ple_rows(pctx, 3, 3, mult, off, voc, rows);
    bool rows_ok = true;
    for (int n = 2; n <= 3; ++n) {
        uint64_t mixed = uint64_t(pctx[0]) * mult[0];
        for (int j = 1; j < n; ++j) mixed ^= uint64_t(pctx[j]) * mult[j];
        for (int g = 0; g < 3; ++g) {
            const int h = (n - 2) * 3 + g;
            rows_ok = rows_ok && rows[h] == int32_t(mixed % voc[h] + off[h]);
        }
    }
    check(rows_ok, "PLE rows are (xor-rolling hash % vocab) + offset, one band per n-gram level");
    bool in_range = true;
    for (int h = 0; h < 6; ++h) in_range = in_range && rows[h] >= int32_t(off[h]) && rows[h] < int32_t(off[h] + voc[h]);
    check(in_range, "every PLE row lands inside its own head's bucket range");
}

}  // namespace

int main() {
    std::printf("== offline QA reference oracle: qwen4exp (Qwen4 Flash-Next) at TP=3\n");
    const auto shards = vjqa::load_manifest("qwen4exp_flash_next");
    check(shards.size() == 4, "the fixture holds the 4 real shards", std::to_string(shards.size()));
    uint64_t tensors = 0;
    for (const auto& s : shards) tensors += s.tensors.size();
    check(tensors == 1224, "and all 1224 tensors of the real header", std::to_string(tensors));
    if (failures) return 1;

    std::string err;
    vjqa::SparseFixture fixture;
    const bool written = fixture.materialise(shards, &err);
    check(written, "the sparse shards are written", err);
    if (!written) return 1;

    vegajet::GgufFile f;
    const bool opened = vegajet::open_split_set(fixture.first_shard(), f, &err);
    check(opened, "the four shards join as one GGUF", err);
    if (!opened) return 1;
    Description d;
    const bool described = vegajet::blueprint::describe(f, d, &err);
    check(described, "the blueprint describes the real header", err);
    if (!described) return 1;
    header(d);
    if (failures) return 1;
    split(d, f, true);
    rope_oracle();
    shexp_gate_oracle(d, f);
    math_oracle();

    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
