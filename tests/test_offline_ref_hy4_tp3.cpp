// SPDX-License-Identifier: AGPL-3.0-only
// Offline CPU reference oracle for HY4-Flash (hy_v4_flash) at TP=3.
//
// The header is the real one: tests/fixtures/gguf_headers/hy_v4_flash.manifest is rebuilt as a sparse GGUF of the
// real logical size (2 shards, 1380 tensors, no payload). The one thing it cannot carry is the 120832-entry
// engram.token_map, so that array is synthesized at its real length (tests/offline_qa_manifest.hpp); everything
// else -- per-layer head counts, the sliding-window and indexer masks, the dual RoPE bases, the 64 per-layer
// Engram vocabularies -- is read from the file.
//
//   * the geometry: absorbed two-plane MLA (per-head attn_k_b / attn_v_b, q-LoRA, one shared latent KV head),
//     sandwich norms on every layer, 12 layers of 32 heads and 30 of 64, 30 sliding-window layers, a kpool
//     indexer on 12, LatentMoE (ffn_routed_down/up around 512 experts in a 1536-wide latent) after one dense
//     layer, 4-stream hyper-connections and Engram on layers 1/11/21/31;
//   * the TP=3 split arithmetic, against an independent Hamilton apportionment, INCLUDING the places the current
//     policy does not split at all -- each one is asserted by name and count, so the engine's adapter work has a
//     precise target instead of a guess. This oracle therefore records three real gaps rather than hiding them;
//   * the HY4-specific math: the Engram n-gram hash (validity and row bands), the gated-softmax kpool channel of
//     the DSA indexer, and the dual RoPE bases (1e7 on full-attention layers, 1e4 on the sliding-window ones) over
//     the same 64 rotary dims.
//
// No device node, no /sys path, no network, nothing written outside a temporary directory.
#include "core/engram_hash.hpp"
#include "core/gguf_reader.hpp"
#include "core/sharder.hpp"
#include "core/vm_split_policy.hpp"
#include "models/model_blueprints.hpp"
#include "models/qwen4exp/qwen4exp_ref.hpp"
#include "ops/kernels/vj_vm_engram.hpp"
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
using vegajet::blueprint::Ffn;
using vegajet::blueprint::Description;
using vegajet::blueprint::Mixer;
using vegajet::shard::Range;
using vjqa::same_ranges;
using vjqa::split_shape;
using vjqa::tiles;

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

std::string role_of(const std::string& name) {
    if (name.rfind("blk.", 0) != 0) return name;
    const size_t dot = name.find('.', 4);
    return dot == std::string::npos ? name : name.substr(dot + 1);
}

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
void header(const Description& d, const vegajet::GgufFile& f) {
    const Dims& D = d.dims;
    check(d.arch == "hy_v4_flash", "the fixture binds hy_v4_flash", d.arch);
    check(D.n_layers == 42 && D.nextn_layers == 0, "42 trunk layers, no MTP block", std::to_string(D.n_layers));
    check(d.count(Mixer::Mla) == 42, "absorbed MLA on every layer", std::to_string(d.count(Mixer::Mla)));
    check(d.ffn.size() == 42 && d.ffn[0] == Ffn::Dense && d.count(Ffn::LatentMoe) == 41,
          "dense FF on layer 0, LatentMoE on the other 41",
          std::to_string(d.count(Ffn::LatentMoe)) + " latent");
    uint32_t h32 = 0, h64 = 0, windowed = 0, indexed = 0;
    for (uint32_t h : d.q_heads) {
        h32 += h == 32;
        h64 += h == 64;
    }
    for (bool b : d.sliding) windowed += b;
    for (bool b : d.sparse_indexer) indexed += b;
    check(h32 == 12 && h64 == 30, "per-layer query heads: 12 layers of 32, 30 of 64",
          std::to_string(h32) + "/" + std::to_string(h64));
    check(d.q_heads.size() == 42 && d.q_heads[0] == 32 && d.q_heads[2] == 64,
          "the per-layer array is carried, not flattened to the maximum");
    check(windowed == 30, "30 of 42 layers take the sliding window", std::to_string(windowed));
    check(indexed == 12, "the kpool indexer runs on 12 layers", std::to_string(indexed));
    const auto matches_layers = [&](const char* key, const auto& layers) {
        std::vector<int64_t> expected;
        return f.read_int_array(d.arch + "." + key, expected) && expected.size() == 42 &&
               expected.size() == layers.size() && std::equal(expected.begin(), expected.end(), layers.begin());
    };
    check(matches_layers("attention.head_count", d.q_heads), "all 42 query-head counts match the GGUF array");
    check(matches_layers("attention.sliding_window_pattern", d.sliding), "the sliding-window mask matches the GGUF by layer");
    check(matches_layers("attention.indexer.types", d.sparse_indexer), "the kpool indexer mask matches the GGUF by layer");
    check(D.d_model == 3072 && D.vocab == 120832, "d_model 3072, vocab 120832",
          std::to_string(D.d_model) + " / " + std::to_string(D.vocab));
    // absorbed MLA geometry
    check(D.q_lora == 1024 && D.kv_lora == 512, "q-LoRA 1024, shared latent KV 512",
          std::to_string(D.q_lora) + "/" + std::to_string(D.kv_lora));
    check(D.qk_rope == 64 && D.qk_nope == 192 && D.v_head_dim == 256 && D.n_kv_heads == 1,
          "64 rope + 192 nope = a 256-wide MLA key, 256-wide value, one shared KV head",
          std::to_string(D.qk_rope) + "+" + std::to_string(D.qk_nope) + "/" + std::to_string(D.v_head_dim));
    check(D.swa_window == 512, "sliding window 512", std::to_string(D.swa_window));
    // dual RoPE: full-attention layers and windowed layers rotate with different bases
    check(D.rope_base == 1e7f, "rope.freq_base 1e7", std::to_string(double(D.rope_base)));
    check(D.rope_dims == 64, "64 rotary dims of the 256-wide key", std::to_string(D.rope_dims));
    bool swa_note = false;
    for (const auto& n : d.notes) swa_note = swa_note || (n.find("freq_base_swa") != std::string::npos &&
                                                         n.find("10000") != std::string::npos);
    check(swa_note, "the description records the second base (rope.freq_base_swa 1e4) instead of dropping it");
    // LatentMoE
    check(D.n_experts == 512 && D.top_k == 16 && D.expert_ff == 1536 && D.latent == 1536 && D.dense_ff == 13824,
          "512 experts, top 16, 1536 wide in a 1536 latent; the dense layer is 13824 wide",
          std::to_string(D.n_experts) + "x" + std::to_string(D.expert_ff) + " latent " + std::to_string(D.latent));
    check(D.shared_ff == 1536, "one 1536-wide shared expert", std::to_string(D.shared_ff));
    check(D.expert_gating == 2 && D.expert_norm == 1, "sigmoid router with renormalised weights",
          std::to_string(D.expert_gating) + "/" + std::to_string(D.expert_norm));
    check(std::fabs(D.expert_scale - 3.998f) < 1e-6f, "expert_weights_scale 3.998",
          std::to_string(double(D.expert_scale)));
    // DSA / kpool indexer
    check(D.idx_heads == 16 && D.idx_dim == 128 && D.idx_top_k == 2048, "indexer 16 heads x 128, top 2048",
          std::to_string(D.idx_heads) + "x" + std::to_string(D.idx_dim));
    check(D.idx_kpool == 4 && D.idx_kpool_tail == 1, "kpool 4, kpool_select_tail set",
          std::to_string(D.idx_kpool) + "/" + std::to_string(D.idx_kpool_tail));
    const uint32_t pools = D.idx_kpool ? D.idx_top_k / D.idx_kpool : 0;
    check(pools >= 2, "top_k / kpool >= 2, the invariant kpool_select_tail needs", std::to_string(pools) + " pools");
    check(D.hc_streams == 4, "4-stream hyper-connections", std::to_string(D.hc_streams));
    // Engram
    check(d.table_layers == std::vector<uint32_t>({1, 11, 21, 31}), "Engram on layers 1/11/21/31");
    check(d.tables.size() == 1 && d.tables[0].rows == 660006416 && d.tables[0].row_elems == 96,
          "a 96 x 660006416 table (64 per-layer vocabularies summed)",
          d.tables.empty() ? "" : std::to_string(d.tables[0].rows));
    check(D.ple_dim == 96 && D.engram_ngram == 3 && D.ngram_lookups == 16,
          "96-wide lookups, 3-gram, 16 lookups per layer",
          std::to_string(D.ple_dim) + "/" + std::to_string(D.engram_ngram) + "/" + std::to_string(D.ngram_lookups));
    check(d.engram.present() && d.engram.pad_id == 120002 && d.engram.token_map.size() == 120832,
          "Engram hash metadata: the token map and pad 120002",
          std::to_string(d.engram.token_map.size()) + " entries");
    check(d.engram.mult.size() == 12 && d.engram.offsets.size() == 64 && d.engram.primes.size() == 64,
          "4 layers x 3 multipliers, 64 bucket offsets / primes");

    // sandwich norms: a pre- and post-norm around both the attention and the FF sublayer, on every layer
    uint32_t sandwich = 0;
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        bool have = true;
        for (const char* n : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"})
            have = have && d.tensors.end() != std::find_if(d.tensors.begin(), d.tensors.end(), [&](const auto& t) {
                       return t.name == p + n + ".weight";
                   });
        sandwich += have ? 1 : 0;
    }
    check(sandwich == D.n_layers, "sandwich norms: attn_norm / post_attention_norm / ffn_norm / post_ffw_norm on "
                                  "every layer",
          std::to_string(sandwich) + " of " + std::to_string(D.n_layers));

    // two-plane MLA: one [qk_nope x kv_lora] and one [kv_lora x v] matrix per query head, stacked on a third axis
    const auto* kb = f.tensor("blk.2.attn_k_b.weight");
    const auto* vb = f.tensor("blk.2.attn_v_b.weight");
    check(kb && kb->n_dims == 3 && kb->ne[0] == 192 && kb->ne[1] == 512 && kb->ne[2] == 64,
          "attn_k_b is stored [qk_nope 192, kv_lora 512, heads]");
    check(vb && vb->n_dims == 3 && vb->ne[0] == 512 && vb->ne[1] == 256 && vb->ne[2] == 64,
          "attn_v_b is stored [kv_lora 512, v 256, heads]");
}

// ---- TP=3 split ----------------------------------------------------------------------------------------------
// The gaps this records are real: they are what the policy does not split today, named by tensor and count.
void split(const Description& d, const vegajet::GgufFile& f, bool verbose) {
    const vegajet::vmsplit::Context c = ctx_of(d, 3);
    const auto disk = vjqa::with_disk_blocks(c, f);
    const Dims& D = d.dims;
    const std::vector<double> w = rig_weights();

    // (a) Policy-only check: 1536 expert FF rows in 32-row units. This split is not IQ2_S disk-aligned.
    const auto want_ff = vjqa::apportion_min_one(D.expert_ff / 32, w);
    std::vector<uint64_t> ff_rows;
    for (uint64_t u : want_ff) ff_rows.push_back(u * 32);
    check(ff_rows == std::vector<uint64_t>{512, 480, 544},
          "32-row policy apportions 1536 expert FF rows to 512/480/544", join(ff_rows));
    const auto gate = vegajet::vmsplit::split_for(c, "blk.5.ffn_gate_exps.weight", D.expert_ff, D.latent, false);
    check(gate.mode == vegajet::vmsplit::Mode::Rows && !gate.gap, "expert gate rows split in 32-row units", gate.why);
    check(sizes(gate.ranges) == ff_rows && tiles(gate.ranges, D.expert_ff),
          "the expert gate ranks match the apportionment", join(sizes(gate.ranges)));
    const auto down = vegajet::vmsplit::split_for(c, "blk.5.ffn_down_exps.weight", D.latent, D.expert_ff, false);
    check(down.mode == vegajet::vmsplit::Mode::Cols && !down.gap && same_ranges(down.ranges, gate.ranges),
          "32-row policy gives the expert down columns the same ranges as the gate rows", join(sizes(down.ranges)));

    const auto* disk_down = f.tensor("blk.5.ffn_down_exps.weight");
    check(disk_down && disk_down->type == static_cast<uint32_t>(vegajet::GgmlType::IQ2_S) &&
              disk_down->n_dims == 3 && disk_down->ne[0] == 1536 && disk_down->ne[1] == 1536 &&
              disk_down->ne[2] == 512, "fixture expert down is IQ2_S [1536, 1536, 512]");
    check(disk.ff_unit == 256, "fixture FF context uses 256-element blocks (LCM of 32 and IQ2_S's 256)",
          std::to_string(disk.ff_unit));
    const auto disk_units = vjqa::apportion_min_one(D.expert_ff / disk.ff_unit, w);
    check(disk_units == std::vector<uint64_t>{2, 2, 2}, "fixture apportionment assigns two disk blocks to each rank",
          join(disk_units));
    const std::vector<Range> want_disk{{0, 512}, {512, 1024}, {1024, 1536}};
    for (const char* name : {"blk.5.ffn_gate_exps.weight", "blk.5.ffn_up_exps.weight", "blk.5.ffn_down_exps.weight"}) {
        const auto* t = f.tensor(name);
        check(t != nullptr, std::string(name) + " exists in the joined fixture");
        if (!t) continue;
        const auto sh = split_shape(*t);
        const auto sp = vegajet::vmsplit::split_for(disk, t->name, sh.rows, sh.cols, sh.vector);
        const bool is_down = t == disk_down;
        check(!sp.gap && sp.mode == (is_down ? vegajet::vmsplit::Mode::Cols : vegajet::vmsplit::Mode::Rows) &&
                  same_ranges(sp.ranges, want_disk) && tiles(sp.ranges, is_down ? sh.cols : sh.rows),
              t->name + " fixture ranges: [0,512)/[512,1024)/[1024,1536)", sp.why + ": " + join(sizes(sp.ranges)));
    }

    // (b) the one dense layer: 13824 FF rows
    const auto dg = vegajet::vmsplit::split_for(disk, "blk.0.ffn_gate.weight", D.dense_ff, D.d_model, false);
    const auto want_dense = vjqa::apportion_min_one(D.dense_ff / disk.ff_unit, w);
    std::vector<uint64_t> dense_rows;
    for (uint64_t u : want_dense) dense_rows.push_back(u * disk.ff_unit);
    check(sizes(dg.ranges) == dense_rows && tiles(dg.ranges, D.dense_ff),
          "the dense layer's 13824 FF rows split proportionally", join(sizes(dg.ranges)));

    // (c) MLA by query head, on a 64-head layer: attn_q_b, attn_v_b and the output/gate projections
    const uint32_t wide = 2;   // d.q_heads[2] == 64
    const uint32_t narrow = 0; // d.q_heads[0] == 32
    check(d.q_heads[wide] == 64 && d.q_heads[narrow] == 32, "a 64-head and a 32-head layer are available");
    const auto want_h = vjqa::apportion_min_one(D.n_q_heads, w);
    std::vector<uint64_t> heads(want_h.begin(), want_h.end());
    const uint64_t k_mla = uint64_t(D.qk_nope) + D.qk_rope;
    const std::string pw = "blk." + std::to_string(wide) + ".", pn = "blk." + std::to_string(narrow) + ".";

    const auto qb = vegajet::vmsplit::split_for(c, pw + "attn_q_b.weight", uint64_t(D.n_q_heads) * k_mla, D.q_lora,
                                                false);
    check(qb.mode == vegajet::vmsplit::Mode::Rows && !qb.gap && tiles(qb.ranges, uint64_t(D.n_q_heads) * k_mla),
          "attn_q_b splits by whole query heads on a 64-head layer", qb.why);
    check(sizes(qb.ranges) == [&] {
              std::vector<uint64_t> s;
              for (uint64_t h : heads) s.push_back(h * k_mla);
              return s;
          }(),
          "attn_q_b head blocks match the apportionment", join(sizes(qb.ranges)) + " (heads " + join(heads) + ")");

    // attn_v_b is stored [kv_lora, v, H], so in the folded row view it is H blocks of kv_lora rows: a row cut at a
    // head boundary is exactly right, and the policy gets it.
    // attn_v_b is stored [kv_lora 512, v 256, H]: the folded row view is H blocks of 256 rows, so a row cut on a
    // head boundary is exactly right and the policy gets it. (attn_k_b is the same shape family but with the axes
    // the other way round -- see G1 below.)
    const auto vb_real = vegajet::vmsplit::split_for(c, pw + "attn_v_b.weight",
                                                     uint64_t(D.v_head_dim) * D.n_q_heads, D.kv_lora, false);
    check(vb_real.mode == vegajet::vmsplit::Mode::Rows && !vb_real.gap,
          "attn_v_b splits by query head in the folded row view", vb_real.why);
    check(sizes(vb_real.ranges) == [&] {
              std::vector<uint64_t> s;
              for (uint64_t h : heads) s.push_back(h * D.v_head_dim);
              return s;
          }(),
          "attn_v_b's per-head row blocks match the apportionment", join(sizes(vb_real.ranges)));
    check(tiles(vb_real.ranges, uint64_t(D.v_head_dim) * D.n_q_heads),
          "attn_v_b row blocks tile all 16384 rows (64 heads x 256)");

    const auto out = vegajet::vmsplit::split_for(c, pw + "attn_output.weight", D.d_model,
                                                 uint64_t(D.n_q_heads) * D.v_head_dim, false);
    check(out.mode == vegajet::vmsplit::Mode::Cols && !out.gap, "attn_output splits its input columns by head",
          out.why);
    check(tiles(out.ranges, uint64_t(D.n_q_heads) * D.v_head_dim), "attn_output K slices tile the head space");
    const auto sink = vegajet::vmsplit::split_for(c, pw + "attn_sinks.weight", D.n_q_heads, 1, true);
    check(sink.mode == vegajet::vmsplit::Mode::Vector && !sink.gap, "attn_sinks splits one sink per head", sink.why);

    // the shared latent KV head and its norms are replicated: every query head needs the same low-rank basis
    for (const char* n : {"attn_q_a.weight", "attn_q_a_norm.weight", "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight"}) {
        const auto sp = vegajet::vmsplit::split_for(c, pw + n, 8, 8, false);
        check(sp.mode == vegajet::vmsplit::Mode::Replicate, std::string("MLA ") + n + " is replicated", sp.why);
    }

    // (d) the three gaps, stated plainly rather than smoothed over
    //   G1  attn_k_b is stored [nope, kv_lora, H]: the folded row space is H x kv_lora rows of ne0 width, so the
    //       per-head block is kv_lora (512) rows, not qk_nope (192). The policy assumes qk_nope, so it can never
    //       match and every layer falls back to the 32-row cut.
    const auto kb_w = vegajet::vmsplit::split_for(c, pw + "attn_k_b.weight", uint64_t(D.kv_lora) * D.n_q_heads,
                                                  D.qk_nope, false);
    check(kb_w.gap && sizes(kb_w.ranges).size() == 3,
          "G1 attn_k_b falls back to a 32-row cut: its per-head block is kv_lora rows, not qk_nope", kb_w.why);
    const auto kb_fixed = vegajet::vmsplit::split_for(c, pw + "attn_k_b.weight", uint64_t(D.n_q_heads) * D.qk_nope,
                                                      D.kv_lora, false);
    check(!kb_fixed.gap,
          "G1 the same tensor splits cleanly once the per-head width is given as qk_nope (what the policy expects)",
          kb_fixed.why);
    //   G2  the head split reads Dims::n_q_heads (the largest layer) and never q_heads per layer, so every 32-head
    //       layer mismatches and drops to the 32-row cut.
    const auto qb_narrow = vegajet::vmsplit::split_for(c, pn + "attn_q_b.weight",
                                                       uint64_t(d.q_heads[narrow]) * k_mla, D.q_lora, false);
    check(qb_narrow.gap, "G2 a 32-head layer's attn_q_b is cut 32 rows at a time (the split uses the 64-head max)",
          qb_narrow.why);
    //   G3  LatentMoE's d->latent and latent->d projections match no role rule at all.
    const auto rd = vegajet::vmsplit::split_for(c, "blk.5.ffn_routed_down.weight", D.latent, D.d_model, false);
    check(rd.gap, "G3 ffn_routed_down has no defined split (32-row output cut)", rd.why);
    const auto ru = vegajet::vmsplit::split_for(c, "blk.5.ffn_routed_up.weight", D.d_model, D.latent, false);
    check(ru.gap, "G3 ffn_routed_up has no defined split (32-row output cut)", ru.why);

    // (e) inventory over the real tensor map, with the gap set asserted exactly
    std::map<std::string, uint32_t> gaps;
    std::map<std::string, std::string> first_why;
    uint32_t split_tensors = 0, replicated = 0, priced = 0, multi = 0;
    std::vector<std::string> table_names;
    for (const auto& t : d.tables) table_names.push_back(t.tensor);
    for (const auto& t : f.tensors()) {
        if (std::find(table_names.begin(), table_names.end(), t.name) != table_names.end()) continue;
        const vjqa::SplitShape sh = split_shape(t);
        ++priced;
        const auto sp = vegajet::vmsplit::split_for(disk, t.name, sh.rows, sh.cols, sh.vector);
        if (sp.mode == vegajet::vmsplit::Mode::Replicate) {
            ++replicated;
            continue;
        }
        if (sp.gap) {
            ++gaps[role_of(t.name)];
            if (first_why.find(role_of(t.name)) == first_why.end()) first_why[role_of(t.name)] = sp.why;
            continue;
        }
        if (sp.mode == vegajet::vmsplit::Mode::Vector || sp.multi_range()) {
            ++multi;
            check(tiles(flatten(sp, 3), sp.mode == vegajet::vmsplit::Mode::Cols ? sh.cols : sh.rows),
                  t.name + " per-head bands tile their dimension", join(sizes(sp.pieces)));
            continue;
        }
        ++split_tensors;
        const uint64_t limit = sp.mode == vegajet::vmsplit::Mode::Cols ? sh.cols : sh.rows;
        check(sp.ranges.size() == 3 && tiles(sp.ranges, limit), t.name + " tiles its split dimension",
              join(sizes(sp.ranges)));
    }
    std::map<std::string, uint32_t> want;
    want["attn_k_b.weight"] = d.count(Mixer::Mla);      // G1: the per-head width is wrong for the stored layout
    want["ffn_routed_down.weight"] = d.count(Ffn::LatentMoe);  // G3
    want["ffn_routed_up.weight"] = d.count(Ffn::LatentMoe);    // G3
    uint32_t n32 = 0;
    for (uint32_t h : d.q_heads) n32 += (h == 32);
    for (const char* r : {"attn_q_b.weight", "attn_v_b.weight", "attn_output.weight", "attn_gate.weight",
                          "attn_sinks.weight"})
        want[r] = n32;  // G2: the 32-head layers
    check(gaps == want, "the TP=3 gap inventory is exactly G1 + G2 + G3 (no other tensor falls back)",
          std::to_string(gaps.size()) + " roles");
    for (const auto& entry : gaps) {
        const bool expected = want.find(entry.first) != want.end() &&
                              want[entry.first] == entry.second;
        if (!expected) std::printf("  unexpected gap: %s x %u (%s)\n", entry.first.c_str(), entry.second,
                                   first_why[entry.first].c_str());
    }
    if (verbose)
        for (const auto& entry : gaps)
            std::printf("  gap (no TP split yet): %-22s x %-3u %s\n", entry.first.c_str(), entry.second,
                        first_why[entry.first].c_str());
    check(priced == 1379, "inventory covers all 1379 non-table GGUF records", std::to_string(priced));
    std::printf("  hy4 TP=3: %u tensors priced, %u row/column splits, %u replicated, %u per-head, %u gap roles\n",
                priced, split_tensors, replicated, multi, uint32_t(gaps.size()));
}

// ---- Engram: the n-gram hash and its validity ----------------------------------------------------------------
void engram_oracle(const Description& d) {
    using vegajet::blueprint::EngramHash;
    // A hand-built hash with the shape the real one has (16 lookups = 8 heads x (3 - 1) n-gram levels), small
    // enough to check every number by hand. Primes are odd and distinct so a wrong column would show up.
    EngramHash h;
    h.mult = {0x9e3779b97f4a7c15ull, 0xff51afd7ed558ccdull, 0xc4ceb9fe1a85ec53ull};
    const uint32_t primes[16] = {104729, 104743, 104759, 104761, 104773, 104779, 104789, 104801,
                                 104803, 104827, 104831, 104849, 104851, 104869, 104879, 104891};
    for (int i = 0; i < 16; ++i) {
        h.primes.push_back(primes[i]);
        h.offsets.push_back(uint32_t(1000 * i));
    }
    h.token_map.assign(120832, 0);
    for (int32_t t = 0; t < 120832; ++t) h.token_map[size_t(t)] = t % 100000;
    h.pad_id = 120002;
    const int32_t pad = h.token_map[h.pad_id];
    std::vector<int32_t> ids;
    std::vector<float> valid;

    // (a) an in-sequence token at pos 3 with three predecessors: every lookup live, every row inside its band
    const int32_t hist[3] = {77, 88, 99};
    const int32_t tok = 4242;
    vegajet::engram::hash_token(h, 0, 3, 8, tok, 3, hist, 3, &ids, &valid);
    check(ids.size() == 16 && valid.size() == 16, "the 3-gram hash fills 16 lookups", std::to_string(ids.size()));
    bool all_valid = true, in_band = true;
    for (int i = 0; i < 16; ++i) {
        all_valid = all_valid && valid[size_t(i)] == 1.0f;
        in_band = in_band && ids[size_t(i)] >= int32_t(h.offsets[size_t(i)]) &&
                  ids[size_t(i)] < int32_t(h.offsets[size_t(i)] + h.primes[size_t(i)]);
    }
    check(all_valid, "a token inside the token map is valid in every lookup");
    check(in_band, "every row lands inside its own head's band (offset + prime)");

    // (b) the rolling hash, restated independently
    const uint64_t c0 = uint64_t(h.token_map[size_t(tok)]);
    const uint64_t c1 = uint64_t(h.token_map[size_t(hist[0])]);
    const uint64_t c2 = uint64_t(h.token_map[size_t(hist[1])]);
    const uint64_t lvl2 = c0 * h.mult[0] ^ c1 * h.mult[1];
    const uint64_t lvl3 = lvl2 ^ c2 * h.mult[2];
    bool roll = true;
    for (int i = 0; i < 8; ++i) {
        roll = roll && ids[size_t(i)] == int32_t(lvl2 % h.primes[size_t(i)] + h.offsets[size_t(i)]);
        roll = roll && ids[size_t(8 + i)] == int32_t(lvl3 % h.primes[size_t(8 + i)] + h.offsets[size_t(8 + i)]);
    }
    check(roll, "rows are (xor-rolling token hash % prime) + offset, per n-gram level and per head");

    // (c) before the sequence start the missing predecessors read as the pad token, and the values stay live
    vegajet::engram::hash_token(h, 0, 3, 8, tok, 0, nullptr, 0, &ids, &valid);
    // each n-gram level keeps its own rolling value: columns 0-7 hash (tok, pad), columns 8-15 (tok, pad, pad)
    const uint64_t lvl2_pad = c0 * h.mult[0] ^ uint64_t(pad) * h.mult[1];
    const uint64_t lvl3_pad = lvl2_pad ^ uint64_t(pad) * h.mult[2];
    bool pad_ok = true;
    bool pad_live = true;
    for (int i = 0; i < 16; ++i) {
        pad_live = pad_live && valid[size_t(i)] == 1.0f;
        const uint64_t mixed = i < 8 ? lvl2_pad : lvl3_pad;
        pad_ok = pad_ok && uint64_t(ids[size_t(i)]) == uint64_t(mixed % h.primes[size_t(i)] + h.offsets[size_t(i)]);
    }
    check(pad_live, "positions before the start are padded, not invalid (the token itself is mapped)");
    check(pad_ok, "the padded window hashes to the pad token's rows, level by level",
          "pad " + std::to_string(pad));

    // (d) a token outside the map is dead: rows are still produced (from the pad token) but every value is 0
    vegajet::engram::hash_token(h, 0, 3, 8, -1, 5, hist, 3, &ids, &valid);
    bool dead = true;
    for (float v : valid) dead = dead && v == 0.0f;
    check(dead, "an unmapped token marks every lookup invalid (Engram is skipped, not guessed)");

    // (e) the real header's own hash parameters: 4 injecting layers x 3 multipliers, 64 columns
    check(d.engram.mult.size() == 4 * d.dims.engram_ngram, "the real header carries 4 x 3 multipliers",
          std::to_string(d.engram.mult.size()));
    check(d.engram.offsets.size() == 4 * d.dims.ngram_lookups, "and 64 (4 x 16) bucket offsets",
          std::to_string(d.engram.offsets.size()));
}

// ---- kpool: the gated-softmax channel of the DSA indexer ------------------------------------------------------
void kpool_oracle(const Description& d) {
    namespace vmm = vegajet::vmmath;
    const uint32_t dim = d.dims.idx_dim, kpool = d.dims.idx_kpool;
    check(dim == 128 && kpool == 4, "the real indexer geometry is 128-wide pools of 4",
          std::to_string(dim) + "x" + std::to_string(kpool));
    Rng rng(0x6b706f6full);
    const uint64_t first = 3;  // an interior pool, not the first
    std::vector<float> cache((first + kpool) * 2 * dim), ape(kpool * dim);
    for (auto& x : cache) x = rng.f(-2.0f, 2.0f);
    for (auto& x : ape) x = rng.f(-1.0f, 1.0f);
    double worst = 0.0;
    bool inside = true;
    for (uint32_t cc = 0; cc < dim; cc += 17) {  // a sparse walk: 8 channels is enough to catch a layout error
        const float got = vmm::kpool_gate_channel(cache.data(), ape.data(), dim, kpool, first, cc);
        // independent: per-channel softmax over the pool's gate rows, then probs . value
        double mx = -INFINITY;
        for (uint32_t m = 0; m < kpool; ++m)
            mx = std::max(mx, double(cache[(first + m) * 2 * dim + dim + cc] + ape[uint64_t(m) * dim + cc]));
        double den = 0.0, num = 0.0, lo = INFINITY, hi = -INFINITY;
        for (uint32_t m = 0; m < kpool; ++m) {
            const double p = std::exp(double(cache[(first + m) * 2 * dim + dim + cc] + ape[uint64_t(m) * dim + cc]) - mx);
            den += p;
            const double val = double(cache[(first + m) * 2 * dim + cc]);
            num += p * val;
            lo = std::min(lo, val);
            hi = std::max(hi, val);
        }
        const double want = num / den;
        worst = std::max(worst, std::fabs(want - double(got)));
        inside = inside && double(got) >= lo - 1e-6 && double(got) <= hi + 1e-6;
    }
    check(worst <= 1e-5, "the kpool channel is the gated softmax over the pool (max |diff| " +
                             std::to_string(worst) + ")");
    check(inside, "a pooled key channel stays between the pool's smallest and largest value");

    // the pool count and the tail rule the indexer relies on
    const uint32_t pools = d.dims.idx_top_k / d.dims.idx_kpool;
    check(pools >= 2, "top 2048 over pools of 4 leaves 512 pools for the top-k", std::to_string(pools));
    check(d.dims.idx_kpool_tail == 1, "the token's own pool is always kept and does not take a top-k pick");
}

// ---- dual RoPE: 1e7 on full attention, 1e4 on the sliding-window layers ---------------------------------------
void rope_oracle(const Description& d) {
    const int n_rot = int(d.dims.rope_dims);
    check(n_rot == 64, "64 rotary dims", std::to_string(n_rot));
    Rng rng(0x68793472u);
    std::vector<float> x(n_rot);
    for (auto& v : x) v = rng.f(-1.5f, 1.5f);

    const double bases[2] = {1e7, 1e4};
    for (double base : bases) {
        std::vector<float> y = x;
        vegajet::qwen4exp::refops::rope_neox(y.data(), n_rot, 4096, float(base));
        double worst = 0.0, norm = 0.0;
        const double scale = std::pow(base, -2.0 / double(n_rot));
        double theta = 4096.0;
        for (int i = 0; i < n_rot / 2; ++i) {
            const double c = std::cos(theta), s = std::sin(theta);
            const double e0 = double(x[size_t(i)]) * c - double(x[size_t(i + n_rot / 2)]) * s;
            const double e1 = double(x[size_t(i)]) * s + double(x[size_t(i + n_rot / 2)]) * c;
            worst = std::max(worst, std::fabs(e0 - double(y[size_t(i)])));
            worst = std::max(worst, std::fabs(e1 - double(y[size_t(i + n_rot / 2)])));
            norm = std::max(norm, std::fabs(std::hypot(double(x[size_t(i)]), double(x[size_t(i + n_rot / 2)])) -
                                            std::hypot(double(y[size_t(i)]), double(y[size_t(i + n_rot / 2)]))));
            theta *= scale;
        }
        const std::string tag = " (base " + std::to_string(int64_t(base)) + ")";
        check(worst <= 1e-3, "the rotation matches an independent theta table at pos 4096" + tag,
              std::to_string(worst));
        check(norm <= 1e-5, "each rotated pair keeps its norm" + tag, std::to_string(norm));
    }

    // the two bases must not be interchangeable: at pos 4096 a 1e4 table rotates the high pairs several whole
    // turns ahead of a 1e7 one, so applying the wrong base to a layer is a visible error, not a rounding one
    std::vector<float> a = x, b = x;
    vegajet::qwen4exp::refops::rope_neox(a.data(), n_rot, 4096, 1e7f);
    vegajet::qwen4exp::refops::rope_neox(b.data(), n_rot, 4096, 1e4f);
    double diff = 0.0;
    for (int i = 0; i < n_rot; ++i) diff = std::max(diff, std::fabs(double(a[size_t(i)] - b[size_t(i)])));
    check(diff > 0.5, "at pos 4096 the 1e7 and 1e4 tables agree on nothing (max |diff| " + std::to_string(diff) + ")");
    check(d.dims.swa_window == 512 && d.dims.rope_base == 1e7f,
          "so the 30 windowed layers must use 1e4 and the 12 full-attention layers 1e7");
}

}  // namespace

int main() {
    std::printf("== offline QA reference oracle: hy_v4_flash (HY4-Flash) at TP=3\n");
    auto shards = vjqa::load_manifest("hy_v4_flash");
    check(shards.size() == 2, "the fixture holds the 2 real shards", std::to_string(shards.size()));
    uint64_t tensors = 0;
    for (const auto& s : shards) tensors += s.tensors.size();
    check(tensors == 1380, "and all 1380 tensors of the real header", std::to_string(tensors));
    check(vjqa::synthesize_token_map(&shards, "hy_v4_flash", 120832),
          "the elided 120832-entry engram.token_map is rebuilt at its real length");
    if (failures) return 1;

    std::string err;
    vjqa::SparseFixture fixture;
    const bool written = fixture.materialise(shards, &err);
    check(written, "the sparse shards are written", err);
    if (!written) return 1;

    vegajet::GgufFile f;
    const bool opened = vegajet::open_split_set(fixture.first_shard(), f, &err);
    check(opened, "the two shards join as one GGUF", err);
    if (!opened) return 1;
    Description d;
    const bool described = vegajet::blueprint::describe(f, d, &err);
    check(described, "the blueprint describes the real header", err);
    if (!described) return 1;
    header(d, f);
    if (failures) return 1;
    split(d, f, true);
    engram_oracle(d);
    kpool_oracle(d);
    rope_oracle(d);

    std::printf("%s: %d failure(s)\n", failures ? "FAIL" : "ok", failures);
    return failures ? 1 : 0;
}
