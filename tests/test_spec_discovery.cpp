// SPDX-License-Identifier: AGPL-3.0-only
// core/spec_discovery: zero-config speculation from metadata and tensor names alone.
//   * the suffix trie is always first; embedded nextn blocks become an MTP drafter only when their tensors exist;
//   * a dflash companion is wired when its target_layers exist in the target and its pre-tokenizer matches,
//     and refused with the reason otherwise (layer out of range; different pre-split);
//   * FR-Spec rows: 32K under 200K vocab, 64K at 200K+, none when the vocabulary is already small;
//   * rollback follows the mixers: GDN -> 6-slot FP32 state ring, attention -> KV truncation, indexer -> pool;
//   * drafting stops at batch width 3 (core/server.hpp kMtpOffBatch).
#include "core/server.hpp"
#include "core/spec_discovery.hpp"
#include "test_common.hpp"

#include <unistd.h>

#include <algorithm>
#include <cstdio>
#include <string>

namespace {

using namespace vegajet;
namespace bp = vegajet::blueprint;

std::string tmp(const char* tag) { return "/tmp/vj_specdisc_" + std::to_string(getpid()) + "_" + tag + ".bin"; }  // never written

// A target file only needs the tokenizer keys and the tensor names the discovery reads.
std::string write_target(const char* tag, const std::string& pre, uint32_t blocks) {
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "qwen3next");
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", pre);
    for (uint32_t L = 0; L < blocks; ++L)
        w.tensor("blk." + std::to_string(L) + ".attn_norm.weight", {8}, 0, std::vector<uint8_t>(32, 0));
    return vjtest::write_temp(w.build(), std::string("specdisc_") + tag);
}

std::string write_draft(const char* tag, const std::string& pre, std::vector<int32_t> targets) {
    vjtest::GgufWriter w;
    w.kv_str("general.architecture", "dflash");
    w.kv_str("tokenizer.ggml.model", "gpt2");
    w.kv_str("tokenizer.ggml.pre", pre);
    w.kv_u32("dflash.block_count", 1);
    w.kv_u32("dflash.embedding_length", 64);
    w.kv_u32("dflash.expert_count", 8);
    w.kv_u32("dflash.expert_used_count", 2);
    w.kv_u32("dflash.expert_feed_forward_length", 32);
    w.kv_u32("dflash.block_size", 5);
    w.kv_arr_i32("dflash.target_layers", targets);
    w.tensor("blk.0.attn_norm.weight", {64}, 0, std::vector<uint8_t>(256, 0));
    w.tensor("blk.0.ffn_up_exps.weight", {64, 32, 8}, 39, std::vector<uint8_t>(64 * 32 * 8 / 32 * 17, 0));  // MXFP4
    return vjtest::write_temp(w.build(), std::string("specdisc_") + tag);
}

bp::Description hybrid(uint32_t layers, uint32_t nextn, uint32_t vocab) {
    bp::Description d;
    d.dims.n_layers = layers;
    d.dims.nextn_layers = nextn;
    d.dims.vocab = vocab;
    for (uint32_t L = 0; L < layers; ++L) {
        d.mixer.push_back((L + 1) % 4 ? bp::Mixer::Gdn : bp::Mixer::Gqa);
        d.ffn.push_back(bp::Ffn::Moe);
        d.sparse_indexer.push_back((L + 1) % 4 == 0);
    }
    return d;
}

bool has(const spec::SpecPlan& p, spec::Drafter d) { return std::find(p.cascade.begin(), p.cascade.end(), d) != p.cascade.end(); }
bool note_has(const spec::SpecPlan& p, const std::string& s) {
    return std::any_of(p.notes.begin(), p.notes.end(), [&](const std::string& n) { return n.find(s) != std::string::npos; });
}

}  // namespace

int main() {
    const auto d = hybrid(8, 1, 248320);
    // nextn declared and present (blk.8 exists)
    {
        const std::string t = write_target("mtp", "qwen35", 9);
        GgufFile f;
        VJ_CHECK(f.open(t));
        const auto p = spec::discover_speculation(f, d, "");
        VJ_CHECK(p.cascade.front() == spec::Drafter::SuffixTrie && has(p, spec::Drafter::EmbeddedMtp));
        VJ_CHECK(p.mtp_layer_ids == std::vector<uint32_t>({8}));
        VJ_CHECK(p.shortlist_rows == 65536 && p.state_ring && p.state_ring_slots == 6 && p.kv_truncate &&
                 p.indexer_pool_rollback);
        VJ_CHECK(p.max_batch_width + 1 == serve::kMtpOffBatch && p.suffix_min_match == 4);
        for (const auto& n : p.notes) std::printf("  %s\n", n.c_str());
        std::remove(t.c_str());
    }
    // nextn declared but missing tensors: not used, said so
    {
        const std::string t = write_target("nomtp", "qwen35", 8);
        GgufFile f;
        VJ_CHECK(f.open(t));
        const auto p = spec::discover_speculation(f, d, "");
        VJ_CHECK(!has(p, spec::Drafter::EmbeddedMtp) && note_has(p, "have no tensors"));
        // companion: matching pre, targets in range -> wired
        const std::string ok = write_draft("ok", "qwen35", {3, 5, 7});
        const auto a = spec::discover_speculation(f, d, ok);
        VJ_CHECK(has(a, spec::Drafter::CompanionDflash) && a.companion.target_layers.size() == 3);
        // target layer out of range
        const std::string far = write_draft("far", "qwen35", {37, 38, 39});
        const auto b = spec::discover_speculation(f, d, far);
        VJ_CHECK(!has(b, spec::Drafter::CompanionDflash) && note_has(b, "target layer 37"));
        // different pre-split (the DeepSeek drafter against a qwen35 target)
        const std::string other = write_draft("pre", "deepseek-v3", {1, 2, 3});
        const auto c = spec::discover_speculation(f, d, other);
        VJ_CHECK(!has(c, spec::Drafter::CompanionDflash) && note_has(c, "pre-tokenizer"));
        // unreadable draft path
        const auto e = spec::discover_speculation(f, d, tmp("missing"));
        VJ_CHECK(e.cascade.size() == 1 && note_has(e, "not usable"));
        for (const auto& s : {t, ok, far, other}) std::remove(s.c_str());
    }
    // small vocabulary: no shortlist; dense attention only: no state ring
    {
        bp::Description g;
        g.dims.n_layers = 4;
        g.dims.vocab = 32000;
        g.mixer.assign(4, bp::Mixer::Gqa);
        g.ffn.assign(4, bp::Ffn::Dense);
        const std::string t = write_target("dense", "llama-bpe", 4);
        GgufFile f;
        VJ_CHECK(f.open(t));
        const auto p = spec::discover_speculation(f, g, "");
        VJ_CHECK(p.shortlist_rows == 0 && !p.state_ring && p.kv_truncate && !p.indexer_pool_rollback);
        VJ_CHECK(p.cascade.size() == 1);
        std::remove(t.c_str());
    }
    std::printf("test_spec_discovery: all checks passed\n");
    return 0;
}
