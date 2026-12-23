// SPDX-License-Identifier: AGPL-3.0-only
#include "core/spec_discovery.hpp"

#include "core/bpe_tokenizer.hpp"
#include "core/fr_spec.hpp"

#include <algorithm>

namespace vegajet::spec {

const char* drafter_name(Drafter d) {
    switch (d) {
        case Drafter::SuffixTrie: return "suffix-trie";
        case Drafter::EmbeddedMtp: return "embedded-mtp";
        case Drafter::CompanionDflash: return "companion-dflash";
    }
    return "?";
}

namespace {

std::string pre_family(const GgufFile& f) {
    std::string pre, model;
    f.get_str("tokenizer.ggml.pre", pre);
    f.get_str("tokenizer.ggml.model", model);
    return bpe::pretok_name(bpe::pretok_from_gguf(pre, model));
}

}  // namespace

SpecPlan discover_speculation(const GgufFile& target, const blueprint::Description& d, const std::string& draft_path) {
    SpecPlan p;
    p.cascade.push_back(Drafter::SuffixTrie);
    p.notes.push_back("suffix trie: always first, 0 B VRAM; >= " + std::to_string(p.suffix_min_match) +
                      " confident tokens skip the GPU drafter");

    // Embedded MTP / NextN / DSpark: blocks past the main stack (the blueprint already excluded them from n_layers)
    // or explicit dspark.* / nextn.* tensor prefixes discovered dynamically from the GGUF.
    p.mtp_layers = d.dims.nextn_layers;
    for (uint32_t i = 0; i < p.mtp_layers; ++i) p.mtp_layer_ids.push_back(d.dims.n_layers + i);
    if (p.mtp_layers == 0) {
        // Dynamic discovery for embedded DSpark / NextN tensors when nextn_predict_layers wasn't set.
        for (const auto& t : target.tensors()) {
            if (t.name.find(".dspark.") != std::string::npos || t.name.find("dspark.") == 0) {
                p.mtp_layers = 1;
                p.mtp_layer_ids.push_back(d.dims.n_layers);
                break;
            }
        }
    }
    if (p.mtp_layers) {
        bool present = true;
        for (uint32_t L : p.mtp_layer_ids) {
            const std::string pre = "blk." + std::to_string(L) + ".";
            bool any = false;
            for (const auto& t : target.tensors())
                any = any || t.name.compare(0, pre.size(), pre) == 0 ||
                      t.name.find(".dspark.") != std::string::npos || t.name.find("dspark.") == 0;
            present = present && any;
        }
        if (present) {
            p.cascade.push_back(Drafter::EmbeddedMtp);
            p.notes.push_back("embedded MTP/DSpark: " + std::to_string(p.mtp_layers) + " layer(s) from block " +
                              std::to_string(p.mtp_layer_ids.front()));
        } else {
            p.notes.push_back("nextn_predict_layers is set but the nextn blocks have no tensors: MTP not used");
        }
    } else {
        p.notes.push_back("no embedded MTP layers");
    }

    // Companion drafter.
    if (!draft_path.empty()) {
        GgufFile df;
        std::string err;
        if (!df.open(draft_path)) {
            p.notes.push_back("companion draft not usable: " + df.error());
        } else if (!blueprint::describe_draft(df, p.companion, &err)) {
            p.notes.push_back("companion draft not usable: " + err);
        } else {
            const uint32_t total = d.dims.n_layers + d.dims.nextn_layers;
            const auto bad = std::find_if(p.companion.target_layers.begin(), p.companion.target_layers.end(),
                                          [&](uint32_t L) { return L >= total; });
            const std::string tp = pre_family(target), dp = pre_family(df);
            if (bad != p.companion.target_layers.end()) {
                p.notes.push_back("companion draft refused: it conditions on target layer " + std::to_string(*bad) +
                                  " but the target has " + std::to_string(total) + " layers");
            } else if (tp != dp) {
                p.notes.push_back("companion draft refused: its pre-tokenizer (" + dp + ") differs from the target's (" +
                                  tp + ")");
            } else {
                p.cascade.push_back(Drafter::CompanionDflash);
                p.notes.push_back("companion " + p.companion.arch + ": " + std::to_string(p.companion.n_layers) +
                                  " layers, block " + std::to_string(p.companion.block_size) + ", conditioned on " +
                                  std::to_string(p.companion.target_layers.size()) + " target layers");
            }
        }
    }

    // FR-Spec shortlist for whichever neural drafter runs.
    const uint32_t vocab = d.dims.vocab;
    const uint64_t want = vocab >= 200000u ? 65536u : 32768u;
    if (vocab > want) {
        p.shortlist_rows = fr_spec::round_up_rows(want, fr_spec::kRowGranule);
        p.notes.push_back("FR-Spec draft head: " + std::to_string(p.shortlist_rows) + " of " + std::to_string(vocab) +
                          " rows; verification stays on the full vocabulary");
    }

    // Rollback by mixer kind.
    const uint32_t recurrent = d.count(blueprint::Mixer::Gdn) + d.count(blueprint::Mixer::Kda);  // KDA: GDN-shaped state
    p.state_ring = recurrent > 0;
    p.state_ring_slots = p.state_ring ? 6u : 0u;
    p.kv_truncate = d.count(blueprint::Mixer::Gqa) + d.count(blueprint::Mixer::Swa) + d.count(blueprint::Mixer::Mla) > 0;
    p.indexer_pool_rollback = std::find(d.sparse_indexer.begin(), d.sparse_indexer.end(), true) != d.sparse_indexer.end();
    if (p.state_ring) p.notes.push_back("6-slot FP32 recurrent-state ring for " + std::to_string(recurrent) + " GDN / KDA layers");
    return p;
}

}  // namespace vegajet::spec
