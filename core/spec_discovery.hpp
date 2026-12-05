// SPDX-License-Identifier: AGPL-3.0-only
// Zero-config speculative decoding discovery for the universal engine. Given a target model (its blueprint
// Description and file) and, optionally, a companion draft GGUF, decide what drafts, in what order, with what
// rollback, using only metadata and tensor names:
//
//   1. CPU suffix trie (core/spec_cascade ZeroTaxCascade), always first: 0 B VRAM; a confident match of
//      >= 4 tokens is verified directly and the GPU drafter is skipped for that cycle.
//   2. Embedded MTP / nextn layers of the target (blueprint dims.nextn_layers, i.e. blk.<n_layers + i>.*), lowered
//      through the same blueprint as the main stack.
//   3. A companion block drafter (dflash): accepted only when its target_layers exist in the target and its
//      tokenizer pre-split matches the target's; refused with the reason otherwise.
//   with: an FR-Spec draft-vocabulary shortlist (32K rows, 64K for vocabularies of 200K+, rounded to the head's
//   256-row granule, none when the vocabulary is already that small); rollback by mixer kind (6-slot FP32
//   recurrent-state ring for GDN layers, KV truncation for attention layers, the indexer pool with it); and the
//   width rule: drafting is off at batch width >= 3 (core/server.hpp kMtpOffBatch).
// Nothing here launches anything; it is the configuration the spec engine and the VM plan consume.
#pragma once

#include "core/gguf_reader.hpp"
#include "models/model_blueprints.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::spec {

enum class Drafter : uint8_t { SuffixTrie = 0, EmbeddedMtp = 1, CompanionDflash = 2 };
const char* drafter_name(Drafter d);

struct SpecPlan {
    std::vector<Drafter> cascade;          // in consultation order; SuffixTrie always first
    uint32_t mtp_layers = 0;               // embedded nextn layers
    std::vector<uint32_t> mtp_layer_ids;   // their block indices in the file
    blueprint::DraftDesc companion;        // valid when CompanionDflash is in the cascade
    uint32_t shortlist_rows = 0;           // FR-Spec draft LM-head rows; 0 = full vocabulary
    bool state_ring = false;               // 6-slot FP32 recurrent-state ring (GDN / SSM layers present)
    uint32_t state_ring_slots = 0;
    bool kv_truncate = false;              // attention layers roll back by truncating KV
    bool indexer_pool_rollback = false;    // sparse-indexer pools roll back with the KV
    uint32_t max_batch_width = 2;          // drafting allowed for B <= this (B >= 3 never drafts)
    uint32_t suffix_min_match = 4;         // suffix-only cycle threshold (tokens)
    std::vector<std::string> notes;        // why each drafter was or was not taken
};

// `draft_path` may be empty. A draft that cannot be used is reported in notes and left out, never a failure.
SpecPlan discover_speculation(const GgufFile& target, const blueprint::Description& d, const std::string& draft_path);

}  // namespace vegajet::spec
