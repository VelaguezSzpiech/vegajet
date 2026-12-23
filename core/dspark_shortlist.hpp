// SPDX-License-Identifier: AGPL-3.0-only
// 32K draft-head shortlist file (little endian): 128 B header {magic "DSPK", version, vocab, n, n_ranks, header bytes,
// rank offsets / counts, ...}, then A uint32[n] sorted global ids, B uint32[vocab] inverse map (0xFFFFFFFF = absent), C the
// per-rank uint32[count] local-row -> global-id tables. The draft proposes only from the shortlist; the verifier still argmaxes the
// full vocabulary, so the output is unchanged. Arm through VEGAJET_DSPARK_SHORTLIST=<file> (aliases
// VJ_DS41_DSPARK_SHORTLIST / VJ_DS41_SHORTLIST); when MTP is enabled and the env is unset, resolve_path()
// auto-discovers a pack-relative shortlist.
//
// The draft head is ALWAYS 3-way striped across every TP rank (never a Rank-0-only compact head): the balanced split of the
// 32,768 rows is 10,944 / 10,944 / 10,880. A plain FR-Spec v1 text frequency table (the ds41_fr_spec_32k.bin artifact from
// tools/build_fr_spec_table.py) is accepted directly and sharded with the same balanced quotas. The full 3-GPU sharded LM head
// (vj_ds41_head) is unchanged on verify, so shortlist misses are rejected losslessly.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::dspark {

inline constexpr const char* kEnvVar = "VEGAJET_DSPARK_SHORTLIST";
inline constexpr const char* kEngineObject = "vj_ds41_dspark.hsaco";  // native planar base + Markov bias runtime
inline constexpr const char* kObject = "vj_dspark_shortlist_argmax.hsaco";  // standalone BF16 experiment

inline constexpr uint32_t kDefaultRanks = 3u;
inline constexpr uint32_t kShortlistRows = 32768u;
inline constexpr uint32_t kBalanceGranule = 64u;

struct Shortlist {
    uint32_t vocab = 0, n = 0, n_ranks = 0;
    std::vector<uint32_t> ids;                       // A (row order; ascending in a file image)
    std::vector<uint32_t> inverse;                   // B
    std::vector<std::vector<uint32_t>> rank_rows;    // C, one table per rank
    std::vector<uint32_t> rank_offset, rank_count;   // header
    // Optional frequency order (most frequent first), populated when the image came from a FR-Spec text
    // frequency table. The dynamic prompt shortlist (core/dspark_dyn_shortlist.hpp) evicts the tail of this
    // list; a binary DSPK image has no frequency information and leaves this empty (deterministic fallback).
    std::vector<uint32_t> freq_order;
};

// Balanced per-rank row counts (kBalanceGranule-row largest-remainder quorum: 32,768 over 3 ranks -> 10,944/10,944/10,880).
std::vector<uint32_t> balanced_rank_counts(uint32_t n, uint32_t n_ranks, uint32_t granule = kBalanceGranule);
// True when every rank owns rows and its count equals balanced_rank_counts(n, n_ranks).
bool balanced(const Shortlist& s);

// Parses and validates every invariant (sorted + unique, < vocab, inverse[ids[i]] == i, shard tables concatenate to A and match
// the header's offsets / counts, section sizes, balanced non-empty per-rank stripes). A FR-Spec v1 text frequency table
// (ds41_fr_spec_32k.bin) is accepted in place of the binary DSPK image. False with *why on any violation: a damaged or
// Rank-0-only shortlist must not run.
bool load(const std::string& path, Shortlist* out, std::string* why);

struct ShortlistPath {
    std::string path;            // empty when off
    bool explicit_env = false;   // came from VEGAJET_DSPARK_SHORTLIST / VJ_DS41_DSPARK_SHORTLIST / VJ_DS41_SHORTLIST
    bool auto_discovered = false; // pack-relative FR-Spec table found under VJ_DS41_DSPARK/FAST_DRAFT
    const char* env_key = nullptr; // winning key, including explicit off
};

struct RowPlane {
    uint64_t row0, rows;
    const uint8_t* data;
    uint64_t bytes;
};
// Gather the sorted global IDs from a partition of the source plane. No
// re-quantization, and ownership need not match shortlist stripe boundaries.
bool gather_plane(const std::vector<RowPlane>& source, const std::vector<uint32_t>& ids,
                  uint64_t row_bytes, uint8_t* out, uint64_t out_bytes);

// Resolve the shortlist path: explicit environment always wins (including an off/0/off/false/no disable).
// With allow_auto=true and MTP armed (VJ_DS41_DSPARK=1 or VJ_DS41_DSPARK_FAST_DRAFT=1), unset env falls back
// to a pack-relative ds41_fr_spec_32k.bin. Raw M=1 runs never enable auto-discovery.
ShortlistPath resolve_path(const std::string& pack_dir = {}, bool allow_auto = false);
// The path armed through the environment (or auto-discovery when requested), "" when the feature is off.
std::string armed_path(const std::string& pack_dir = {}, bool allow_auto = false);

// Object selector for the standalone BF16 experiment (not the VM engine).
const char* object_if_armed();

}  // namespace vegajet::dspark
