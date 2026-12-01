// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ-201 weight planes: the pre-packed per-rank weight planes the Ornith runner would otherwise repack at
// load (VJ_Q4_A8 dense trunk + shared experts, VJ_Q8_DP4A embedding table + LM head, IQ-packed routed
// experts), derived from a source GGUF with the same sharder maps the runner uses.
//
// Guarantees (all CPU-only, no device is ever opened):
//   - every plane is produced by the production repacker (quant::repack_to_vj_q4_a8 / _vj_q8 / _vj_iq);
//   - tests/test_pack_planes.cpp re-derives every plane with a line-by-line copy of the runner's own upload
//     code and compares bytes, strides and digests;
//   - write_pack() repacks every group a second time and refuses to publish on any difference;
//   - the container binds model identity, hash(Target, tp, rank bandwidths) and a per-group sha256.
//
// Scope: only Target::Trunk / Head / Experts weights are packed. Every other upload in the frozen runner
// (norms, ssm_a/dt/conv1d, routers, shared gates, and any DOT8/SUB4 sidecar it derives itself) stays on the
// source path; docs/plan/VJ201_PACK_UPLOAD.md lists them and the minimal oracle hook.
#include "core/gguf_reader.hpp"
#include "vegajet/autopack.hpp"
#include "vegajet/vjpack_write.hpp"

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace vegajet::pack::planes {

constexpr uint32_t kVersion = 1;
constexpr uint64_t kMaxBlocks = 512;
constexpr double kDefaultBw = 850.0;

enum class NativeFormat : uint32_t {
    VjQ4A8 = 1,     // quant::repack_to_vj_q4_a8
    VjQ8Dp4a = 2,   // quant::repack_to_vj_q8
    VjIqPacked = 3, // quant::repack_to_vj_iq
};
const char* format_name(NativeFormat);

enum class Target : uint32_t {
    Trunk = 1,   // the 7 upload_fused_q4a8_tcc projections per rank per block
    Head = 2,    // token_embd / output.weight through upload_q8_tcc
    Experts = 3, // the routed-expert stacks (ffn_{gate,up,down}_exps), IQ planes
};
const char* target_name(Target);
bool parse_target(const std::string&, Target&);

// One segment of a group: one upload call's row source, exactly as the runner stages it. A run segment is rows
// [first, first+rows) of `tensor`; a list segment is the explicit source rows `src_rows`, in upload order.
// `cb/cn` is this source's column window (cn == 0: every column); `col_list` (strictly ascending, contiguous runs
// only) overrides it with explicit columns. `pos` is the segment's destination row inside the call's staging array.
struct Segment {
    std::string tensor;
    uint32_t source_type = 0;
    int rank = -1;
    uint64_t first = 0, rows = 0, cb = 0, cn = 0, pos = 0;
    std::vector<uint32_t> src_rows;   // empty: a run, else the explicit row list
    std::vector<uint32_t> col_list;
    bool list() const { return !src_rows.empty(); }
};

// One staging group, as one upload call stages it: one segment (a plain call) or several (a fused call: the
// joined `sources` of upload_fused_q4a8_tcc, in call order). `format` is the native plane class of the call; the
// legacy fields mirror segment 0. Every segment of one group shares the group's column width, because the runner
// packs one column count per upload call.
struct Group {
    std::string tensor;             // first segment's tensor
    NativeFormat format = NativeFormat::VjQ4A8;
    uint32_t source_type = 0, expert = 0;
    int rank = -1;
    uint64_t first = 0, rows = 0, cb = 0, cn = 0, bytes = 0;
    std::vector<uint32_t> col_list;
    std::vector<Segment> segs;      // at least one; segs[0] mirrors tensor/first/rows/cb/cn
};

struct Weight {
    std::string role;            // "attn_qkv", "gdn_qkv_gab", "expert_gate_up", "lm_head", ...
    Target target = Target::Trunk;
    NativeFormat format = NativeFormat::VjQ4A8;
    uint32_t layer = UINT32_MAX, expert = UINT32_MAX;
    std::vector<Group> groups;
    uint64_t rank_bytes = 0;
    std::string sha256; // digest of the group bytes concatenated in order
};

// One row per plan rank of the per-rank maps, so the runner can prove it reproduces the same split.
struct RankMaps {
    // Per plan rank: the source row split (voc/ff: one begin/rows pair per rank, index = rank).
    std::vector<uint32_t> voc_begin, voc_rows, ff_begin, ff_rows, gdn_qkv_rows, gdn_v_rows, gdn_v_heads;
    uint32_t gdn_nk = 0, gdn_nv = 0, gqa_nq = 0, gqa_nkv = 0, gqa_q_begin = 0, gqa_kv_begin = 0;
};

struct Manifest {
    uint32_t version = kVersion, tp = 0, blocks = 0, n_vocab = 0;
    uint32_t n_embd = 0, n_head = 0, n_head_kv = 0, n_ff_exp = 0;
    uint32_t ssm_state = 0, ssm_groups = 0, ssm_v_heads = 0;
    std::vector<uint8_t> recurrent;
    std::vector<double> rank_bw;
    std::vector<Target> targets;
    std::vector<RankMaps> ranks;
    std::vector<Weight> weights;
    std::string model_id;
    std::string source_identity; // cache::model_identity() of the source (metadata + tensor table)
};

[[noreturn]] void refuse(const std::string& why);

struct PlanOptions {
    uint32_t tp = 1;
    std::vector<double> rank_bw; // empty: equal-bandwidth default; else one positive value per rank
    std::vector<Target> targets = {Target::Trunk, Target::Head};
};
Manifest plan(const GgufFile&, const PlanOptions& = {});
void set_source_identity(Manifest&, const GgufFile&);

std::string layout_hash(const Manifest&);

struct Stored {
    size_t weight = 0;
    Group group;
    StoredGroup bytes;
};
using GroupSink = std::function<void(const Stored&)>;
struct PackStats {
    uint64_t weights = 0, groups = 0, packed = 0, total = 0;
};

// Produce every group from `source_path` (fills each Weight::sha256).
PackStats materialize(const std::string& source_path, Manifest&, const GroupSink& = {});
// Repack every group a second time and compare bytes + digests; refuses on any difference.
PackStats verify_against_source(const std::string& source_path, Manifest&);
// Write the .vjpack v2 container (2 MiB rank blobs, 256-byte group offsets, trailing sha256); atomic.
PackStats write_pack(const std::string& out_path, Manifest&, const std::string& source_path);
// Reader: structure, identity + layout re-derivation, then every group digest.
PackStats read_pack(const std::string& path, const std::string& source_path, Manifest* = nullptr,
                    const GroupSink& = {});

// The single production path for one group (shared by the writer, the reader check and the reference test).
namespace detail {
StoredGroup produce_one(GgufFile&, const Group&);
void produce(GgufFile&, Manifest&, const std::function<void(const Weight&, const Group&, const StoredGroup&)>&);
} // namespace detail

} // namespace vegajet::pack::planes
