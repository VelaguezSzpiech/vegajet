// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ-201: consume a `.vjpack` at load time (docs/plan/VJ201_PACK_UPLOAD.md).
//
// Off by default and opt-in in two ways: the operator sets `VEGAJET_PACK=<file>` and/or passes `--pack <file>`
// (plumbed through OrnithGpuOptions/.pack_path). With neither set the runner never calls into this file and every
// uploaded byte is exactly what the source-repack path produced before. With one set, the runner:
//   1. opens the pack and binds it to THIS load: tp, the per-rank row splits computed from the runner's bandwidth
//      vector, and the source model identity as the pack recorded it. Any difference refuses the load with a
//      message naming both sides - a pack is never silently mis-loaded;
//   2. serves the dense-trunk, shared-expert and LM-head upload calls the pack covers from the pack's verbatim
//      native planes, with the runner's own strides and VRAM layout. One pack group is one runner call: a fused
//      call (`upload_fused_q4a8_tcc` with several row sources) is one "fused" group whose segments are the call's
//      sources in order; a gathered row list (GDN qkv / value rows) is one "list" group; a single contiguous run
//      is one "run" group;
//   3. leaves every call it does not cover (routed experts, norms, ssm_a/dt/conv1d, routers, the nextn block, and
//      FWHT/SUB4/TCC-xor/--dot8-ab sidecars) on the existing source-code path, and refuses the pack for affected
//      tensors when any of those configurations is active instead of mixing a rotated/sidecar plane with a packed
//      one.
//
// The selection, validation, call composition and fallback decisions live here (not in the frozen oracle
// models/ornith/ornith_gpu.cpp), so they are unit-tested on the CPU: tests/test_vjpack_load.cpp, and the
// per-call byte identity against the oracle's own upload routines is tests/test_vjpack_oracle_identity.cpp.
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::pack::vjload {

// VEGAJET_PACK / --pack. Returns the empty string when neither is set (the default: no pack).
std::string resolve_pack_path(const char* env_value, const std::string& flag_value);

// Load configuration that decides whether the pack may serve calls at all.
struct Mode {
    bool sub4 = false;      // VEGAJET_SUB4_DOT8 (or a -D default): the runner derives a sub-4-bit sidecar from its
                            // host qs/dm vectors, which a packed call does not keep.
    bool tcc_xor = false;   // quant::tcc_xor_enabled(): an alternate VRAM row layout.
    bool fwht_dense = false; // --prefill-dot8 --dot8-fwht: a second, FWHT-rotated copy per dense projection.
    bool dot8_ab = false;   // --dot8-ab consumes routed/derived planes the pack does not carry.
};

// What the runner looks a call up by: the rank's measured bandwidth list and the per-rank maps its sharder built.
// `voc_begin/voc_rows` and `ff_begin/ff_rows` are indexed by rank (the runner's voc_off/voc_rows and
// local_ff_off/local_ff_r); the GDN/GQA lists are the runner's own row/head maps.
struct LoadMaps {
    uint32_t tp = 0;
    std::vector<double> rank_bw;
    std::vector<uint32_t> voc_begin, voc_rows, ff_begin, ff_rows, gdn_qkv_rows, gdn_v_rows, gdn_v_heads;
    uint32_t gdn_nk = 0, gdn_nv = 0, gqa_nq = 0, gqa_nkv = 0, gqa_q_begin = 0, gqa_kv_begin = 0;
};

// Why a pack may not serve a call (logged once per tensor, then the call repacks from the source as before).
enum class Skip {
    Ok = 0,
    NotPacked,   // the pack has no group that matches this call's sources exactly
    Sub4,        // SUB4/MiLo sidecar active
    TccXor,      // TCC xor layout active
    Fwht,        // the call asks for the FWHT-rotated twin
    Dot8Ab,      // --dot8-ab active
    NotIndexed,  // the call's structural kind cannot be served (explicit column list, non-run row source)
    Segments,    // no single stored group joins this call's segments (a fused call the pack stores split)
    Stride,      // a matching group exists but its native plane strides are not this call's layout
};
const char* skip_name(Skip);

// One row source of an upload call, as the runner passes it: a tensor name plus either a contiguous run
// (`first`, `rows`) or an explicit row list (`row_list`, upload order). `cb`/`cols` are the call's column window
// for this source (cols 0: unused by the call, e.g. an explicit column-index list).
struct Source {
    std::string tensor;
    uint64_t first = 0, rows = 0;
    std::vector<uint32_t> row_list;
    uint64_t cb = 0, cols = 0;
    bool list() const { return !row_list.empty(); }
};

// The runner's own Source for one row source of an upload call (models/ornith/ornith_gpu.cpp upload_fused_q4a8_tcc).
// `rows` is the call's upload order: a contiguous run [front, front+N) becomes a run source (`first`/`rows`, no row
// list), anything else a list source (`row_list`, `rows` = its size). This is the ONLY shape plan_call is asked about,
// so the identity test builds its Sources through it too. `cols` is the call's column count, `cb` its column start.
Source source_from_rows(const std::string& tensor, const std::vector<uint32_t>& rows, uint64_t cb, uint64_t cols);

// What a plan serves: per call kind and bytes left on the source path.
enum class Kind { Fused, Run, List, Expert };

// The pack's groups that serve one upload call, with the call's native layout. `groups` holds one group per
// segment (a plain call: exactly one). All groups share the runner's qs/dm row strides, which is the layout
// check the hook refuses on.
struct Plan {
    Skip skip = Skip::NotPacked;
    Kind kind = Kind::Run;
    uint32_t rank = 0, rows = 0, cols = 0;   // whole call: staging rows and packed column width (stride base)
    uint64_t qs_stride = 0, dm_stride = 0;   // as the runner's own upload allocates them for this call
    bool q8 = false;                         // false: VJ_Q4_A8 (dm_stride = C/32*4); true: VJ_Q8_DP4A (fp16, C/32*2)
    uint64_t bytes = 0;                      // qs + dm/ds bytes of the whole call
    const struct Loaded* pack = nullptr;     // opaque owner; null when skip != Ok
    std::vector<uint32_t> group;             // indices into Loaded::ranks[rank], one per segment, in call order
};

// An opened, validated pack: its manifest records plus the per-rank group directory. `open_pack` refuses (error set,
// false) when the container or its layout identity is unusable; `bind` (below) refuses when it does not match this
// load.
struct Loaded {
    std::string path;
    uint32_t tp = 0, format = 0;
    std::vector<double> rank_bw;
    std::string model_hash, layout_hash;
    // One upload segment of a stored group, as the pack's manifest records it.
    struct Segment {
        std::string tensor;
        std::string kind = "run";             // "run" | "list"
        uint64_t first = 0, rows = 0;
        std::vector<uint32_t> row_list;       // kind "list": explicit source rows, upload order
        uint64_t cb = 0, cols = 0;            // the segment's own column window
    };
    // Native groups per rank, in the pack's (runner upload) order.
    struct Group {
        std::string tensor, kind;             // kind: q4a8 | q8 | iq | fused
        uint64_t first = 0, rows = 0, cb = 0, cols = 0; // first segment's run (legacy view of the entry)
        uint64_t qs_stride = 0, dm_stride = 0;
        std::string sha256;
        uint64_t payload_offset = 0; // rank-payload relative
        std::vector<Segment> segs;    // one per call segment, in call order (at least one)
        uint64_t bytes() const { return rows * (qs_stride + dm_stride); }
    };
    std::vector<std::vector<Group>> ranks; // indexed by rank
    std::vector<uint64_t> rank_offset, rank_bytes; // payload-relative base and blob size per rank
    uint64_t payload_bytes(const Group& g) const { return g.rows * (g.qs_stride + g.dm_stride); }
};
bool open_pack(const std::string& path, Loaded& out, std::string& error);

// True when the configuration lets a pack serve any call.
bool usable(const Mode&);

// Does the pack for `tensor` record the same row split the runner computed? `pack_begin/pack_rows` and
// `runner_begin/runner_rows` are joined into "0/512 256/256" for the log. `what` names the split ("LM-head (vocab)").
struct SplitCheck {
    bool ok = false;
    std::string detail;
};
SplitCheck split_match(const char* what, const std::vector<uint32_t>& pack_begin, const std::vector<uint32_t>& pack_rows,
                       const std::vector<uint32_t>& runner_begin, const std::vector<uint32_t>& runner_rows);

// Posture of the pack's recorded layout for this load: tp, every per-rank split the runner derives, and the
// model/layout digests. On mismatch `error` names both sides. `pack_layout_hash` is the pack's own recorded layout
// digest, `model_hash` its model identity.
bool bind(const Loaded&, const LoadMaps& runner, const std::string& source_identity, std::string& error);

// The groups that serve one call, or a skip reason. Never guesses: the call's sources must match one group's
// segments exactly - same tensors in the same order, same row runs / row lists in the same order, same column
// windows - and every segment's strides must be the ones the call allocates. `q8` selects VJ_Q8_DP4A groups
// (one contiguous run, `src` of size 1). `indexed_rows`/`explicit_cols` name the structures a group never
// covers (FR-Spec shortlist, ssm_out's explicit column list).
Plan plan_call(const Loaded&, const Mode&, uint32_t rank, const std::vector<Source>& src, bool q8, bool fwht_twin,
               bool indexed_rows, bool explicit_cols);

// Bytes a call's planes occupy in VRAM (qs + dm/ds), the same size the runner allocates without a pack.
uint64_t vram_bytes(const Plan&);

// The upload of one group reads `g`'s bytes from the pack at abs_offset = rank_offset[rank] + g.payload_offset,
// in one contiguous run, and hands them to the runner's two plane uploads. `verify_group` re-hashes a copy of those
// bytes and refuses a pack whose payload no longer matches the group digest it recorded.
uint64_t abs_offset(const Loaded&, uint32_t rank, const Loaded::Group&);
// Read the group's qs||dm planes (payload_bytes(g) bytes) into `dst`: one pread of the pack at abs_offset. Returns
// false on a short read or an out-of-range group.
bool read_group(const Loaded&, uint32_t rank, const Loaded::Group&, void* dst, uint64_t bytes);
std::string group_digest(const std::string& bytes); // hex SHA-256 of the group's qs||dm planes
bool verify_group(const Loaded&, uint32_t rank, const Loaded::Group&, std::string& error);

// Per-load accounting for the single log line the hook prints: how many calls the pack served, how many fell back,
// how many bytes each way, per call kind, and why the fallbacks fell back.
struct Report {
    uint64_t served_calls = 0, fallback_calls = 0;
    uint64_t served_bytes = 0, fallback_bytes = 0;
    static constexpr size_t kKinds = 4, kSkips = 9;
    uint64_t served_by_kind[kKinds] = {}, served_bytes_by_kind[kKinds] = {};
    uint64_t fallback_by_kind[kKinds] = {}, fallback_bytes_by_kind[kKinds] = {};
    uint64_t skip_histogram[kSkips] = {};
    // served: the plan's own byte count; skip: the reasons; fallback_row_bytes: what the source path will build
    // for the call (used only when the call repacks).
    void note(const Plan&, uint64_t fallback_row_bytes = 0, Skip = Skip::NotPacked);
};
const char* kind_name(Kind);
std::string report_line(const Loaded&, const Report&);

} // namespace vegajet::pack::vjload
