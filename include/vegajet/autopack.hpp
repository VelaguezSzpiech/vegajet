// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vegajet/planner.hpp"
#include <cstdint>
#include <string>
#include <vector>
namespace vegajet::pack {
// VJ-201 schema contract only: no reader/writer implemented here.
struct RankBlob {
    std::string card_unique_id, isa, filename;
    uint64_t bytes = 0;
};
struct PackFormat {
    uint32_t schema = 1;
    std::string gguf_sha256, plan_hash, vegajet_version;
    std::vector<RankBlob> ranks; // rank order, identity attached to each blob
    std::vector<planning::TensorPlacement> tensors;
};
constexpr uint64_t kBlobAlignmentBytes = 2ull << 20;
constexpr uint64_t kUploadChunkBytes = 4ull << 20;
// Legacy source aliases; values and pack schema are unchanged.
constexpr uint64_t kBlobAlignment = kBlobAlignmentBytes;
constexpr uint64_t kUploadChunk = kUploadChunkBytes;
// VJ-201 v2 rank payload map: each rank's "tensors" entry that carries "kind" is one NativeGroup
// (below). Fields are appended, never reordered, so the streaming uploader parses the same JSON blob.
//   kind        "q4a8" | "q8" | "iq" | "source"  (native plane class, see include/vegajet/vjpack_upload.hpp)
//   tensor      source tensor name; first/rows: source row run; e/layer: expert/layer of a 3-D stack
//   cols/cb     packed column count and source column window start; cols_list: explicit source columns
//   qs_stride   native qs row stride (bytes); dm_stride: native dm/ds row stride (bytes; 0 for "iq")
//   expert_bytes one expert's packed bytes (3-D stacks) or 0
//   sha256      digest of the group's native bytes (qs plane then dm plane, padding included)
// offsets below are relative to the rank payload start; groups follow in listed order, each aligned to
// kTensorAlignmentBytes, so inserting a pre-packed plane is one contiguous copy at (payload, offset).
constexpr uint64_t kTensorAlignmentBytes = 256;
// Native plane class of a NativeGroup ("kind"): q4a8 = VJ_Q4_A8 (qs row stride + per-32 dm word),
// q8 = VJ_Q8_DP4A (qs + per-32 fp16 ds), iq = VJ_IQ_PACKED scale/sign/index blocks, source = verbatim.
enum class NativePlane : uint32_t { Q4A8 = 0, Q8 = 1, Iq = 2, Source = 3 };
inline bool parse_native_plane(const std::string& s, NativePlane& out) {
    if (s == "q4a8") out = NativePlane::Q4A8;
    else if (s == "q8") out = NativePlane::Q8;
    else if (s == "iq") out = NativePlane::Iq;
    else if (s == "source") out = NativePlane::Source;
    else return false;
    return true;
}
inline bool parse_native_kind(const std::string& s, NativePlane& out) { return parse_native_plane(s, out); }
// v3 (VJ-201 trunk coverage, pack format 3): a group stores ONE OR MORE column windows of its source row run
// ("columns"), and a "fused" group stores a list of segments ("calls"): the concatenation of several upload
// calls, in the runner's own call order, one segment per fused row source. Every segment carries its own source
// tensor, row run / row list and column window, because that is exactly what the runner's staging rows are.
//
//   columns[]    {"tensor","cb","cols"} x n         (legacy single-window group: one entry, n == 1)
//   calls[n]     used by "fused" groups, segment i covers local rows rows_off[i] .. rows_off[i] + rows[i)
//                {"tensor","first","rows","columns":[{"cb","cols"}...]}
//                "first"/"src_rows" describe the source run ("kind":"run") or the explicit source row list
//                ("kind":"list", "src_rows":[...]) the segment gathers, in upload order.
//                3-D stacks ("kind":"expert") keep the legacy first/rows form and never form a fused group.
// A group is served only when a call asks for exactly its segments (plan "kind": fused / run / list / expert)
// and every native plane stride is the one that call allocates.
struct NativeGroupCall {
    std::string tensor;                 // source tensor name
    std::string kind = "run";           // "run" | "list" | "expert"
    std::string seg = "run";            // the manifest's segment kind ("run" | "list")
    uint64_t first = 0, rows = 0;       // run: source row run; expert: expert index walk (unused by the hook)
    std::vector<uint32_t> src_rows;     // list: explicit source rows, upload order
    std::vector<std::pair<uint64_t, uint64_t>> columns; // (source column start, column count), packed in this order
};
struct NativeGroup {
    std::string tensor, kind, sha256;
    uint32_t source_type = 0, expert = 0, layer = UINT32_MAX;
    uint64_t offset = 0, bytes = 0, first = 0, rows = 0, cb = 0, cols = 0;
    uint64_t qs_stride = 0, dm_stride = 0, expert_bytes = 0;
    std::vector<uint32_t> cols_list;
    std::string role, format; // writer metadata (harness role, native format name); not needed to insert
    std::vector<NativeGroupCall> columns;   // per-segment column windows (v3); empty on v1/v2 entries
    std::vector<NativeGroupCall> calls;     // fused segments (v3, kind "fused"); empty otherwise
};
inline const char* native_plane_name(NativePlane p) {
    switch (p) {
        case NativePlane::Q4A8: return "q4a8";
        case NativePlane::Q8: return "q8";
        case NativePlane::Iq: return "iq";
        case NativePlane::Source: return "source";
    }
    return "?";
}
} // namespace vegajet::pack
