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
// VJ-201 v2 rank payload map (atomically appended: the streaming uploader parses it out of the same JSON
// blob so no earlier field moves). Each entry names one native weight group of one rank:
//   kind        "q4a8" | "q8" | "iq" | "source"  (native plane class, see include/vegajet/vjpack_upload.hpp)
//   tensor      source tensor name; first/rows: source row run; e/layer: expert/layer of a 3-D stack
//   cols/cb     packed column count and source column window start; cols_list: explicit source columns
//   qs_stride   native qs row stride (bytes); dm_stride: native dm/ds row stride (bytes; 0 for "iq")
//   expert_bytes one expert's packed bytes (3-D stacks) or 0
//   sha256      digest of the group's native bytes (qs plane then dm plane, padding included)
// offsets below are relative to the rank payload start; groups follow in listed order, each aligned to
// kTensorAlignmentBytes, so inserting a pre-packed plane is one contiguous copy at (payload, offset).
struct PackGroupV2 {
    std::string tensor, kind, sha256;
    uint32_t source_type = 0, expert = 0, layer = UINT32_MAX;
    uint64_t offset = 0, bytes = 0, first = 0, rows = 0, cb = 0, cols = 0;
    uint64_t qs_stride = 0, dm_stride = 0, expert_bytes = 0;
    std::vector<uint32_t> cols_list;
};
constexpr uint64_t kTensorAlignmentBytes = 256;
} // namespace vegajet::pack
