// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hsaco_bundle.hpp"
#include "core/json_lite.hpp"
#include "core/quant_repacker.hpp"
#include "vegajet/autopack.hpp"
#include <cstdint>
#include <string>
#include <vector>

// VJ-201 writer support for .vjpack v2 rank payloads of native weight groups (NativeGroup in
// vegajet/autopack.hpp): plane order, strides, per-group digest and the manifest entry both the writer and
// the streaming uploader's parser must agree on.
namespace vegajet::pack {

enum class PlaneKind : uint32_t { Q4a8, Q8, Iq };
const char* plane_kind_name(PlaneKind);

// One group's stored planes:
//   q4a8: qs plane (rows x qs_stride) then dm plane (rows x dm_stride), padding included
//   q8:   qs plane (rows x qs_stride, int8) then ds plane (rows x dm_stride, fp16)
//   iq:   scale | sign | index blocks, rows x qs_stride total (dm_stride 0)
// `seg_rows[i]` is the local row count of segment i of a multi-segment group (fused call, or one upload call
// whose sources carry different column widths); empty for a single-segment group. Segments are laid out as
// consecutive local rows, so the concatenation is segment 0's rows, then segment 1's, ...
struct StoredGroup {
    PlaneKind kind = PlaneKind::Q4a8;
    std::string bytes;
    uint64_t qs_stride = 0, dm_stride = 0;
    std::string sha256;
    std::vector<uint32_t> seg_rows;
};

StoredGroup store_q4a8(const std::vector<uint8_t>& qs, const std::vector<uint32_t>& dm, uint32_t rows,
                       std::vector<uint32_t> seg_rows = {});
StoredGroup store_q8(const std::vector<int8_t>& qs, const std::vector<uint16_t>& ds, uint32_t rows,
                     std::vector<uint32_t> seg_rows = {});
StoredGroup store_iq(const std::vector<uint8_t>& scale, const std::vector<uint8_t>& sign,
                     const std::vector<uint8_t>& index, uint32_t rows);

// Deterministic manifest entry; `offset` is rank-payload relative and 256 B aligned.
void append_group_json(std::string& out, const NativeGroup& g);
bool parse_group_json(const json::Value& v, NativeGroup& g, std::string& err);

} // namespace vegajet::pack
