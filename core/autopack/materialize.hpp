// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/autopack/cache.hpp"
#include <functional>

namespace vegajet::pack {
// Internal CPU stream, not PackFormat or a serving ABI. Omitted slice "format"
// means "source"; explicit VJ_Q8_DP4A, VJ_Q4_DOT8, VJ_Q4_A8, VJ_IQ_PACKED,
// VJ_Q3_DOT8 and VJ_Q2_DOT8 use
// the existing repackers. Sub4 slices require format/group/bits/xor/planned_bytes;
// bytes/source_offset still describe source extents, cards count packed residency.
// A true "fwht64" is valid only for VJ_Q4_DOT8.
struct MaterializeOptions {
    uint32_t rows_per_buffer = 256;
    // Payload/repacker working-set bound, excluding metadata and caller retention.
    uint64_t working_bytes = 64ull << 20;
};
struct BufferPlane {
    std::string name;
    uint64_t offset = 0, bytes = 0, row_stride = 0;
};
struct HostBuffer {
    std::string tensor, format;
    int rank = -1; // host_sink receives rank -1 only, including retained cut experts
    uint32_t layer = UINT32_MAX, expert = UINT32_MAX;
    bool cut = false, fwht64 = false;
    uint64_t row_begin = 0, row_end = 0, cols = 0, source_offset = 0;
    uint32_t source_type = 0;
    uint32_t group = 0, bits = 0;
    bool tcc_xor = false;
    std::vector<uint8_t> bytes; // planes concatenated in the documented order
    std::vector<BufferPlane> planes;
    std::string sha256; // every byte, including native padding, covered
};
struct MaterializedTotal {
    uint64_t bytes = 0, buffers = 0;
    // FNV-1a-64 of concatenated output bytes, in callback/plane order.
    // Non-cryptographic; each individual buffer additionally has SHA-256.
    uint64_t fnv1a64 = 14695981039346656037ull;
};
struct MaterializeReport {
    std::string model_identity, pack_key;
    std::vector<MaterializedTotal> ranks;
    MaterializedTotal host;
    uint64_t peak_buffer_bytes = 0;
};
using BufferSink = std::function<void(const HostBuffer&)>;
// Validates ALL identity, geometry, coverage and source-byte accounting before
// reading any weight. Throws std::runtime_error on refusal. Sink exceptions abort.
// One bounded row chunk of one tensor at a time; callback data expires on return.
// Separate sinks let the consumer route host/cut experts to a host buffer list.
// Native chunks are independently packed, NOT concatenatable into a full tensor's
// multi-plane layout: use each chunk's rows and plane offsets when uploading.
// Sub4 chunks each include a 16-byte code guard; planned_bytes counts ONE guard
// per whole slice. Stream checksums/byte totals include duplicated chunk guards.
// Assumes an immutable source file throughout the call. Identity is metadata/table
// identity (v2 contract), NOT a content hash; emitted checksums cover actual weights.
MaterializeReport materialize(const std::string& model, const cache::Pack& validated_pack, const BufferSink& rank_sink,
                              const BufferSink& host_sink, const MaterializeOptions& = {});
} // namespace vegajet::pack
