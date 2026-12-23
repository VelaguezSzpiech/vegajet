// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "vegajet/autopack.hpp"
#include <cstdint>
#include <optional>
#include <string>

namespace vegajet::pack {

// Device-memory sink for streaming .vjpack v2 rank payloads from disk to GPU VRAM
// (or a mock CPU buffer in unit tests).
class DeviceUploadSink {
public:
    virtual ~DeviceUploadSink() = default;

    // Allocate a rank-local buffer of `bytes`. Return false on failure to trigger rollback.
    virtual bool alloc_rank_buffer(uint32_t rank, uint64_t bytes) = 0;

    // Copy `bytes` from host staging `src_ptr` into `rank` buffer at byte offset `dst_offset`.
    // Return false on copy failure to trigger rollback.
    virtual bool copy_chunk(uint32_t rank, uint64_t dst_offset, const void* src_ptr, uint64_t bytes) = 0;

    // Free a previously allocated rank buffer (used for rollback on failure).
    virtual void free_rank_buffer(uint32_t rank) = 0;
};

struct UploadConfig {
    // Optional single-rank filter; when unset, all ranks in the pack are uploaded.
    std::optional<uint32_t> rank_filter;
    // Maximum host staging buffer size per read/copy chunk (default 4 MiB).
    uint64_t staging_chunk_bytes = kUploadChunkBytes;
    // Verify per-rank (and whole-file when unfiltered) SHA-256 checksums while streaming.
    bool verify_sha256 = true;
    // Minimum power-of-two byte alignment enforced on explicit tensor entries if present.
    // Rank blob offsets always enforce kBlobAlignmentBytes (2 MiB).
    uint64_t tensor_alignment_bytes = 1;
};

struct UploadReport {
    uint64_t tensors_uploaded = 0;
    uint64_t bytes_uploaded = 0;
    uint32_t ranks_populated = 0;
    bool sha256_verified = false;
    double elapsed_ms = 0.0;
    double gb_per_sec = 0.0;
    // Cold-loader accounting: worker count and peak host staging committed by upload_vjpack.
    unsigned threads_used = 1;
    uint64_t peak_staging_bytes = 0;
    std::string error;

    bool ok() const noexcept { return error.empty(); }
};

// Stream a .vjpack v2 file into `sink` using bounded `cfg.staging_chunk_bytes` host chunks.
// Validates header, manifest JSON, alignment, and non-overlapping extents before allocating
// device buffers. Verifies SHA-256 on the fly and fails closed (rolling back all allocated
// buffers via `sink.free_rank_buffer`) on any error, truncation, or checksum mismatch.
UploadReport upload_vjpack(const std::string& pack_path, DeviceUploadSink& sink,
                           const UploadConfig& cfg = {});

} // namespace vegajet::pack
