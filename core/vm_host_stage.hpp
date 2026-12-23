// SPDX-License-Identifier: AGPL-3.0-only
// Per-token host staging template of the M=1 decode path (core/vm_engine.cpp: step() -> StepUploads).
//
// Every M=1 token publishes a handful of small host-written values before its launches: the position words of the
// program / side descriptors, the AllReduce epoch of every ArTileDesc, the embedding row, the zeroed residual row and
// the IO block. Two costs dominated that window on bailingmoe3 (Ling-3.2-Air, TP=3, 235 dispatches):
//   * one *synchronous* kfd_memcpy_u32 round trip per destination (KfdBackend::upload -> Device::upload_to_vram ->
//     dispatch_sync: doorbell, CP, system-scope barrier-AND, host poll), 12-15 per token. That is the whole of the
//     measured X-Ray pre_us (464..1345 us) -- nothing else in the window costs more than a few microseconds;
//   * a std::vector rebuild of the destination list on every token (the tile / patch records were pushed into
//     vectors reserved for a guess of 96 / 256 entries, so a plan with more position words reallocated on the token
//     path).
// This header is the second half of the fix: a per-rank staging template whose two record lists are sized once from
// the token plan and are only reset() afterwards, so the token path performs no allocation, no growth and no map walk.
// The records are the exact kfd_step_inputs ABI (ops/kernels/vj_kfd_base.hip): {dst VA, source offset | value, dwords}.
// The AQL copy packet that carries them is enqueued by StepUploads and published with the token's first launch, so the
// host never waits for the copy -- see StepUploads::publish(defer = true).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vegajet::vmengine {

// One kfd_step_inputs record (the kernel reads it as a uint4).
struct alignas(16) StageRecord {
    uint64_t dst = 0;         // destination device VA
    uint32_t src_or_value = 0;  // tile: byte offset into the staging arena; patch: the immediate dword
    uint32_t dwords = 0;      // tile: dword count (1..256); patch: 0
};
static_assert(sizeof(StageRecord) == 16, "kfd_step_inputs record ABI");

// One work-group of kfd_step_inputs copies kStageTileBytes (256 lanes x 1 dword).
inline constexpr size_t kStageTileBytes = 1024;

// One rank's staging template of one token.
//
// Both record lists are plain arrays of the packet ABI, grown once by reserve() (from the token plan) and refilled in
// place from then on: reset() only clears the sizes, so `push_back` never allocates while the plan's word count fits.
// `overflow` is set instead of growing past the reserved capacity, which lets the caller fall back (flush + direct
// upload) rather than reallocating inside the token window.
class RankStage {
  public:
    // Bytes this rank may still stage in its slice of the pinned arena given `bytes` more payload and
    // `tiles` / `patches` more records. Record lists never grow past their reserve(): a plan that outgrows them keeps
    // working through the caller's flush fallback, it just stops being allocation-free for that token.
    bool can_stage(size_t bytes, size_t tiles, size_t patches, size_t slice_bytes) const {
        if (used + bytes + 15 + sizeof(StageRecord) * (tiles_.size() + patches_.size() + tiles + patches) > slice_bytes)
            return false;
        return tiles_.size() + tiles <= tile_cap_ && patches_.size() + patches <= patch_cap_;
    }
    // Payload-only check (no per-rank slice): used before staging a replicated input in the lead rank's slice.
    bool room(size_t bytes, size_t tiles, size_t slice_bytes) const {
        return bytes + 15 + sizeof(StageRecord) * (tiles_.size() + patches_.size() + tiles) <= slice_bytes;
    }
    // Whether a fresh payload of `bytes` (plus its tile records) can ever be staged with this template's reserved
    // tile capacity and a slice of `slice_bytes`. Callers must use a direct upload instead of starting to tile a
    // payload that cannot fit: tiling past the reservation would silently drop the tail of the upload.
    bool can_stage_upload(size_t bytes, size_t slice_bytes) const {
        if (!bytes || (bytes & 3u)) return false;
        const size_t tiles = (bytes + kStageTileBytes - 1) / kStageTileBytes;
        return bytes <= slice_bytes && tiles <= tile_cap_ &&
               bytes + 15 + sizeof(StageRecord) * tiles <= slice_bytes;
    }
    void reserve(size_t tiles, size_t patches) {
        if (tiles > tiles_.capacity()) tiles_.reserve(tiles);
        if (patches > patches_.capacity()) patches_.reserve(patches);
        tile_cap_ = tiles_.capacity();
        patch_cap_ = patches_.capacity();
    }
    void reset() {
        used = 0;
        tiles_.clear();
        patches_.clear();
        submitted = false;
        overflow = false;
    }
    // `bytes` payload bytes already staged at arena offset `src_off` are copied to `dst` (one record per 1024 B).
    // Atomic: either every tile is appended or the tile list is left untouched (never a partial/truncated payload).
    bool tile(uint64_t dst, size_t src_off, size_t bytes) {
        if (src_off > 0xFFFFFFFFull || bytes > 0x100000000ull - src_off)  // record.src_or_value is 32-bit
            return (overflow = true), false;
        const size_t need = (bytes + kStageTileBytes - 1) / kStageTileBytes;
        if (tiles_.size() + need > tile_cap_) return (overflow = true), false;
        for (size_t i = 0; i < bytes; i += kStageTileBytes) {
            tiles_.push_back(StageRecord{dst + i, static_cast<uint32_t>(src_off + i),
                                         static_cast<uint32_t>(std::min(kStageTileBytes, bytes - i) / 4)});
        }
        return true;
    }
    // Copy a payload into this rank's slice and append the tile records for it atomically. Returns false (slice and
    // tile list unchanged) when the payload/records do not fit; the caller must flush and upload directly.
    bool stage_payload(uint64_t dst, size_t bytes, size_t src_base_off, uint8_t* slice_host, size_t slice_bytes,
                       const uint8_t* src) {
        if (!src || !slice_host || !bytes || (bytes & 3u)) return false;
        const size_t need = (bytes + kStageTileBytes - 1) / kStageTileBytes;
        if (!can_stage(bytes, need, 0, slice_bytes) || src_base_off + used > 0xFFFFFFFFull ||
            bytes > 0x100000000ull - (src_base_off + used)) {
            overflow = true;
            return false;
        }
        const size_t at = used;
        std::memcpy(slice_host + at, src, bytes);
        if (!tile(dst, src_base_off + at, bytes)) return false;
        used = at + bytes;
        return true;
    }
    // One dword written straight from the record (the position / epoch words: no staging bytes at all).
    bool word(uint64_t dst, uint32_t value) {
        if (patches_.size() == patch_cap_) return (overflow = true), false;
        patches_.push_back(StageRecord{dst, value, 0});
        return true;
    }
    size_t used = 0;      // staging bytes consumed in this rank's slice
    bool submitted = false;
    bool overflow = false;
    const std::vector<StageRecord>& tiles() const { return tiles_; }
    const std::vector<StageRecord>& patches() const { return patches_; }
    size_t tile_count() const { return tiles_.size(); }
    size_t patch_count() const { return patches_.size(); }
    size_t tile_capacity() const { return tile_cap_; }
    size_t patch_capacity() const { return patch_cap_; }

  private:
    std::vector<StageRecord> tiles_, patches_;
    size_t tile_cap_ = 0, patch_cap_ = 0;
};

}  // namespace vegajet::vmengine
