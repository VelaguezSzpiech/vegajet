// SPDX-License-Identifier: AGPL-3.0-only
// SDMA packet encoding and byte-ring arithmetic for the gfx9 (Vega 10/20, SDMA v4.x) user-mode copy queue.
//
// Pure host code: no ioctl, no /dev/kfd. Compiled into the CPU-only build and unit tested there
// (tests/test_sdma_packets.cpp). core/kfd_runtime.cpp writes the dwords these helpers produce into the ring.
//
// Every value below is taken from the Linux kernel (v6.12), not inferred:
//   drivers/gpu/drm/amd/amdgpu/vega10_sdma_pkt_open.h
//     SDMA_OP_NOP 0, SDMA_OP_COPY 1, SDMA_OP_FENCE 5, SDMA_OP_TRAP 6, SDMA_SUBOP_COPY_LINEAR 0
//     SDMA_PKT_HEADER_op: bits 7:0, SDMA_PKT_HEADER_sub_op: bits 15:8
//     SDMA_PKT_COPY_LINEAR_COUNT_count: dword 1, mask 0x003FFFFF
//   drivers/gpu/drm/amd/amdgpu/sdma_v4_0.c
//     sdma_v4_0_emit_copy_buffer: HEADER_OP(COPY)|HEADER_SUB_OP(COPY_LINEAR), byte_count - 1, 0 (endian swap),
//                                 src lo, src hi, dst lo, dst hi                     (copy_num_dw = 7)
//     copy_max_bytes = 0x400000                                                       (one packet <= 4 MiB)
//     sdma_v4_0_ring_emit_fence:  HEADER_OP(FENCE), addr lo (dword aligned), addr hi, seq
//     sdma_v4_0_ring_set_wptr:    WDOORBELL64(doorbell, wptr << 2) and the same value to the wptr write-back:
//                                 the published write pointer is a monotonic 64-bit BYTE count, not wrapped; the
//                                 engine fetches ring[(wptr) mod ring_size]. Packets may straddle the ring end.
// The ring is zero-filled: a zero dword is SDMA_OP_NOP.
#pragma once

#include <cstddef>
#include <cstdint>

namespace vegajet::kfd::sdma {

constexpr uint32_t kOpNop = 0u;           // SDMA_OP_NOP
constexpr uint32_t kOpCopy = 1u;          // SDMA_OP_COPY
constexpr uint32_t kOpFence = 5u;         // SDMA_OP_FENCE
constexpr uint32_t kSubOpCopyLinear = 0u; // SDMA_SUBOP_COPY_LINEAR

constexpr size_t kCopyLinearDwords = 7;  // copy_num_dw
constexpr size_t kFenceDwords = 4;
constexpr uint32_t kCountMask = 0x003FFFFFu;           // SDMA_PKT_COPY_LINEAR_COUNT_count_mask
constexpr uint64_t kMaxCopyBytes = uint64_t(kCountMask) + 1u; // 0x400000 = copy_max_bytes

// SDMA_PKT_HEADER_OP(op) | SDMA_PKT_HEADER_SUB_OP(sub_op)
constexpr uint32_t header(uint32_t op, uint32_t sub_op) { return (op & 0xFFu) | ((sub_op & 0xFFu) << 8); }

// One COPY_LINEAR packet: [src, src + bytes) -> [dst, dst + bytes), 1 <= bytes <= kMaxCopyBytes.
inline bool encode_copy_linear(uint32_t* dw, uint64_t bytes, uint64_t dst, uint64_t src) {
    if (!dw || bytes == 0 || bytes > kMaxCopyBytes) return false;
    dw[0] = header(kOpCopy, kSubOpCopyLinear);
    dw[1] = static_cast<uint32_t>(bytes - 1u);
    dw[2] = 0u; // src/dst endian swap: none
    dw[3] = static_cast<uint32_t>(src);
    dw[4] = static_cast<uint32_t>(src >> 32);
    dw[5] = static_cast<uint32_t>(dst);
    dw[6] = static_cast<uint32_t>(dst >> 32);
    return true;
}

// FENCE: once every earlier packet completed, the engine writes the 32-bit `value` to dword-aligned `address`.
inline bool encode_fence(uint32_t* dw, uint64_t address, uint32_t value) {
    if (!dw || (address & 3u) != 0) return false;
    dw[0] = header(kOpFence, 0u);
    dw[1] = static_cast<uint32_t>(address);
    dw[2] = static_cast<uint32_t>(address >> 32);
    dw[3] = value;
    return true;
}

// Number of COPY_LINEAR packets for `bytes` (0 for an empty copy).
constexpr uint64_t copy_packets(uint64_t bytes) { return (bytes + kMaxCopyBytes - 1u) / kMaxCopyBytes; }

// Dwords one submission of `bytes` occupies: its copy packets plus the closing fence.
constexpr uint64_t submission_dwords(uint64_t bytes) { return copy_packets(bytes) * kCopyLinearDwords + kFenceDwords; }

// Largest copy one submission may carry in a ring of `ring_bytes`, keeping `reserve_dwords` free so the write
// pointer never laps the read pointer.
constexpr uint64_t max_submission_bytes(uint32_t ring_bytes, uint32_t reserve_dwords = 8) {
    const uint64_t dwords = ring_bytes / 4u;
    if (dwords <= kFenceDwords + reserve_dwords) return 0;
    return ((dwords - kFenceDwords - reserve_dwords) / kCopyLinearDwords) * kMaxCopyBytes;
}

// Ring dword index of the monotonic byte cursor (ring_bytes is a power of two).
constexpr uint32_t ring_index(uint64_t byte_cursor, uint32_t ring_bytes) {
    return static_cast<uint32_t>((byte_cursor & (uint64_t(ring_bytes) - 1u)) / 4u);
}

constexpr bool is_pow2(uint32_t x) { return x != 0 && (x & (x - 1u)) == 0; }

// Writes `n` dwords at the monotonic byte cursor, wrapping at the ring end; returns the new cursor.
inline uint64_t ring_write(uint32_t* ring, uint32_t ring_bytes, uint64_t byte_cursor, const uint32_t* dw, size_t n) {
    const uint32_t mask = ring_bytes / 4u - 1u;
    uint32_t at = ring_index(byte_cursor, ring_bytes);
    for (size_t i = 0; i < n; ++i) {
        ring[at] = dw[i];
        at = (at + 1u) & mask;
    }
    return byte_cursor + uint64_t(n) * 4u;
}

} // namespace vegajet::kfd::sdma
