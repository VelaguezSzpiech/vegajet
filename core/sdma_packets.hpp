// SPDX-License-Identifier: AGPL-3.0-only
// SDMA packet encoding and byte-ring arithmetic for the gfx906 (Vega 20, SDMA v4.0) copy queue.
//
// Pure host code: no ioctl, no /dev/kfd. Compiled into the CPU-only build and unit tested there
// (tests/test_sdma_packets.cpp, registered by cmake/lanes/sdma.cmake). core/kfd_runtime.cpp only writes the
// packets this header encodes into the ring.
//
// Packet layouts and field values mirror the Linux kernel's gfx906 SDMA v4.0 encoder:
//   drivers/gpu/drm/amd/amdgpu/vega10_sdma_pkt_open.h - SDMA_PKT_* bit fields and SDMA_PKT_HEADER_OP/SUB_OP
//   drivers/gpu/drm/amd/amdgpu/sdma_v4_0.c           - sdma_v4_0_emit_copy_buffer() / sdma_v4_0_emit_fence(),
//                                                     SDMA_OP_COPY = 1, SDMA_SUBOP_COPY_LINEAR = 0, SDMA_OP_FENCE = 4,
//                                                     the v4 "count is bytes - 1" rule and copy_max_bytes = 0x400000.
//
//   COPY_LINEAR: dw0 = HEADER(OP(SDMA_OP_COPY) | SUB_OP(SDMA_SUBOP_COPY_LINEAR) | COUNT(bytes - 1))
//                dw1 = parameter 0 (cache policy; 0 = default streaming copy)
//                dw2 = byte_count - 1
//                dw3/dw4 = src addr lo/hi
//                dw5/dw6 = dst addr lo/hi
//   FENCE:       dw0 = HEADER(OP(SDMA_OP_FENCE))
//                dw1/dw2 = address lo/hi
//                dw3 = data (the 32-bit value the engine stores on completion)
//
// The encoders store bytes with per-byte writes from a signature-checked local rather than a whole-packet
// memcpy of a dword array: on this host class (x86-64, glibc 2.39, gcc 13 at -O0) an inlined multi-span memcpy
// reorders the byte stream when the source is a dword array, while plain stores are exact and portable.
#pragma once

#include <cstddef>
#include <cstdint>

namespace vegajet::kfd::sdma {

// ---- SDMA v4.0 opcodes (sdma_v4_0.c) -----------------------------------------------------------------------
constexpr uint32_t kOpCopy = 1u;          // SDMA_OP_COPY
constexpr uint32_t kOpFence = 4u;         // SDMA_OP_FENCE
constexpr uint32_t kSubOpCopyLinear = 0u; // SDMA_SUBOP_COPY_LINEAR

// SDMA_PKT_HEADER: bits 31:28 sub_op, 27:26 op (2-bit window of the op code), 25:16 count (10 bits), 15:8
// one-bit, 7:0 reserved. SDMA_PKT_HEADER_OP(x) is ((x) >> 2), so SDMA_OP_FENCE (4) lands in the 2-bit field as 0.
constexpr uint32_t kHeaderIbLinear = 0u;    // ib bit clear: the body carries the addresses
constexpr uint32_t kCachePolicyStream = 0u; // default copy cache policy (kernel: 0 for linear copies)
constexpr uint32_t kLegalOneBit = 1u;       // SDMA_PKT_COPY_LINEAR_HEADER_ONE_BIT

constexpr size_t kHeaderBytes = 8;
constexpr size_t kCopyLinearBodyDwords = 5; // count, src lo/hi, dst lo/hi
constexpr size_t kCopyLinearBytes = kHeaderBytes + kCopyLinearBodyDwords * 4; // 28
constexpr size_t kFenceBytes = 16;                                            // 4 dwords
constexpr size_t kAlignedMinCopyBytes = 4;                                    // v4 copy needs 4-byte multiples

// SDMA_PKT_COPY_LINEAR_HEADER_COUNT is 10 bits and v4 counts bytes - 1: one packet copies at most 1024 bytes.
// The kernel's copy_max_bytes (0x400000 on gfx906) bounds a whole transfer, not one packet.
constexpr uint32_t kMaxCopyCountField = 0x3FFu;
constexpr uint32_t kMaxCopyBytes = kMaxCopyCountField + 1u; // 1024 bytes per packet, exactly
constexpr uint32_t kMaxTransferBytes = 0x400000u;           // gfx906 copy_max_bytes

inline uint32_t header_dword(uint32_t sub_op, uint32_t op, uint32_t count_field, uint32_t one_bit) {
    return ((sub_op & 0xFu) << 28) | ((op & 0x3u) << 26) | ((count_field & 0x3FFu) << 16) |
           ((one_bit & 0xFFu) << 8);
}

inline uint32_t info_dword(uint32_t ib_linear, uint32_t cache_policy) {
    return ((ib_linear & 0x1u) << 29) | ((cache_policy & 0x3u) << 26);
}

// Writes one little-endian dword; the only store pattern the encoders use.
inline void store32(uint8_t* out, size_t byte_off, uint32_t v) {
    out[byte_off + 0] = static_cast<uint8_t>(v & 0xFFu);
    out[byte_off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    out[byte_off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    out[byte_off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
}

// SDMA_OP_COPY / SDMA_SUBOP_COPY_LINEAR: one packet copies [src, src+bytes) -> [dst, dst+bytes).
// Returns false (never clamps) when bytes is outside [4, kMaxCopyBytes], not a multiple of 4, or an address is
// not dword aligned.
inline bool encode_copy_linear(uint8_t* out, uint32_t bytes, uint64_t dst, uint64_t src) {
    if (!out || bytes < kAlignedMinCopyBytes || bytes > kMaxCopyBytes || (bytes % 4u) != 0) return false;
    if (((dst | src) & 3u) != 0) return false;
    const uint32_t dw[7] = {
        header_dword(kSubOpCopyLinear, kOpCopy, bytes - 1u, kLegalOneBit),
        info_dword(kHeaderIbLinear, kCachePolicyStream),
        bytes - 1u,
        static_cast<uint32_t>(src & 0xFFFFFFFFu),
        static_cast<uint32_t>(src >> 32),
        static_cast<uint32_t>(dst & 0xFFFFFFFFu),
        static_cast<uint32_t>(dst >> 32),
    };
    for (size_t i = 0; i < 7; ++i) store32(out, i * 4, dw[i]);
    return true;
}

// SDMA_OP_FENCE: the engine stores the 32-bit `value` at GPU-visible `address` once every earlier packet
// finished.
inline bool encode_fence(uint8_t* out, uint64_t address, uint32_t value) {
    if (!out || (address & 3u) != 0) return false;
    const uint32_t dw[4] = {
        header_dword(0u, kOpFence, 0u, kLegalOneBit),
        static_cast<uint32_t>(address & 0xFFFFFFFFu),
        static_cast<uint32_t>(address >> 32),
        value,
    };
    for (size_t i = 0; i < 4; ++i) store32(out, i * 4, dw[i]);
    return true;
}

// ---- Chunking ----------------------------------------------------------------------------------------------
// A copy of `bytes` from src_va to dst_va is at most `max_packet` bytes per packet (clamped to the hardware
// maximum). The plan is every packet this copy needs, in order; an empty plan means "cannot encode this copy
// as-is" (bytes == 0, not a multiple of 4, unaligned addresses, or more bytes than kMaxTransferBytes).
struct Piece {
    uint64_t dst_va;
    uint64_t src_va;
    uint32_t bytes;
    uint32_t ring_off; // byte offset of the packet inside the ring
};

// Offset of the first packet of a transaction starting at ring byte offset `at`: padded up to kCopyLinearBytes
// so every packet and the fence stay dword aligned.
inline uint32_t first_packet_offset(uint32_t at) {
    const uint32_t r = at % kCopyLinearBytes;
    return (r == 0) ? at : at + (kCopyLinearBytes - r);
}

// total packet bytes = pad + pieces * kCopyLinearBytes + kFenceBytes.
inline bool plan_copy(uint64_t dst_va, uint64_t src_va, uint64_t bytes, uint64_t max_packet, uint32_t ring_at,
                      Piece* out, size_t out_cap, size_t& out_count, uint32_t& packet_bytes) {
    out_count = 0;
    packet_bytes = 0;
    if (bytes == 0 || (bytes % kAlignedMinCopyBytes) != 0 || ((dst_va | src_va) & 3u) != 0) return false;
    if (bytes > kMaxTransferBytes) return false;
    if (!out || out_cap == 0) return false;
    if (max_packet < kAlignedMinCopyBytes) max_packet = kAlignedMinCopyBytes;
    if (max_packet > kMaxCopyBytes) max_packet = kMaxCopyBytes;
    max_packet &= ~uint64_t(3); // whole dwords
    const uint32_t start = first_packet_offset(ring_at);
    uint32_t at = start;
    uint64_t done = 0;
    while (done < bytes) {
        if (out_count >= out_cap) return false;
        const uint64_t left = bytes - done;
        const uint32_t n = static_cast<uint32_t>(left < max_packet ? left : max_packet);
        out[out_count++] = Piece{dst_va + done, src_va + done, n, at};
        at += static_cast<uint32_t>(kCopyLinearBytes);
        done += n;
    }
    packet_bytes = at + static_cast<uint32_t>(kFenceBytes) - start;
    return true;
}

// ---- Byte-ring arithmetic ----------------------------------------------------------------------------------
// SDMA rings count wptr in BYTES modulo the ring size; the engine sees the wrapped value.
inline uint32_t ring_wrap(uint64_t byte_cursor, uint32_t ring_bytes) {
    return ring_bytes ? static_cast<uint32_t>(byte_cursor % ring_bytes) : 0;
}

// Bytes free from the wrapped read pointer to the write cursor (the ring never fills fully).
inline uint32_t ring_free(uint32_t wptr, uint32_t rptr, uint32_t ring_bytes) {
    if (!ring_bytes) return 0;
    const uint32_t used = (wptr >= rptr) ? (wptr - rptr) : (ring_bytes - rptr + wptr);
    return (used >= ring_bytes) ? 0 : ring_bytes - used;
}

// The largest power-of-two ring that fits ring_bytes (KFD ring_size must be a power of two).
inline uint32_t ring_pow2(uint32_t ring_bytes) {
    uint32_t p = 1;
    while ((p << 1) >= p && (p << 1) <= ring_bytes) p <<= 1;
    return p;
}

// Doorbell value for a byte cursor: the wrapped byte offset the engine consumes up to (64-bit doorbell write).
inline uint32_t doorbell_for(uint64_t byte_cursor, uint32_t ring_bytes) {
    return ring_wrap(byte_cursor, ring_bytes);
}

// Fence words are a 32-bit counter at a fixed address; the host polls equality, starting at 1 (0 = not done).
inline uint64_t fence_next(uint64_t seq) { return seq + 1; }
inline uint32_t fence_value(uint64_t seq) { return static_cast<uint32_t>(seq); }

} // namespace vegajet::kfd::sdma
