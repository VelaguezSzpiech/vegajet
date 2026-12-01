// SPDX-License-Identifier: AGPL-3.0-only
// core/sdma_packets.hpp against the Linux kernel's gfx9 SDMA encoder (vega10_sdma_pkt_open.h, sdma_v4_0.c v6.12).
#include "core/sdma_packets.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

using namespace vegajet::kfd::sdma;

static int failures = 0;
#define CHECK(c)                                                                                                     \
    do {                                                                                                             \
        if (!(c)) {                                                                                                  \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                                        \
            ++failures;                                                                                              \
        }                                                                                                            \
    } while (0)

int main() {
    // Opcodes and header layout: op in bits 7:0, sub_op in bits 15:8.
    CHECK(kOpNop == 0 && kOpCopy == 1 && kOpFence == 5 && kSubOpCopyLinear == 0);
    CHECK(header(kOpCopy, kSubOpCopyLinear) == 0x00000001u);
    CHECK(header(kOpFence, 0) == 0x00000005u);
    CHECK(header(0x12, 0x34) == 0x00003412u);
    CHECK(kMaxCopyBytes == 0x400000u); // sdma_v4_0 copy_max_bytes

    // sdma_v4_0_emit_copy_buffer(src = 0x00007f1234567000, dst = 0x0000000100000040, 4096 bytes).
    uint32_t c[kCopyLinearDwords];
    CHECK(encode_copy_linear(c, 4096, 0x0000000100000040ull, 0x00007f1234567000ull));
    const uint32_t want_c[7] = {0x00000001u, 4095u, 0u, 0x34567000u, 0x00007f12u, 0x00000040u, 0x00000001u};
    CHECK(std::memcmp(c, want_c, sizeof c) == 0);
    // Little-endian bytes in the ring: the engine reads dwords from host memory.
    uint8_t b[4];
    std::memcpy(b, &c[1], 4);
    CHECK(b[0] == 0xFF && b[1] == 0x0F && b[2] == 0 && b[3] == 0);

    // Count bounds: 1 byte .. 4 MiB per packet.
    CHECK(encode_copy_linear(c, 1, 0, 0) && c[1] == 0u);
    CHECK(encode_copy_linear(c, 3, 0, 0) && c[1] == 2u);
    CHECK(encode_copy_linear(c, kMaxCopyBytes, 0, 0) && c[1] == kCountMask);
    CHECK(!encode_copy_linear(c, kMaxCopyBytes + 1, 0, 0));
    CHECK(!encode_copy_linear(c, 0, 0, 0));
    CHECK(!encode_copy_linear(nullptr, 4, 0, 0));

    // sdma_v4_0_ring_emit_fence(addr, seq): header, addr lo, addr hi, seq; address dword aligned.
    uint32_t f[kFenceDwords];
    CHECK(encode_fence(f, 0x00007f00deadbee0ull, 7u));
    const uint32_t want_f[4] = {0x00000005u, 0xdeadbee0u, 0x00007f00u, 7u};
    CHECK(std::memcmp(f, want_f, sizeof f) == 0);
    CHECK(!encode_fence(f, 0x1002, 1));

    // Chunking: sizes 0, 1, 4 MiB, 4 MiB + 1, 9 MiB.
    CHECK(copy_packets(0) == 0);
    CHECK(copy_packets(1) == 1);
    CHECK(copy_packets(kMaxCopyBytes) == 1);
    CHECK(copy_packets(kMaxCopyBytes + 1) == 2);
    CHECK(copy_packets(9ull << 20) == 3);
    CHECK(submission_dwords(9ull << 20) == 3 * 7 + 4);
    // 64 KiB ring = 16384 dwords: (16384 - 4 - 8) / 7 = 2338 packets.
    CHECK(max_submission_bytes(65536) == 2338ull * kMaxCopyBytes);
    CHECK(max_submission_bytes(32) == 0);

    // Ring arithmetic: the published pointer is monotonic bytes; the index wraps; packets straddle the end.
    CHECK(is_pow2(65536) && !is_pow2(65535) && !is_pow2(0));
    CHECK(ring_index(0, 64) == 0 && ring_index(60, 64) == 15 && ring_index(64, 64) == 0 && ring_index(200, 64) == 2);
    std::vector<uint32_t> ring(16, 0xAAAAAAAAu); // 64-byte ring
    uint64_t cur = 52;                           // dword 13: a 7-dword packet wraps after 3 dwords
    CHECK(encode_copy_linear(c, 4096, 0x0000000100000040ull, 0x00007f1234567000ull));
    cur = ring_write(ring.data(), 64, cur, c, kCopyLinearDwords);
    CHECK(cur == 80); // monotonic, not wrapped
    CHECK(ring[13] == c[0] && ring[14] == c[1] && ring[15] == c[2]);
    CHECK(ring[0] == c[3] && ring[1] == c[4] && ring[2] == c[5] && ring[3] == c[6]);
    CHECK(ring[4] == 0xAAAAAAAAu && ring[12] == 0xAAAAAAAAu);

    if (failures == 0) std::printf("test_sdma_packets: PASS (kernel v6.12 gfx9 SDMA layouts)\n");
    return failures == 0 ? 0 : 1;
}
