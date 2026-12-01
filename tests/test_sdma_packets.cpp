// SPDX-License-Identifier: AGPL-3.0-only
// Pure host tests for core/sdma_packets.hpp (no device, no ioctl). Packets are compared as little-endian dwords
// (the byte order the SDMA engine reads from the ring), against what the Linux kernel's gfx906 SDMA v4.0 encoder
// submits (drivers/gpu/drm/amd/amdgpu/sdma_v4_0.c sdma_v4_0_emit_copy_buffer / sdma_v4_0_emit_fence, field
// layout from vega10_sdma_pkt_open.h). Covers encoding, refusals, chunking (0, 4, 1024, 4 MiB, 4 MiB + 4,
// 9 MiB) and byte-ring arithmetic.
#include "core/sdma_packets.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace s = vegajet::kfd::sdma;

namespace {
int failures = 0;
void check(bool ok, const char* what) {
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n", what);
    ++failures;
}
constexpr uint64_t MiB = 1ULL << 20;

// Reads a packet back as the dwords the engine fetches (x86-64 is little-endian).
uint32_t dword_at(const uint8_t* p, size_t i) {
    uint32_t v = 0;
    std::memcpy(&v, p + i * 4, 4);
    return v;
}

// Compares an encoded packet with the dword list the kernel builds, dword by dword.
void expect_dwords(const uint8_t* got, const uint32_t* want, size_t count, const char* what) {
    bool ok = true;
    for (size_t i = 0; i < count; ++i)
        if (dword_at(got, i) != want[i]) ok = false;
    if (ok) return;
    std::fprintf(stderr, "FAIL %s\n  got  ", what);
    for (size_t i = 0; i < count; ++i) std::fprintf(stderr, "%08x ", dword_at(got, i));
    std::fprintf(stderr, "\n  want ");
    for (size_t i = 0; i < count; ++i) std::fprintf(stderr, "%08x ", want[i]);
    std::fprintf(stderr, "\n");
    ++failures;
}
} // namespace

int main() {
    // ---- packet geometry (kernel field widths) ----
    check(s::kCopyLinearBytes == 28, "copy-linear packet is 7 dwords / 28 bytes");
    check(s::kFenceBytes == 16, "fence packet is 4 dwords / 16 bytes");
    check(s::kMaxCopyBytes == 1024u, "copy-linear count is a 10-bit bytes-1 field: 1024 bytes per packet");
    check(s::kMaxTransferBytes == 0x400000u, "gfx906 copy_max_bytes is 0x400000 (4 MiB)");

    // ---- COPY_LINEAR, 16 bytes: 0x1234567800000010 -> 0xffff000000002000 ----
    {
        uint8_t pkt[28];
        std::memset(pkt, 0xAA, sizeof pkt);
        check(s::encode_copy_linear(pkt, 16, 0xffff000000002000ULL, 0x1234567800000010ULL), "copy encode");
        const uint32_t want[7] = {
            0x040F0100u, // dw0: sub_op 0, op 01 (SDMA_OP_COPY), count 15, one_bit 1
            0x00000000u, // dw1: parameter 0 / cache policy 0
            0x0000000Fu, // dw2: bytes - 1
            0x00000010u, // dw3: src addr lo
            0x12345678u, // dw4: src addr hi
            0x00002000u, // dw5: dst addr lo
            0xFFFF0000u, // dw6: dst addr hi
        };
        expect_dwords(pkt, want, 7, "copy-linear 16 bytes matches the kernel packet");
    }
    // ---- COPY_LINEAR, 4 bytes (minimum) and 1024 bytes (maximum) ----
    {
        uint8_t pkt[28];
        check(s::encode_copy_linear(pkt, 4, 0x100, 0x200), "4-byte copy encodes");
        const uint32_t want4[3] = {0x04030100u, 0x00000000u, 0x00000003u};
        expect_dwords(pkt, want4, 3, "4-byte copy: count field 3");
        check(s::encode_copy_linear(pkt, s::kMaxCopyBytes, 0x4000, 0x8000), "1024-byte copy encodes");
        const uint32_t want1k[4] = {0x07FF0100u, 0x00000000u, 0x000003FFu, 0x00008000u};
        expect_dwords(pkt, want1k, 4, "1024-byte copy: count 0x3FF");
    }
    // ---- copy refusals ----
    {
        uint8_t pkt[28];
        check(!s::encode_copy_linear(nullptr, 16, 0x100, 0x200), "null out refused");
        check(!s::encode_copy_linear(pkt, 0, 0x100, 0x200), "0 bytes refused");
        check(!s::encode_copy_linear(pkt, 3, 0x100, 0x200), "3 bytes refused");
        check(!s::encode_copy_linear(pkt, 6, 0x104, 0x208), "6 bytes refused (not a dword multiple)");
        check(!s::encode_copy_linear(pkt, 16, 0x102, 0x200), "unaligned dst refused");
        check(!s::encode_copy_linear(pkt, 16, 0x100, 0x201), "unaligned src refused");
        check(!s::encode_copy_linear(pkt, 1028, 0x100, 0x200), "1028 bytes refused (over one packet)");
    }
    // ---- FENCE at 0x00007f0000400004 with data 7 ----
    {
        uint8_t pkt[16];
        std::memset(pkt, 0xAA, sizeof pkt);
        check(s::encode_fence(pkt, 0x00007f0000400004ULL, 7), "fence encode");
        const uint32_t want[4] = {
            0x00000100u, // dw0: HEADER(OP(SDMA_OP_FENCE)) - op 4 lands in the 2-bit field as 0
            0x00400004u, // dw1: address lo
            0x00007F00u, // dw2: address hi
            0x00000007u, // dw3: data
        };
        expect_dwords(pkt, want, 4, "fence packet matches the kernel packet");
        check(!s::encode_fence(pkt, 0x102, 1), "unaligned fence address refused");
        check(!s::encode_fence(nullptr, 0x4, 1), "null fence refused");
    }

    // ---- chunking: 0, 4, 1024, 4 MiB, 4 MiB + 4, 9 MiB ----
    {
        static s::Piece pieces[4096 + 8];
        size_t n = 0;
        uint32_t total = 0;
        check(!s::plan_copy(0x1000, 0x2000, 0, 1024, 0, pieces, 16, n, total), "0 bytes: no plan");
        check(n == 0 && total == 0, "0 bytes leaves the plan empty");
        check(s::plan_copy(0x1000, 0x2000, 4, 1024, 0, pieces, 16, n, total) && n == 1 && pieces[0].bytes == 4,
              "4 bytes: one packet");
        check(total == 28 + 16, "4 bytes: one packet plus the fence");
        check(s::plan_copy(0x1000, 0x2000, 1024, 1024, 0, pieces, 16, n, total) && n == 1 && pieces[0].bytes == 1024,
              "1024 bytes: one full packet");
        check(s::plan_copy(0x1000, 0x2000, 4 * MiB, 1024, 0, pieces, 4104, n, total), "4 MiB: plan");
        check(n == 4096, "4 MiB: 4096 packets of 1024 bytes");
        check(total == 4096u * 28u + 16u, "4 MiB: 4096 packets plus the fence");
        check(pieces[4095].dst_va == 0x1000 + 4 * MiB - 1024, "4 MiB: last packet dst");
        check(pieces[4095].src_va == 0x2000 + 4 * MiB - 1024, "4 MiB: last packet src");
        check(pieces[4095].ring_off == 4095u * 28u, "4 MiB: last packet ring offset");
        check(!s::plan_copy(0x1000, 0x2000, 4 * MiB + 4, 1024, 0, pieces, 4104, n, total),
              "4 MiB + 4 exceeds copy_max_bytes and is refused");
        check(!s::plan_copy(0x1000, 0x2000, 9 * MiB, 1024, 0, pieces, 4104, n, total),
              "9 MiB refused in one call (the runtime splits it into copy_max_bytes calls)");
        check(s::plan_copy(0x1000 + 4 * MiB, 0x2000 + 4 * MiB, 4 * MiB, 1024, 0, pieces, 4104, n, total) && n == 4096,
              "9 MiB middle 4 MiB slice plans");
        // Uneven tail and an unaligned ring start.
        check(s::plan_copy(0x8000, 0x9000, 1024 + 12, 1024, 20, pieces, 16, n, total), "1024 + 12 from ring offset 20");
        check(n == 2 && pieces[0].ring_off == 28 && pieces[1].bytes == 12, "ring start padded to 28, 12-byte tail");
        check(total == 2u * 28u + 16u, "pad + two packets + fence");
        check(!s::plan_copy(0x1000, 0x2000, 64, 1024, 0, nullptr, 0, n, total), "no capacity refused");
        check(!s::plan_copy(0x1002, 0x2000, 64, 1024, 0, pieces, 16, n, total), "unaligned src refused");
        check(!s::plan_copy(0x1000, 0x2000, 66, 1024, 0, pieces, 16, n, total),
              "66 bytes (not a dword multiple) refused");
    }

    // ---- ring arithmetic ----
    {
        check(s::ring_wrap(0, 65536) == 0, "wrap 0");
        check(s::ring_wrap(65536, 65536) == 0, "wrap exactly one ring");
        check(s::ring_wrap(70002, 65536) == 4466, "wrap past one ring");
        check(s::ring_wrap(1234, 0) == 0, "wrap with a zero ring");
        check(s::ring_free(0, 0, 65536) == 65536, "empty ring entirely free");
        check(s::ring_free(4096, 0, 65536) == 61440, "4096 used");
        check(s::ring_free(1024, 65000, 65536) == 63976, "wrap: 65536 - (65536 - 65000) - 1024");
        check(s::ring_free(1024, 512, 65536) == 65024, "wptr ahead of rptr by 512");
        check(s::ring_pow2(65536) == 65536 && s::ring_pow2(100000) == 65536, "ring size is a power of two");
        check(s::doorbell_for(4096, 65536) == 4096, "doorbell is the wrapped cursor");
        check(s::doorbell_for(65536 + 32, 65536) == 32, "doorbell wraps with the ring");
        for (uint32_t ring = 4096; ring <= 65536; ring <<= 1)
            for (uint64_t c = 0; c < 3 * uint64_t(ring); c += s::kCopyLinearBytes)
                check(s::doorbell_for(c, ring) % 4 == 0, "doorbell of a dword-aligned cursor stays dword aligned");
        // Ring-end placement: a packet-aligned start is kept, an unaligned one pads to the next 28-byte boundary.
        check(s::first_packet_offset(28 * 100) == 28 * 100, "packet-aligned start is unchanged");
        check(s::first_packet_offset(0) == 0 && s::first_packet_offset(1) == 28, "start padding to 28");
        check(s::first_packet_offset(65508) == 65520, "start near the ring end pads to the next boundary");
        s::Piece p[2];
        size_t n = 0;
        uint32_t total = 0;
        check(s::plan_copy(64, 64, 8, 1024, 65508, p, 2, n, total), "plan near the ring end");
        check(n == 1 && p[0].ring_off == 65520 && total == 28 + 16, "plan padding near the ring end");
    }
    // ---- fence sequence ----
    check(s::fence_value(0) == 0, "fence value 0 means not done");
    check(s::fence_value(42) == 42 && s::fence_next(41) == 42, "fence sequence advances");
    check(s::fence_value(0xFFFFFFFFull + 2) == 1u, "fence wraps through 32 bits");

    if (failures) {
        std::fprintf(stderr, "test_sdma_packets: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_sdma_packets: PASS\n");
    return 0;
}
