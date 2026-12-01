// SPDX-License-Identifier: AGPL-3.0-only
// Internals shared by the pipeline-parallel link backends: little-endian byte helpers, the
// registration record, the contract Copy validation and socket progress helpers. Header-only
// (inline) so every backend compiles the same rules instead of re-deriving them.
#pragma once

#include "core/transport/tcp_transport.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <string>
#include <vector>

namespace vegajet::transport::pp::detail {

inline bool dtype_valid(DType d) {
    return static_cast<uint32_t>(d) <= static_cast<uint32_t>(DType::U32);
}

inline void put16(uint8_t* p, uint16_t v) {
    p[0] = static_cast<uint8_t>(v & 0xffu);
    p[1] = static_cast<uint8_t>((v >> 8) & 0xffu);
}
inline void put32(uint8_t* p, uint32_t v) {
    for (int i = 0; i < 4; ++i)
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}
inline void put64(uint8_t* p, uint64_t v) {
    for (int i = 0; i < 8; ++i)
        p[i] = static_cast<uint8_t>((v >> (8 * i)) & 0xffu);
}
inline uint16_t rd16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0] | (p[1] << 8));
}
inline uint32_t rd32(const uint8_t* p) {
    uint32_t v = 0;
    for (int i = 3; i >= 0; --i)
        v = (v << 8) | p[i];
    return v;
}
inline uint64_t rd64(const uint8_t* p) {
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i)
        v = (v << 8) | p[i];
    return v;
}
inline void push32(std::vector<uint8_t>& b, uint32_t v) {
    const size_t at = b.size();
    b.resize(at + 4);
    put32(b.data() + at, v);
}
inline void push64(std::vector<uint8_t>& b, uint64_t v) {
    const size_t at = b.size();
    b.resize(at + 8);
    put64(b.data() + at, v);
}
inline uint32_t crc_extend(uint32_t crc, const uint8_t* p, size_t n) {
    static const std::array<uint32_t, 256> table = [] {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k)
                c = (c & 1u) ? (c >> 1) ^ 0x82F63B78u : (c >> 1);
            t[i] = c;
        }
        return t;
    }();
    crc = ~crc;
    for (size_t i = 0; i < n; ++i)
        crc = table[(crc ^ p[i]) & 0xffu] ^ (crc >> 8);
    return ~crc;
}

struct Reg {
    void* ptr = nullptr;
    uint64_t bytes = 0;
    DType dtype = DType::U8;
};

// Unique issuer per instance; zero is invalid, so tickets from another instance never match.
inline uint64_t next_issuer() {
    static std::atomic<uint64_t> counter{0};
    return ++counter;
}

inline std::string errno_text(const char* what) {
    return std::string(what) + ": " + std::strerror(errno);
}

// Contract Copy validation shared by every link implementation: dtype equality, host buffers,
// registered handles, extent overflow and same-buffer overlap. `remote` selects the destination
// table (this endpoint's registrations or the peer's).
struct CopyPlan {
    const Reg* src = nullptr;
    const Reg* dst = nullptr;
};

inline status::Error check_copy(const Copy& c, bool remote, const std::map<uint64_t, Reg>& local,
                                const std::map<uint64_t, Reg>& peer, CopyPlan& out) {
    using status::ErrorCode;
    if (c.bytes == 0) return {ErrorCode::InvalidInput, "zero-byte copy"};
    if (c.source.dtype != c.destination.dtype) return {ErrorCode::InvalidInput, "source/destination dtype mismatch"};
    if (c.kind != CopyKind::H2H && c.kind != CopyKind::Peer)
        return {ErrorCode::Unsupported, "host buffers only: H2H or Peer"};
    if (c.source.device_index != host_device || c.destination.device_index != host_device)
        return {ErrorCode::Unsupported, "host buffers only"};
    if (c.source.address_kind != AddressKind::RegisteredHandle ||
        c.destination.address_kind != AddressKind::RegisteredHandle)
        return {ErrorCode::InvalidInput, "registered handles only"};
    const auto src = local.find(c.source.address);
    if (src == local.end()) return {ErrorCode::InvalidInput, "source handle is not registered"};
    if (c.source_offset_bytes > src->second.bytes || c.bytes > src->second.bytes - c.source_offset_bytes)
        return {ErrorCode::InvalidInput, "source range exceeds the registration"};
    if (src->second.dtype != c.source.dtype) return {ErrorCode::InvalidInput, "source registration dtype mismatch"};
    const auto& table = remote ? peer : local;
    const auto dst = table.find(c.destination.address);
    if (dst == table.end())
        return {ErrorCode::InvalidInput,
                remote ? "destination handle is not registered on the peer" : "destination handle is not registered"};
    if (c.destination_offset_bytes > dst->second.bytes || c.bytes > dst->second.bytes - c.destination_offset_bytes)
        return {ErrorCode::InvalidInput, "destination range exceeds the registration"};
    if (dst->second.dtype != c.destination.dtype)
        return {ErrorCode::InvalidInput, "destination registration dtype mismatch"};
    if (!remote && c.source.address == c.destination.address) {
        const uint64_t s0 = c.source_offset_bytes, s1 = s0 + c.bytes;
        const uint64_t d0 = c.destination_offset_bytes, d1 = d0 + c.bytes;
        if (s0 < d1 && d0 < s1) return {ErrorCode::InvalidInput, "overlapping copy ranges"};
    }
    out.src = &src->second;
    out.dst = &dst->second;
    return {};
}

inline int set_nonblocking(int fd) {
    const int flags = ::fcntl(fd, F_GETFL, 0);
    if (flags < 0) return -1;
    return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK);
}

// One-way deadline in nanoseconds from now, clamped to [0, idle_ns].
inline int64_t ns_until(Clock::time_point at, Clock::time_point now, int64_t idle_ns) {
    if (at == Clock::time_point::max()) return idle_ns;
    const int64_t d = std::chrono::duration_cast<std::chrono::nanoseconds>(at - now).count();
    return std::max<int64_t>(0, std::min(d, idle_ns));
}

} // namespace vegajet::transport::pp::detail
