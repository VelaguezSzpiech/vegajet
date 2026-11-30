// SPDX-License-Identifier: AGPL-3.0-only
// Socket interface shared by the POSIX and Winsock builds of the remote-node client.
// Only connect/send/recv/close live behind this header; HTTP framing and SSE parsing in http.cpp are
// platform independent, so the protocol code is exercised on Linux by the CPU tests and never has a
// second implementation to drift.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace vegajet::remote::net {

// Winsock SOCKET is a pointer-sized unsigned handle and INVALID_SOCKET is all ones, which is -1 as intptr_t,
// the same value a POSIX failure returns. One handle type therefore covers both platforms.
using socket_t = std::intptr_t;
inline constexpr socket_t kInvalidSocket = -1;

// WSAStartup on Windows; a no-op returning true on POSIX. Call once before any other function.
bool startup(std::string* err);
void cleanup();  // WSACleanup on Windows; no-op on POSIX.

// Blocking connect, with the timeout applied to both send and receive on the resulting socket.
// Returns kInvalidSocket and sets *err on failure.
socket_t connect_tcp(const std::string& host, std::uint16_t port, int timeout_ms, std::string* err);

// 0 on success, -1 with *err set on failure (a closed peer included).
int send_all(socket_t fd, const char* data, std::size_t n, std::string* err);

// >0 bytes read, 0 on orderly shutdown by the peer, -1 with *err set on error or timeout.
int recv_some(socket_t fd, char* buf, std::size_t n, std::string* err);

void close_socket(socket_t fd);

}  // namespace vegajet::remote::net
