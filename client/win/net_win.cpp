// SPDX-License-Identifier: AGPL-3.0-only
// Winsock2 implementation of client/win/net.hpp. Same protocol code as Linux; only these calls differ.
#include "net.hpp"

#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <algorithm>
#include <string>

namespace vegajet::remote::net {

namespace {

void set_err(std::string* err, const std::string& message) {
    if (err) *err = message;
}

std::string win_error(int code) {
    char* buffer = nullptr;
    const DWORD n = ::FormatMessageA(FORMAT_MESSAGE_ALLOCATE_BUFFER | FORMAT_MESSAGE_FROM_SYSTEM |
                                         FORMAT_MESSAGE_IGNORE_INSERTS,
                                     nullptr, static_cast<DWORD>(code), 0,
                                     reinterpret_cast<char*>(&buffer), 0, nullptr);
    std::string text = (n && buffer) ? std::string(buffer, n) : "winsock error " + std::to_string(code);
    if (buffer) ::LocalFree(buffer);
    while (!text.empty() && (text.back() == '\r' || text.back() == '\n' || text.back() == ' ')) text.pop_back();
    return text;
}

}  // namespace

bool startup(std::string* err) {
    WSADATA data{};
    const int rc = ::WSAStartup(MAKEWORD(2, 2), &data);
    if (rc != 0) {
        set_err(err, "WSAStartup failed: " + win_error(rc));
        return false;
    }
    return true;
}

void cleanup() { ::WSACleanup(); }

socket_t connect_tcp(const std::string& host, std::uint16_t port, int timeout_ms, std::string* err) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_protocol = IPPROTO_TCP;
    addrinfo* res = nullptr;
    const std::string service = std::to_string(port);
    const int rc = ::getaddrinfo(host.c_str(), service.c_str(), &hints, &res);
    if (rc != 0) {
        set_err(err, "cannot resolve " + host + ": " + win_error(rc));
        return kInvalidSocket;
    }
    socket_t fd = kInvalidSocket;
    int saved = 0;
    for (addrinfo* a = res; a; a = a->ai_next) {
        const SOCKET s = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (s == INVALID_SOCKET) {
            saved = ::WSAGetLastError();
            continue;
        }
        const DWORD tv = static_cast<DWORD>(timeout_ms > 0 ? timeout_ms : 1);
        ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
        ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&tv), sizeof tv);
        if (::connect(s, a->ai_addr, static_cast<int>(a->ai_addrlen)) == 0) {
            fd = static_cast<socket_t>(s);
            break;
        }
        saved = ::WSAGetLastError();
        ::closesocket(s);
    }
    ::freeaddrinfo(res);
    if (fd == kInvalidSocket) {
        set_err(err, "cannot connect to " + host + ":" + service + ": " + win_error(saved ? saved : WSAECONNREFUSED));
    }
    return fd;
}

int send_all(socket_t fd, const char* data, std::size_t n, std::string* err) {
    std::size_t off = 0;
    while (off < n) {
        const std::size_t room = std::min<std::size_t>(n - off, 1u << 20);
        const int sent = ::send(static_cast<SOCKET>(fd), data + off, static_cast<int>(room), 0);
        if (sent > 0) {
            off += static_cast<std::size_t>(sent);
            continue;
        }
        set_err(err, "send failed: " + win_error(::WSAGetLastError()));
        return -1;
    }
    return 0;
}

int recv_some(socket_t fd, char* buf, std::size_t n, std::string* err) {
    const int got = ::recv(static_cast<SOCKET>(fd), buf, static_cast<int>(std::min<std::size_t>(n, 1u << 20)), 0);
    if (got > 0) return got;
    if (got == 0) return 0;
    const int code = ::WSAGetLastError();
    if (code == WSAETIMEDOUT) set_err(err, "timed out waiting for the server");
    else set_err(err, "recv failed: " + win_error(code));
    return -1;
}

void close_socket(socket_t fd) {
    if (fd != kInvalidSocket) ::closesocket(static_cast<SOCKET>(fd));
}

}  // namespace vegajet::remote::net
