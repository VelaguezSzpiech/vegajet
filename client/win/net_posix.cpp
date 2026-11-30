// SPDX-License-Identifier: AGPL-3.0-only
// POSIX implementation of client/win/net.hpp: BSD sockets, no dependencies.
#include "net.hpp"

#include <netdb.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>

namespace vegajet::remote::net {

namespace {

void set_err(std::string* err, const std::string& message) {
    if (err) *err = message;
}

}  // namespace

bool startup(std::string*) { return true; }

void cleanup() {}

socket_t connect_tcp(const std::string& host, std::uint16_t port, int timeout_ms, std::string* err) {
    addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    addrinfo* res = nullptr;
    const std::string service = std::to_string(port);
    const int rc = ::getaddrinfo(host.c_str(), service.c_str(), &hints, &res);
    if (rc != 0) {
        set_err(err, "cannot resolve " + host + ": " + gai_strerror(rc));
        return kInvalidSocket;
    }
    int fd = -1;
    int saved = 0;
    for (addrinfo* a = res; a; a = a->ai_next) {
        const int s = ::socket(a->ai_family, a->ai_socktype, a->ai_protocol);
        if (s < 0) {
            saved = errno;
            continue;
        }
        timeval tv{};
        tv.tv_sec = timeout_ms / 1000;
        tv.tv_usec = static_cast<suseconds_t>((timeout_ms % 1000) * 1000);
        ::setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        ::setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
        if (::connect(s, a->ai_addr, a->ai_addrlen) == 0) {
            fd = s;
            break;
        }
        saved = errno;
        ::close(s);
    }
    ::freeaddrinfo(res);
    if (fd < 0) set_err(err, "cannot connect to " + host + ":" + service + ": " + std::strerror(saved ? saved : ECONNREFUSED));
    return fd;
}

int send_all(socket_t fd, const char* data, std::size_t n, std::string* err) {
    std::size_t off = 0;
    while (off < n) {
        const std::size_t room = std::min<std::size_t>(n - off, 1u << 20);
#ifdef MSG_NOSIGNAL
        const ssize_t sent = ::send(static_cast<int>(fd), data + off, room, MSG_NOSIGNAL);
#else
        const ssize_t sent = ::send(static_cast<int>(fd), data + off, room, 0);
#endif
        if (sent > 0) {
            off += static_cast<std::size_t>(sent);
            continue;
        }
        if (sent < 0 && errno == EINTR) continue;
        set_err(err, std::string("send failed: ") + std::strerror(errno));
        return -1;
    }
    return 0;
}

int recv_some(socket_t fd, char* buf, std::size_t n, std::string* err) {
    for (;;) {
        const ssize_t got = ::recv(static_cast<int>(fd), buf, n, 0);
        if (got > 0) return static_cast<int>(got);
        if (got == 0) return 0;
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) set_err(err, "timed out waiting for the server");
        else set_err(err, std::string("recv failed: ") + std::strerror(errno));
        return -1;
    }
}

void close_socket(socket_t fd) {
    if (fd != kInvalidSocket) ::close(static_cast<int>(fd));
}

}  // namespace vegajet::remote::net
