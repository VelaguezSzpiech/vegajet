// SPDX-License-Identifier: AGPL-3.0-only
// Requests that arrive line by line on a file descriptor (--serve). A bad line gets an answer and never ends the engine.
#pragma once
#include <poll.h>
#include <unistd.h>

#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "tools/m5n/m5n_request.hpp"

namespace vegajet::m5n {

class LineSource {
public:
    // One immutable token prefix per input pipe, keyed by its original
    // request ID. This is separate from the model's per-lane state.
    std::vector<int> wire_prefix;
    std::string wire_id;
    explicit LineSource(int fd, size_t limit = size_t(8) << 20) : fd_(fd), limit_(limit) {}
    // A whole line, or the end of the input, is there: next() would not wait.
    bool pending() {
        while (!ended_ && !has_line() && readable(0)) pull();
        return ended_ || has_line();
    }
    // The next line. False: none yet (block = false) or the input has ended. `idle` runs whenever the wait is interrupted or lasts.
    bool next(std::string& line, bool block, const std::function<void()>& idle) {
        while (!has_line() && !ended_) {
            if (!readable(block ? 200 : 0)) {
                if (!block) return false;
                idle();
                continue;
            }
            pull();
        }
        const size_t e = buf_.find('\n');
        if (e == std::string::npos) {  // the end of the input may come without a newline
            if (buf_.empty()) return false;
            line.swap(buf_), buf_.clear();
        } else line = buf_.substr(0, e), buf_.erase(0, e + 1);
        return true;
    }
    bool ended() const { return ended_ && buf_.empty(); }

private:
    bool has_line() const { return buf_.find('\n') != std::string::npos; }
    bool readable(int ms) const {
        pollfd p{fd_, POLLIN, 0};
        return poll(&p, 1, ms) > 0;
    }
    void pull() {
        char b[65536];
        const ssize_t n = read(fd_, b, sizeof b);
        if (n > 0) add(b, size_t(n));
        if (n == 0 || (n < 0 && errno != EINTR && errno != EAGAIN)) ended_ = true;
    }
    // Only called while no whole line waits. The rest of a line above the limit is dropped; "?" takes its place.
    void add(const char* b, size_t n) {
        if (dropping_) {
            const char* e = static_cast<const char*>(std::memchr(b, '\n', n));
            if (!e) return;
            dropping_ = false;
            n -= size_t(e - b), b = e;
        }
        buf_.append(b, n);
        if (!has_line() && buf_.size() > limit_) buf_ = "?", dropping_ = true;
    }
    int fd_;
    size_t limit_;
    bool dropping_ = false;
    std::string buf_;
    bool ended_ = false;
};

struct ServeRequest { std::string id; std::vector<int> ids; int max_new = 0; bool cache = true; std::string base; };

// Reads {"id": .., "ids": [..], "max_new": N, "cache": 0|1}. Returns what is wrong with it, or "".
// `id` is filled as soon as it is known, so that the answer can name the request.
inline std::string parse_serve(const std::string& line, int vocab, size_t room, ServeRequest& q) {
    const auto number = [](const std::string& s, size_t& i, long& v) {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
        const size_t b = i;
        while (i < s.size() && s[i] >= '0' && s[i] <= '9') ++i;
        if (i == b || i - b > 9) return false;
        v = std::strtol(s.substr(b, i - b).c_str(), nullptr, 10);
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t')) ++i;
        return true;
    };
    q = {};
    q.id = "null";
    Fields kv;
    if (!parse_request(line, kv)) return "not a flat JSON object";
    if (kv.count("id")) {
        const std::string& v = kv["id"];
        size_t i = 0;
        long n;
        const bool plain = v[0] == '"' ? v.find('\\') == std::string::npos : number(v, i, n) && i == v.size() && (v[0] != '0' || v.size() == 1);
        if (!plain) return "id must be a whole number or a string without escapes";
        q.id = v;
    } else return "id is missing";
    for (const auto& [k, v] : kv)
        if (k != "id" && k != "ids" && k != "max_new" && k != "cache" && k != "base") return "unknown key " + k;
    if (!kv.count("ids") || !kv.count("max_new")) return "ids or max_new is missing";
    const std::string& s = kv["ids"];
    if (s.size() < 2 || s.front() != '[' || s.back() != ']') return "ids must be a list";
    for (size_t i = 1;;) {
        long v;
        if (!number(s, i, v) || v >= vocab) return "ids must be a list of token numbers below " + std::to_string(vocab);
        q.ids.push_back(int(v));
        if (i == s.size() - 1) break;
        if (s[i++] != ',') return "ids must be a list of token numbers";
    }
    size_t i = 0;
    long n;
    if (!number(kv["max_new"], i, n) || i != kv["max_new"].size() || n < 1) return "max_new must be a whole number from 1";
    if (q.ids.size() + size_t(n) > room) return "needs more than the " + std::to_string(room) + " positions of a chat";
    q.max_new = int(n);
    if (kv.count("base")) {
        const auto& base=kv["base"];
        size_t at=0;
        if(!number(base,at,n)||at!=base.size()||n<1)return "invalid prefix ID";
        q.base=base;
    }
    if (kv.count("cache")) {
        if (kv["cache"] != "0" && kv["cache"] != "1") return "cache must be 0 or 1";
        q.cache = kv["cache"] == "1";
    }
    return "";
}

}  // namespace vegajet::m5n
