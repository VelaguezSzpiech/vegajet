// SPDX-License-Identifier: AGPL-3.0-only
// Requests of the chat server (tools/hy41_serve.py) for the running engine, over two pipes, one line each. One text at a time.
//   in   GEN ID NEW_TOKENS LIMIT STOP,STOP.. N T1 .. TN     write at most NEW_TOKENS; LIMIT: drafts, 0 = off
//        STOP ID                                     give up this request
//   out  READY CONTEXT | READ ID DONE OF MS | START ID REUSED READ_MS | TOK ID T.. | END ID stop|length|cancelled ROWS OFFERED TAKEN DECODE_MS
// What the caches hold after a request stays: the next one goes on from the longest common beginning. Sparse layers keep every row; the ring of a window layer holds 1024 rows and a
// step reads 512 back, so a step back of up to kBack rows is always right. For longer steps back (thoughts that the next prompt no longer has) the rings are kept as they were at the end
// of the prompt (Snap). Reading goes on at a multiple of 4, where a pool of the index starts and nothing older of the ring of raw index rows is read.
#pragma once
#include "tools/m5n/m5n_heat.hpp"
#include "core/hy41_layout.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <sys/stat.h>
#include <time.h>
#include <string>
#include <unistd.h>
#include <vector>
namespace vegajet::hy41 {
class Serve {
public:
    static constexpr uint32_t kBack = 500u;
    struct Request { std::string id; uint32_t gen = 0; bool drafts = true; std::vector<uint32_t> tokens, stop; std::string session; bool ram = false, fresh = false; };
    std::string active_session;
    void begin(const Request& r) {
        if (r.fresh || r.session != active_session) { held.clear(); snap = 0; }
        active_session = r.session;
    }
    enum class Keep { nothing, live, snap };
    std::vector<uint32_t> held;                 // tokens whose rows the caches hold
    uint32_t snap = 0;                          // rows at the time of the snapshot, of the same text as held; 0: none
    bool on() const { return in_ >= 0; }
    bool open(const std::string& fds) { return std::sscanf(fds.c_str(), "%d:%d", &in_, &out_) == 2 && in_ > 2 && out_ > 2; }
    // Rows that a text of these tokens may keep, and from where the window rings come.
    static uint32_t reuse(const std::vector<uint32_t>& tokens, const std::vector<uint32_t>& held, uint32_t snap, Keep& how) {
        const uint32_t most = tokens.empty() ? 0u : uint32_t(std::min(tokens.size() - 1u, held.size())), end = uint32_t(held.size()); uint32_t n = 0;
        while (n < most && tokens[n] == held[n]) ++n;
        n &= ~3u; how = Keep::nothing; if (!n) return 0;
        const auto whole = [](uint32_t rows, uint32_t at) { return rows + 4u <= kWindowRing || at + kBack >= rows; };      // + 4: rows of drafts that did not hold
        if (whole(end, n)) return how = Keep::live, n;
        const uint32_t s = std::min(n, snap & ~3u); if (s && whole(snap, s)) return how = Keep::snap, s;
        return 0;
    }
    template <class Stop> bool next(Request& r, uint32_t context, const Stop& stopping) {      // waits; false: the server is gone or the engine shall end
        for (;;) {
            for (std::string l; line(l);) { if (parse(l, r, context)) return cancelled_ = false, now_ = r.id, true; if (l.rfind("GEN ", 0) == 0) say("END " + word(l, 1) + " error 0 0 0 0"); }
            if (stopping() || gone_) return false;
            pump(200);
        }
    }
    bool cancelled() { pump(0); for (size_t i; (i = in_buf_.find('\n')) != std::string::npos && in_buf_.rfind("STOP ", 0) == 0;) { if (in_buf_.substr(5, i - 5) == now_) cancelled_ = true; in_buf_.erase(0, i + 1); } return cancelled_ || gone_; }
    void say(const std::string& l) { const std::string s = l + "\n"; for (size_t at = 0; at < s.size();) { const ssize_t n = ::write(out_, s.data() + at, s.size() - at); if (n <= 0) { if (n < 0 && errno == EINTR) continue; gone_ = true; return; } at += size_t(n); } }
    // HY41_HEAT=FILE: "MEMORY JUNCTION" in degrees, kept fresh by the guard. Pauses belong between two passes, on idle cards.
    static bool heat(int& m, int& j) {
        const char* f = std::getenv("HY41_HEAT");
        if (!f) return false;
        // A broken publisher (including a FIFO) must never block the guard.
        const int fd = ::open(f, O_RDONLY | O_NONBLOCK | O_CLOEXEC | O_NOFOLLOW);
        if (fd < 0) return false;
        struct stat st {};
        struct timespec now {};
        char buf[64];
        ssize_t size = -1;
        if (::fstat(fd, &st) == 0 && S_ISREG(st.st_mode) && st.st_size > 0 &&
            st.st_size < static_cast<off_t>(sizeof buf) && ::clock_gettime(CLOCK_REALTIME, &now) == 0) {
            const double age = double(now.tv_sec - st.st_mtim.tv_sec) +
                               double(now.tv_nsec - st.st_mtim.tv_nsec) / 1e9;
            if (age >= 0.0 && age <= 2.0) size = ::read(fd, buf, sizeof buf);
        }
        ::close(fd);
        if (size <= 0 || size != st.st_size) return false;

        const char* at = buf;
        const char* const end = buf + size;
        auto space = [&] { while (at != end && std::isspace(static_cast<unsigned char>(*at))) ++at; };
        auto number = [&](int& v) {
            if (at == end || *at < '0' || *at > '9') return false;
            const auto [next, ec] = std::from_chars(at, end, v);
            if (ec != std::errc{} || next - at > 3 || v <= 0) return false;
            at = next;
            return true;
        };
        int mem, junction;
        space();
        if (!number(mem) || at == end || !std::isspace(static_cast<unsigned char>(*at))) return false;
        space();
        if (!number(junction)) return false;
        space();
        if (at != end) return false;
        m = mem;
        j = junction;
        return true;
    }
    // guarded.py stops the installed service at 90 C junction and 72 C HBM.
    static bool hot(bool pausing) {
        static const auto lim = m5n::HeatGuard::policy();
        int m, j;
        if (!heat(m, j)) return std::getenv("HY41_HEAT") != nullptr;
        return pausing ? m > lim.hbm_ok || j > lim.junction_ok
                       : m >= lim.hbm || j >= lim.junction;
    }
    // Switch of the weight order: memory at full speed. Starts at 62 C at most, later pieces wait above 66 C; from 58 C on a break of 20 ms a degree between the pieces.
    static bool warm(bool first) { int m, j; return heat(m, j) ? m > (first ? 62 : 66) : std::getenv("HY41_HEAT") != nullptr; }
    static int switch_ms() { int m, j; return heat(m, j) ? 20 * std::max(0, m - 58) : 0; }
    // Reading: break a batch in ms, handed out between its parts. A regulator on the PEAK of the last five looks (one every 0.2 s): a single look often falls into a break and
    // shows 12 C less. Above 75 C (memory 68) the break grows by 4 ms a degree and look, below it shrinks by 1; a fresh reading over 76 adds 40 ms a degree at once.
    // Tuned on a thermal model (prod/study/brake_sim.py) after a rule without memory had let the chip reach 81 C.
    struct Brake {
        double up = 4, down = 1, most = 900, kick = 40; int chip = 75, memory = 68; double rest = 0;      // rest: seconds after which a pause on cool cards has taken 63 % of the break away, 0: a pause changes nothing
        double ms = 0, last = -1e9; int n = 0, seen[5] = {};
        double step(double t, int m, int j) {
            const int hot = std::max(j - chip, m - memory);
            if (t - last > 3.) { n = 0; if (rest > 0 && hot <= -6) ms *= std::exp(-(t - last) / rest); }                            // a new reading: older looks count no more, the break stays
            if (t - last >= .2) { last = t; seen[n++ % 5] = hot; int top = seen[0]; for (int i = 1; i < std::min(n, 5); ++i) top = std::max(top, seen[i]); ms = std::clamp(ms + (top > 0 ? up : down) * top, 0., most); }
            return ms + kick * std::max(0, hot - 1);
        }
    };
    static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    static double brake_ms() { static Brake b; int m, j; return heat(m, j) ? b.step(now_s(), m, j) : (std::getenv("HY41_HEAT") ? b.most : 0.); }
    // Writing: the same regulator, a break after every round (7 to 15 ms of work). The rule without memory let the chip go from 75 to 81 C within 0.2 s on hot cards (2026-12-27).
    static int ease_us() { static Brake b{.up = .2, .down = .1, .most = 15, .kick = 2, .chip = 76, .memory = 69, .rest = 20}; int m, j; return heat(m, j) ? int(1e3 * b.step(now_s(), m, j)) : (std::getenv("HY41_HEAT") ? int(1e3 * b.most) : 0); }
private:
    int in_ = -1, out_ = -1; std::string in_buf_, now_; bool gone_ = false, cancelled_ = false;
    static std::string word(const std::string& l, int k) { size_t a = 0; while (k--) { a = l.find(' ', a); if (a == std::string::npos) return "?"; ++a; } return l.substr(a, l.find(' ', a) - a); }
    void pump(int ms) { pollfd p{in_, POLLIN, 0}; while (!gone_ && ::poll(&p, 1, ms) > 0) { char b[65536]; const ssize_t n = ::read(in_, b, sizeof b); if (n > 0) in_buf_.append(b, size_t(n)); else if (n == 0 || errno != EINTR) gone_ = true; ms = 0; } }
    bool line(std::string& l) { const size_t i = in_buf_.find('\n'); if (i == std::string::npos) return false; l = in_buf_.substr(0, i); in_buf_.erase(0, i + 1); return true; }
    static bool parse(const std::string& l, Request& r, uint32_t context) {
        if (l.rfind("GEN ", 0)) return false; r = {}; r.id = word(l, 1); const char* p = l.c_str() + 4 + r.id.size(); char* e;
        r.gen = uint32_t(std::strtoul(p, &e, 10)); r.drafts = std::strtoul(e, &e, 10) != 0; do r.stop.push_back(uint32_t(std::strtoul(e + (*e == ','), &e, 10))); while (*e == ',');
        const size_t n = std::strtoul(e, &e, 10); if (!n || n >= context || !r.gen) return false; r.tokens.reserve(n + std::min(r.gen, context));
        for (size_t i = 0; i < n; ++i) { char* f; r.tokens.push_back(uint32_t(std::strtoul(e, &f, 10))); if (f == e || r.tokens.back() >= kVocab) return false; e = f; }
        // Optional cache directive after the last token. The legacy wire form is unchanged.
        if (*e) {
            const std::string policy(e);
            if (policy == " off") { r.fresh = true; r.session = "!"; }
            else {
                r.ram = policy.rfind(" ram:", 0) == 0;
                if (!r.ram && policy.rfind(" live:", 0)) return false;
                r.session = policy.substr(r.ram ? 5 : 6);
                if (r.session.empty() || r.session.size() > 64 || r.session.find_first_not_of("0123456789abcdef") != std::string::npos) return false;
            }
        }
        r.gen = std::min<uint32_t>(r.gen, context - uint32_t(n)); return true;
    }
};
}  // namespace vegajet::hy41
