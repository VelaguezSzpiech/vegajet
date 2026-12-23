// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// w23 prefill work: timing, state dump and the pause between prompt chunks. Everything here is off unless its variable is set.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <future>
#include <string>
#include <thread>
#include <vector>

namespace w23 {
inline bool on(const char* k) { const char* v = std::getenv(k); return v && !std::strcmp(v, "1"); }
inline double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
// Filled by one wide chunk, printed as one line.
struct Times { double engram = 0, embed = 0, emit = 0, upload = 0, submit = 0, wait = 0, pause = 0; uint32_t slices = 0; };
struct Stamps {  // rank 0 time stamps around every packet of a wide chunk
    uint64_t va = 0, kernel = 0; uint32_t cap = 0, used = 0;
    std::vector<uint64_t> objects;    // kernel of packet k
    std::vector<uint32_t> first;      // first stamp index of each slice
    std::vector<uint32_t> count;      // packets of each slice
};
struct Probe { Times t; Stamps* stamps = nullptr; };

// Hottest junction (temp2) over all amdgpu cards, in C; 0 if nothing can be read.
inline int junction_c() {
    static const std::vector<std::string> files = [] {
        std::vector<std::string> f;
        if (DIR* d = ::opendir("/sys/class/hwmon")) {
            while (const dirent* e = ::readdir(d)) {
                const std::string b = std::string("/sys/class/hwmon/") + e->d_name;
                char name[32] = {}, label[32] = {};
                if (std::FILE* p = std::fopen((b + "/name").c_str(), "r")) { if (std::fscanf(p, "%31s", name) != 1) name[0] = 0; std::fclose(p); }
                if (std::strcmp(name, "amdgpu")) continue;
                if (std::FILE* p = std::fopen((b + "/temp2_label").c_str(), "r")) { if (std::fscanf(p, "%31s", label) != 1) label[0] = 0; std::fclose(p); }
                if (!std::strcmp(label, "junction")) f.push_back(b + "/temp2_input");
            }
            ::closedir(d);
        }
        return f;
    }();
    int hi = 0;
    for (const auto& f : files)
        if (std::FILE* p = std::fopen(f.c_str(), "r")) {
            int v = 0;
            if (std::fscanf(p, "%d", &v) == 1 && v / 1000 > hi) hi = v / 1000;
            std::fclose(p);
        }
    return hi;
}
// Idle time after a piece of work, as a share of that work. The junction follows the power within 50 to 100 ms and the heat sink only within
// a minute (2026-12-22, fit on 300 s of measured power), so what counts is the mean power: many short gaps, not one long one. Proportional
// and integral control on the junction right after the work; at most 4 ms idle per ms of work.
struct Pace {
    double ratio = 0, carry = 0;
    double idle(double at, double goal, double work_ms) {
        const auto cut = [](double x, double hi) { return x < 0 ? 0 : x > hi ? hi : x; };
        const double w = cut(work_ms, 1000);
        ratio = cut(ratio + 0.03 * (at - goal) * w / 420, 4);
        carry += w * cut(ratio + 0.08 * (at - goal), 4);
        const double d = carry >= 2 ? carry : 0;   // shorter gaps are not worth a sleep
        carry -= d;
        return d;
    }
    void rest(double ms) { ratio *= std::exp(-ms / 4000); }  // nothing ran for this long
};
inline double& paused_ms() { static double v = 0; return v; }  // since the last printed line
inline int pause_goal() { const char* v = std::getenv("VJ_PREFILL_PAUSE_C"); return v ? std::atoi(v) : 0; }
// VJ_PREFILL_PAUSE_C=76: goal for the hottest junction after each prompt pass and each piece of a wide pass. Returns the ms waited.
template <class Stop>
double cool(const Stop& stop, bool print = true) {
    const int goal = pause_goal();
    static int told = -1;
    if (goal != told) told = goal, std::fprintf(stderr, "[w23] heat pause: goal %d C at the end of a pass (0 = off)\n", goal);
    if (goal <= 0) return 0;
    static Pace pace; static double last = -1;  // one prompt at a time (owner.mu); kept for the next prompt, the heat sink is still warm then
    const double t0 = now_ms(), since = last < 0 ? 0 : t0 - last;
    if (since > 1500) pace.rest(since), last = t0;  // decoding or nothing since the last pass: no prompt work to answer for
    const int at = junction_c();
    const double hold = pace.idle(at, goal, last < 0 ? 0 : t0 - last);
    while (now_ms() - t0 < hold && !stop()) std::this_thread::sleep_for(std::chrono::microseconds(500));
    last = now_ms();
    if (hold > 0) paused_ms() += last - t0;
    if (print && paused_ms() >= 1) std::fprintf(stderr, "[w23] paused %.0f ms at junction %d C\n", paused_ms(), at), paused_ms() = 0;
    return hold > 0 ? last - t0 : 0;
}
// VJ_PREFILL_AHEAD=1: Engram rows and embeddings of the next wide chunk are fetched and decoded on the host while the cards work on the
// current one. One job at a time; it is always joined before anyone else uses the Engram reader. A failed or unwanted job is
// dropped and the chunk then reads its rows itself, so an error here never reaches the prompt.
struct Ahead {
    const int32_t* next = nullptr; uint32_t next_m = 0;      // hint for the chunk after the current one
    std::future<bool> job;
    uint32_t pos = 0, M = 0;
    std::vector<int32_t> toks;
    std::vector<std::vector<float>> en;                      // [Engram source][row][columns]
    std::vector<float> x, hc;                                // decoded embeddings, as uploaded
    bool join() { try { return job.valid() && job.get(); } catch (...) { return false; } }
    void drop() { join(); next = nullptr; next_m = 0; M = 0; }
    bool take(const int32_t* t, uint32_t p, uint32_t m) {    // the prepared rows are exactly the ones asked for
        const bool ok = join() && p == pos && m == M && std::memcmp(t, toks.data(), size_t(m) * 4u) == 0;
        M = 0;
        return ok;
    }
    ~Ahead() { join(); }
};
}  // namespace w23
