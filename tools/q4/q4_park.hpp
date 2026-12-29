// SPDX-License-Identifier: AGPL-3.0-only
// Parked chats: the complete state of a chat in one file on the SSD, so that a long text is read by the cards only once.
// Idea after HorizonKV's saved sessions (github.com/ashhart/HKV, MIT). Unlike there, nothing is reduced: the file holds the same bytes as the
// cards, and it is used only if every byte is right. Layout: head (4 KiB), tokens, then one block per card, each filled up to 4 KiB.
#pragma once
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <future>
#include <string>
#include <vector>

namespace vegajet::q4 {

class ParkStore {
public:
    static constexpr size_t kPage = 4096, kPart = 32u << 20;
    static constexpr uint32_t kCards = 3;
    struct Span { uint8_t* p; size_t bytes; };  // a piece of card memory
    using Spans = std::vector<std::vector<Span>>;  // per card, in a fixed order
    using Copy = std::function<void(void*, const void*, size_t)>;
    struct Entry { std::string path; std::vector<int32_t> toks; bool mtp; std::array<uint64_t, kCards> bytes; uint64_t file; };
    struct Stats { uint64_t stored = 0, loaded = 0, refused = 0, removed = 0; double store_ms = 0, load_ms = 0; } st;
    uint32_t min_gain = 2048;  // a file must save at least so many tokens

    // key: everything that decides what the bytes mean (model files, split, cache format). two: 2 * kPart bytes on a page boundary.
    ParkStore(std::string folder, uint64_t budget, uint64_t key, uint8_t* two, Copy from_card, Copy to_card)
        : dir(std::move(folder)), limit(budget), id(key), part{two, two + kPart}, get(std::move(from_card)), put(std::move(to_card)) {
        std::error_code e;
        std::filesystem::create_directories(dir, e);
        chmod(dir.c_str(), 0700);  // the files contain the texts of the chats
        std::vector<std::string> half;
        for (const auto& f : std::filesystem::directory_iterator(dir, e)) {
            Entry x;
            const std::string p = f.path().string();
            if (f.path().extension() == ".new" && f.path().stem().extension() == kEnd) half.push_back(p);  // a write that never ended
            else if (f.path().extension() != kEnd) continue;
            else if (head(p, x)) entries.push_back(std::move(x));
            else {  // of another build or damaged: never loaded, but it counts against the budget and goes first
                std::error_code s;
                const uint64_t n = std::filesystem::file_size(p, s);
                if (!s) stale.push_back({p, n});
            }
        }
        for (const std::string& p : half) unlink(p.c_str());
    }

    // The longest parked start of this prompt that covers more than `above` tokens. At least one token must remain to be computed.
    const Entry* find(const std::vector<int32_t>& prompt, bool mtp, size_t above) const {
        const Entry* best = nullptr;
        for (const Entry& x : entries)
            if (x.toks.size() > above && x.toks.size() < prompt.size() && (x.mtp || !mtp) && (!best || x.toks.size() > best->toks.size()) &&
                std::equal(x.toks.begin(), x.toks.end(), prompt.begin())) best = &x;
        return best;
    }

    bool store(const std::vector<int32_t>& toks, bool mtp, const Spans& from) {
        const auto t0 = clock::now();
        if (toks.empty() || from.empty() || from.size() > kCards) return false;
        for (const Entry& x : entries)
            if (x.mtp == mtp && x.toks == toks) { utimensat(AT_FDCWD, x.path.c_str(), nullptr, 0); return true; }
        Head h{};
        std::memcpy(h.magic, kMagic, sizeof h.magic);
        h.key = id, h.tokens = toks.size(), h.cards = uint32_t(from.size()), h.mtp = mtp;
        uint64_t file = kPage + up(toks.size() * 4u);
        for (size_t c = 0; c < from.size(); ++c) { for (const Span& s : from[c]) h.bytes[c] += s.bytes; file += up(h.bytes[c]); }
        if (!room(file)) return false;
        char name[40];
        std::snprintf(name, sizeof name, "%016llx-%zu%s", (unsigned long long)mix(id, toks.data(), toks.size() * 4u), toks.size(), mtp ? "d" : "");
        const std::string path = dir + "/" + name + kEnd, tmp = path + ".new";
        const int fd = open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_DIRECT | O_CLOEXEC, 0600);
        if (fd < 0) return false;
        bool ok = true;
        uint64_t at = kPage;
        std::future<bool> busy;
        unsigned b = 0;
        auto flush = [&](size_t n) {  // writes one part while the next one is collected
            std::memset(part[b] + n, 0, up(n) - n);
            h.sum = mix(h.sum, part[b], up(n));
            if (busy.valid()) ok &= busy.get();
            busy = std::async(std::launch::async, [fd, p = part[b], n = up(n), at] { return whole(fd, p, n, at, true); });
            at += up(n), b ^= 1u;
        };
        for (size_t i = 0; i < toks.size();) {
            const size_t n = std::min(toks.size() - i, kPart / 4u);
            std::memcpy(part[b], toks.data() + i, n * 4u), i += n;
            flush(n * 4u);
        }
        for (const auto& card : from) {
            size_t fill = 0;
            for (const Span& s : card)
                for (size_t i = 0; i < s.bytes;) {
                    const size_t n = std::min(s.bytes - i, kPart - fill);
                    get(part[b] + fill, s.p + i, n), i += n, fill += n;
                    if (fill == kPart) flush(fill), fill = 0;
                }
            if (fill) flush(fill);
        }
        if (busy.valid()) ok &= busy.get();
        h.self = mix(0, &h, offsetof(Head, self));
        std::memset(part[0], 0, kPage), std::memcpy(part[0], &h, sizeof h);
        ok = ok && whole(fd, part[0], kPage, 0, true) && !fsync(fd);
        ok = !close(fd) && ok;
        if (!ok || rename(tmp.c_str(), path.c_str())) {
            std::fprintf(stderr, "park: could not write %s: %s\n", path.c_str(), std::strerror(error ? error.load() : errno));
            unlink(tmp.c_str());
            return false;
        }
        // The same chat some turns ago: the new file covers it.
        std::vector<std::string> older;
        for (const Entry& x : entries)
            if (x.toks.size() < toks.size() && (mtp || !x.mtp) && std::equal(x.toks.begin(), x.toks.end(), toks.begin())) older.push_back(x.path);
        for (const std::string& p : older) remove(p);
        entries.push_back({path, toks, mtp, h.bytes, file});
        ++st.stored, st.store_ms += since(t0);
        return true;
    }

    // Fills the memory of a chat. false: the file is not what it should be; it is removed and the memory must be computed anew.
    bool load(const Entry& chosen, const Spans& to) {
        const auto t0 = clock::now();
        const Entry x = chosen;
        Head h{};
        bool ok = to.size() <= kCards;
        for (size_t c = 0; ok && c < kCards; ++c) {
            uint64_t n = 0;
            if (c < to.size()) for (const Span& s : to[c]) n += s.bytes;
            ok = n == x.bytes[c];
        }
        if (!ok) { ++st.refused; return false; }  // another layout, the file itself may be good
        const int fd = open(x.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        ok = fd >= 0 && whole(fd, part[0], kPage, 0, false);
        if (ok) std::memcpy(&h, part[0], sizeof h), ok = good(h) && h.tokens == x.toks.size() && h.bytes == x.bytes;
        struct Piece { uint64_t at; size_t bytes; };  // used bytes; the file has them filled up to a page
        std::vector<Piece> plan;
        uint64_t at = kPage, sum = 0;
        auto cut = [&](uint64_t n) { for (uint64_t i = 0; i < n; i += kPart) plan.push_back({at + i, size_t(std::min<uint64_t>(n - i, kPart))}); at += up(n); };
        cut(x.toks.size() * 4u);
        const size_t first = plan.size();
        for (size_t c = 0; c < to.size(); ++c) cut(x.bytes[c]);
        size_t card = 0, span = 0, in = 0;
        auto read = [&](size_t i) { return std::async(std::launch::async, [fd, p = part[i & 1u], q = plan[i]] { return whole(fd, p, up(q.bytes), q.at, false); }); };
        std::future<bool> next;
        if (ok) next = read(0);
        for (size_t i = 0; ok && i < plan.size(); ++i) {
            ok = next.get();
            if (!ok) break;
            if (i + 1 < plan.size()) next = read(i + 1);
            const uint8_t* p = part[i & 1u];
            sum = mix(sum, p, up(plan[i].bytes));
            if (i < first) { ok = !std::memcmp(p, x.toks.data() + i * (kPart / 4u), plan[i].bytes); continue; }
            for (size_t done = 0; done < plan[i].bytes;) {
                while (span == to[card].size()) ++card, span = 0, in = 0;
                const Span& s = to[card][span];
                const size_t n = std::min(plan[i].bytes - done, s.bytes - in);
                put(s.p + in, p + done, n), done += n, in += n;
                if (in == s.bytes) ++span, in = 0;
            }
        }
        if (next.valid()) next.wait();
        if (fd >= 0) close(fd);
        ok = ok && sum == h.sum;
        if (!ok) { ++st.refused; remove(x.path); return false; }
        utimensat(AT_FDCWD, x.path.c_str(), nullptr, 0);  // last use, for room()
        ++st.loaded, st.load_ms += since(t0);
        return true;
    }
    size_t size() const { return entries.size(); }

    static uint64_t mix(uint64_t seed, const void* data, size_t n) {
        constexpr uint64_t m = 0x9e3779b97f4a7c15ull;
        std::array<uint64_t, 4> s{seed ^ m, seed + 0x517cc1b727220a95ull, seed ^ n, seed - m};
        const auto* p = static_cast<const uint8_t*>(data);
        size_t i = 0;
        for (; i + 32 <= n; i += 32)
            for (size_t k = 0; k < 4; ++k) { uint64_t x; std::memcpy(&x, p + i + 8 * k, 8); s[k] = (s[k] ^ x) * m; s[k] ^= s[k] >> 29; }
        for (; i < n; ++i) s[0] = (s[0] ^ p[i]) * m, s[0] ^= s[0] >> 29;
        uint64_t r = n * m;
        for (uint64_t x : s) r = (r ^ x) * m, r ^= r >> 32;
        return r;
    }

private:
    using clock = std::chrono::steady_clock;
    static constexpr char kMagic[9] = "VJQ4PRK1", kEnd[8] = ".q4park";
    struct Head { char magic[8]; uint64_t key, tokens; uint32_t cards, mtp; std::array<uint64_t, kCards> bytes; uint64_t sum, self; };
    std::string dir;
    uint64_t limit, id;
    std::array<uint8_t*, 2> part;
    Copy get, put;
    std::vector<Entry> entries;
    std::vector<std::pair<std::string, uint64_t>> stale;

    static inline std::atomic<int> error{0};  // the last one of a write or read, for the message

    static uint64_t up(uint64_t n) { return (n + kPage - 1u) / kPage * kPage; }
    static double since(clock::time_point t) { return std::chrono::duration<double, std::milli>(clock::now() - t).count(); }
    static bool whole(int fd, uint8_t* p, size_t n, uint64_t at, bool write) {
        while (n) {
            const ssize_t k = write ? pwrite(fd, p, n, off_t(at)) : pread(fd, p, n, off_t(at));
            if (k < 0 && errno == EINTR) continue;
            if (k <= 0 || size_t(k) % kPage) { error = k < 0 ? errno : EIO; return false; }
            p += k, at += uint64_t(k), n -= size_t(k);
        }
        return true;
    }
    bool good(const Head& h) const {
        return !std::memcmp(h.magic, kMagic, sizeof h.magic) && h.self == mix(0, &h, offsetof(Head, self)) && h.key == id && h.cards && h.cards <= kCards;
    }
    bool head(const std::string& path, Entry& x) const {
        const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd < 0) return false;
        Head h{};
        struct stat s{};
        bool ok = pread(fd, &h, sizeof h, 0) == ssize_t(sizeof h) && good(h) && !fstat(fd, &s) && h.tokens && h.tokens < (1u << 24);
        if (ok) {
            uint64_t file = kPage + up(h.tokens * 4u);
            for (uint64_t b : h.bytes) file += up(b);
            x.toks.resize(h.tokens);
            ok = uint64_t(s.st_size) == file && pread(fd, x.toks.data(), h.tokens * 4u, off_t(kPage)) == ssize_t(h.tokens * 4u);
            x.path = path, x.mtp = h.mtp, x.bytes = h.bytes, x.file = file;
        }
        close(fd);
        return ok;
    }
    void remove(const std::string& path) {
        for (auto i = entries.begin(); i != entries.end(); ++i) if (i->path == path) { unlink(path.c_str()); entries.erase(i); ++st.removed; return; }
    }
    // Keeps the folder within its limit by removing the files used longest ago. Only files that were recognized as this model's are touched.
    bool room(uint64_t need) {
        if (need > limit) return false;
        for (;;) {
            uint64_t sum = need;
            for (const auto& x : stale) sum += x.second;
            const Entry* old = nullptr;
            int64_t when = 0;
            for (const Entry& x : entries) {
                sum += x.file;
                struct stat s{};
                const int64_t t = stat(x.path.c_str(), &s) ? 0 : int64_t(s.st_mtim.tv_sec) * 1000000000 + s.st_mtim.tv_nsec;
                if (!old || t < when) old = &x, when = t;
            }
            std::error_code e;
            const auto disk = std::filesystem::space(dir, e);
            const bool tight = e || disk.available < need + (20ull << 30);  // never the last 20 GiB of the drive
            if (sum <= limit && !tight) return true;
            if (!stale.empty()) { unlink(stale.back().first.c_str()); stale.pop_back(); ++st.removed; continue; }
            if (!old) return false;
            remove(std::string(old->path));
        }
    }
};

}  // namespace vegajet::q4
