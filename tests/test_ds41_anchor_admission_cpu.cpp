// SPDX-License-Identifier: AGPL-3.0-only
// CPU only: restore is a transaction on a caller-owned slot, not a trie probe.
#include "core/prefix_cache_12g.hpp"
#include "tests/test_common.hpp"

#include <chrono>
#include <fstream>
#include <future>
#include <numeric>

namespace {
using namespace vegajet::prefix12g;
using namespace std::chrono_literals;
using Tokens = std::vector<int32_t>;

Layout layout() {
    return {{{RegionKind::Window, 0, 1, 1, 128, 128}, {RegionKind::Cmp, 0, 2, 4, 0, 2048},
             {RegionKind::Ikey, 0, 4, 4, 0, 1024}, {RegionKind::Hidden, 0, 1, 0, 0, 16}}};
}
Tokens branch(int32_t first, size_t n = 32) {
    Tokens t(n);
    std::iota(t.begin(), t.end(), first);
    return t;
}

// Different byte patterns per region catch wrong lender strides and partial copies.
struct Slot {
    StateIO io;
    int salt = 0;
    uint64_t written = 0;
    unsigned resets = 0;
    Slot() {
        io.read = [this](size_t r, uint64_t off, uint8_t* dst, size_t n, std::string*) {
            for (size_t i = 0; i < n; ++i) dst[i] = uint8_t(salt + r * 71 + off + i);
            return true;
        };
        io.write = [this](size_t r, uint64_t off, const uint8_t* src, size_t n, std::string*) {
            for (size_t i = 0; i < n; ++i) VJ_CHECK(src[i] == uint8_t(salt + r * 71 + off + i));
            written += n;
            return true;
        };
    }
    void save(PrefixCache& cache, const Tokens& ids, uint32_t p, uint32_t flags = kAnchorDsparkSeeded) {
        VJ_CHECK(cache.save_committed(ids.data(), p, io, flags, nullptr, true));
    }
    RestorePlan hit(PrefixCache& cache, const Tokens& ids, const RestoreRequirements& req = {}) {
        RestorePlan p;
        written = 0;
        VJ_CHECK(cache.restore(ids.data(), ids.size(), io, [&](std::string*) { ++resets; return true; },
                               &p, nullptr, req));
        VJ_CHECK(written == (p.anchor_tokens ? layout().bytes_at(p.anchor_tokens) : 0));
        return p;
    }
};

void hot_scan() {
    const auto a = branch(100), b = branch(200);
    PrefixCache cache(layout(), 6 * (layout().bytes_at(32) + 32 * sizeof(int32_t)));
    Slot s;
    s.save(cache, a, 32);
    s.save(cache, b, 32);
    for (int i = 0; i < 4; ++i) s.save(cache, branch(300 + i), 32);
    VJ_CHECK(s.hit(cache, a).anchor_tokens == 32 && s.hit(cache, b).anchor_tokens == 32);
    for (int i = 0; i < 100; ++i) {
        s.save(cache, branch(400 + i), 32);
        VJ_CHECK(cache.stats().protected_entries == 2 && cache.check_invariants());
        VJ_CHECK(cache.bytes_used() <= cache.capacity_bytes());
    }
    VJ_CHECK(s.hit(cache, a).anchor_tokens == 32 && s.hit(cache, b).anchor_tokens == 32);
}

void admission() {
    PersistOptions opts;
    opts.namespace_tag = "plan/stride-4";
    PrefixCache cache(layout(), 65536, {}, opts);
    auto t = branch(50, 256);
    t[159] = kAssistant;
    t[160] = kThink;
    VJ_CHECK(turn_boundary(t.data(), t.size(), 160));
    Slot s;
    s.save(cache, t, 128);
    s.save(cache, t, 160);
    s.save(cache, t, 180, 0);  // same node, longer unseeded lender
    RestoreRequirements req;
    req.require_dspark_seed = true;
    req.namespace_tag = opts.namespace_tag;
    req.layout_fingerprint = layout().fingerprint();
    auto p = s.hit(cache, t, req);
    VJ_CHECK(p.matched_tokens == 180 && p.anchor_tokens == 160);
    s.save(cache, t, 256, 0);  // full child now owns the rows
    p = s.hit(cache, t, req);
    VJ_CHECK(p.matched_tokens == 256 && p.anchor_tokens == 160 && p.replay_tokens == 96);
    VJ_CHECK(p.net_skipped_tokens == 160 && s.resets == 2);
    req.max_replay_tokens = 95;
    VJ_CHECK(!s.hit(cache, t, req).anchor_tokens);
    req.max_replay_tokens = 96;
    req.namespace_tag = "different plan";
    VJ_CHECK(!s.hit(cache, t, req).anchor_tokens);
    req.namespace_tag = opts.namespace_tag;
    req.layout_fingerprint = 0;
    VJ_CHECK(!s.hit(cache, t, req).anchor_tokens && s.resets == 2);
    p = s.hit(cache, t);
    VJ_CHECK(p.anchor_tokens == 256 && p.net_skipped_tokens == 255 && p.replay_tokens == 1);
    req = {};
    req.prompt_tokens = 384;  // dual-raw cut is not a full hit
    p = s.hit(cache, t, req);
    VJ_CHECK(p.net_skipped_tokens == 256 && p.replay_tokens == 128);
    VJ_CHECK(cache.check_invariants());

    const int32_t drafts[] = {7, kEos, 9};
    VJ_CHECK(committed_count(drafts, 3, kEos, {}) == 2);
    t.push_back(7);
    t.push_back(kEos);
    s.save(cache, t, t.size());
    t.push_back(9);  // uncommitted bonus
    VJ_CHECK(s.hit(cache, t).anchor_tokens == 258);
    t.back() = 10;
    s.save(cache, t, t.size());  // loop-stop turn: no EOS required
    VJ_CHECK(s.hit(cache, t).anchor_tokens == 259);
}

void failed_commit() {
    PrefixCache cache(layout(), 65536);
    const auto ids = branch(1, 128);
    Slot s;
    s.save(cache, ids, 128);
    s.save(cache, branch(500, 128), 128);  // allow promotion of one entry
    VJ_CHECK(cache.match(ids.data(), ids.size()).tokens == 128 && !cache.stats().hits);
    std::atomic<uint64_t> generation{1};
    RestoreRequirements req;
    req.slot_generation = &generation;
    req.expected_generation = 1;
    unsigned drains = 0, seeds = 0;
    for (int fault = 1; fault <= 3; ++fault) {
        RestorePlan p;
        VJ_CHECK(!cache.restore(ids.data(), ids.size(), s.io, nullptr, &p, nullptr, req,
            [&](const RestorePlan& candidate, std::string*) {
                VJ_CHECK(candidate.anchor_tokens == 128 && !cache.stats().hits);
                ++drains;
                if (fault == 1) return false;
                ++seeds;
                if (fault == 2) return false;
                ++generation;
                return true;
            }));
        const auto stats = cache.stats();
        VJ_CHECK(!stats.hits && !stats.hit_tokens && !stats.restored_tokens && !p.anchor_tokens);
        VJ_CHECK(!stats.protected_entries && !stats.restore_reserved_bytes);
    }
    VJ_CHECK(drains == 3 && seeds == 2);
    VJ_CHECK(!s.hit(cache, ids, req).anchor_tokens && !s.resets);  // stale before reset
    VJ_CHECK(s.hit(cache, ids).anchor_tokens == 128 && cache.stats().protected_entries == 1);
}

void corruption() {
    char dir[] = "anchor_admission_XXXXXX";
    VJ_CHECK(::mkdtemp(dir));
    PersistOptions opts;
    opts.disk_free_reserve_bytes = 0;
    Slot s;
    const auto ids = branch(1, 128);
    {
        PrefixCache writer(layout(), 65536, dir, opts);
        VJ_CHECK(writer.persistent());
        s.save(writer, ids, 128);
        writer.flush();
    }
    {
        PrefixCache reader(layout(), 65536, dir, opts);
        for (const auto& entry : std::filesystem::directory_iterator(reader.spill_dir())) {
            if (entry.path().extension() != ".vjc") continue;
            std::fstream f(entry.path(), std::ios::in | std::ios::out | std::ios::binary);
            f.seekg(-1, std::ios::end);
            const int last = f.get();
            f.seekp(-1, std::ios::end);
            f.put(char(last ^ 1));
            VJ_CHECK(f.good());
        }
        RestorePlan p;
        VJ_CHECK(!reader.restore(ids.data(), ids.size(), s.io, nullptr, &p, nullptr));
        VJ_CHECK(!p.anchor_tokens && reader.stats().checksum_failures == 1 && !reader.stats().hits);
        VJ_CHECK(!s.hit(reader, ids).anchor_tokens && reader.check_invariants());
    }
    std::filesystem::remove_all(dir);
}

// Sparse capture with enough parents to force multiple batches. Read-back callbacks
// reenter stats() and validate the absolute offset of every range on every rank.
void bounded_batches() {
    constexpr uint32_t length = 300 * kChunkTokens;
    auto l = layout();
    l.regions[1].bytes = length * 2;
    l.regions[2].bytes = length;
    PrefixCache cache(l, 1u << 20);
    const auto t = branch(50, length);
    Slot s;
    s.save(cache, t, length);
    s.io.verify_restore = true;
    s.io.ranks = 3;
    unsigned reads[3] = {};
    s.io.read_rank = [&](uint32_t rank, size_t r, uint64_t off, uint8_t* dst, size_t n, std::string* err) {
        const auto stats = cache.stats();
        VJ_CHECK(stats.restore_reserved_bytes && stats.restore_reserved_bytes <= (24u << 20));
        VJ_CHECK(!stats.hits && rank < 3);
        ++reads[rank];
        return s.io.read(r, off, dst, n, err);
    };
    RestorePlan p;
    VJ_CHECK(cache.restore(t.data(), length, s.io, nullptr, &p, nullptr));
    VJ_CHECK(p.anchor_tokens == length && p.write_calls > 4 && p.write_calls < 300);
    for (auto n : reads) VJ_CHECK(n == p.write_calls);
    VJ_CHECK(s.written == l.bytes_at(length) && !cache.stats().restore_reserved_bytes);
    VJ_CHECK(cache.check_invariants());
}

void concurrent_eviction() {
    PrefixCache cache(layout(), 65536);
    const auto a = branch(100), b = branch(200);
    Slot slow, other;
    slow.save(cache, a, 32);
    slow.save(cache, a, 16);  // borrow the longer sibling
    other.save(cache, b, 32);
    std::promise<void> blocked, resume;
    auto release = resume.get_future();
    const auto check = slow.io.write;
    slow.io.write = [&](size_t r, uint64_t off, const uint8_t* data, size_t n, std::string* err) {
        if (!slow.written) {
            blocked.set_value();
            release.wait();
        }
        return check(r, off, data, n, err);
    };
    auto writer = std::async(std::launch::async, [&] {
        RestorePlan p;
        const bool ok = cache.restore(a.data(), 16, slow.io, [&](std::string*) {
            return cache.stats().restore_reserved_bytes > 0;  // reset also runs unlocked
        }, &p, nullptr);
        VJ_CHECK(!ok && !p.anchor_tokens && slow.written == layout().bytes_at(16));
    });
    VJ_CHECK(blocked.get_future().wait_for(5s) == std::future_status::ready);
    auto status = std::async(std::launch::async, [&] {
        VJ_CHECK(cache.check_invariants() && cache.stats().restore_reserved_bytes > 0);
        VJ_CHECK(other.hit(cache, b).anchor_tokens == 32);
        cache.clear();
        other.salt = 1;
        other.save(cache, a, 16);  // ABA: same tokens and root, different generation/image
    });
    const bool progressed = status.wait_for(5s) == std::future_status::ready;
    resume.set_value();
    status.get();
    writer.get();
    VJ_CHECK(progressed && cache.stats().hits == 1 && !cache.stats().protected_entries);
    VJ_CHECK(!cache.stats().restore_reserved_bytes && cache.check_invariants());
    VJ_CHECK(other.hit(cache, a).anchor_tokens == 16);
}
}  // namespace

int main() {
    VJ_CHECK(::setenv("VJ_PREFIX_CACHE_PROTECTED_LRU", "1", 1) == 0);
    hot_scan();
    admission();
    failed_commit();
    corruption();
    bounded_batches();
    concurrent_eviction();
    std::puts("PASS: DS4.1 anchor admission, commit and concurrent eviction");
}
