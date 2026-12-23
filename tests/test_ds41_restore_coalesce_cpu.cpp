// SPDX-License-Identifier: AGPL-3.0-only
#undef NDEBUG
#include "core/prefix_restore.hpp"
#include <array>
#include <cassert>
#include <cstdio>

using namespace vegajet::prefix12g;
using K = RegionKind;
struct Region {
    uint64_t va, bytes;
    uint32_t layer, ratio, row_stride, win_slots;
    uint8_t kind;
};
struct Rank { std::vector<Region> prefix_kv_regions; };
struct Replica {
    std::array<unsigned, 3> ranks{2, 0, 1};
    std::array<Rank, 3> st;
};
struct Backend {
    struct SharedUpload { uint32_t rank; uint64_t va; };
    std::vector<size_t> runs;
    bool corrupt = false, reject = false;
    bool upload_many_same(const SharedUpload* dst, size_t count, const void* src, size_t bytes, std::string*) {
        assert(count == 3);
        runs.push_back(bytes);
        if (reject) return false;
        for (size_t t = 0; t < count; ++t) {
            assert(dst[t].rank == (t + 2) % 3);
            auto* p = reinterpret_cast<uint8_t*>(dst[t].va);
            std::memcpy(p, src, bytes);
            if (corrupt && t == 2) p[bytes - 1] ^= 1;
        }
        return true;
    }
};

enum class Fault { None, Corrupt, Upload, CancelReset, CancelRead, CancelCommit, BadVA, WrongSize };
static void check(const char* flag, bool gap, Fault fault = Fault::None) {
    Layout layout{{{K::Window, 0, 1, 1, 128, 128}, {K::Pool, 0, 1, 0, 0, 16},
                   {K::Window, 1, 1, 1, 128, 128}, {K::Cmp, 1, 4, 2, 0, 64},
                   {K::Hidden, 1, 1, 0, 0, 32}}};
    PrefixCache cache(layout, 64u << 20);
    Replica replica;
    Backend backend;
    std::array<std::array<uint8_t, 400>, 3> mem{};
    for (size_t t = 0; t < 3; ++t) {
        size_t pos = 0;
        mem[t].fill(0xcc);
        for (size_t i = 0; i < layout.regions.size(); ++i) {
            const auto& s = layout.regions[i];
            if (gap && t == 2 && i == 2) pos += 4;
            auto* p = mem[t].data() + pos;
            for (size_t j = 0; j < s.bytes; ++j) p[j] = uint8_t(i * 43 + j);
            replica.st[t].prefix_kv_regions.push_back({uintptr_t(p), s.bytes, s.layer, s.ratio,
                                                       s.row_stride, s.win_slots, uint8_t(s.kind)});
            pos += s.bytes;
        }
    }
    const auto expected = mem;
    std::atomic<uint64_t> gen{42};
    unsigned reads = 0, resets = 0, finishes = 0, writes = 0;
    StateIO io;
    io.ranks = 3;
    io.verify_restore = true;
    auto ptr = [&](size_t t, size_t ri, size_t off, size_t n) {
        const auto& reg = replica.st.at(t).prefix_kv_regions.at(ri);
        assert(off + n <= reg.bytes);
        return reinterpret_cast<uint8_t*>(reg.va) + off;
    };
    io.read_rank = [&](uint32_t t, size_t ri, uint64_t off, uint8_t* dst, size_t n, std::string*) {
        std::memcpy(dst, ptr(t, ri, off, n), n);
        ++reads;
        if (resets && fault == Fault::CancelRead && ri == 0 && t == 2) ++gen;
        return true;
    };
    io.read = [&](size_t ri, uint64_t off, uint8_t* dst, size_t n, std::string* w) {
        return io.read_rank(0, ri, off, dst, n, w);
    };
    io.write = [&](size_t ri, uint64_t off, const uint8_t* src, size_t n, std::string*) {
        ++writes;
        for (size_t t = 0; t < 3; ++t) std::memcpy(ptr(t, ri, off, n), src, n);
        return true;
    };
    std::vector<int32_t> tokens(128, 99);
    std::string why;
    assert(cache.save_chunk(tokens.data(), 128, 0, io, true, &why, kAnchorDsparkSeeded));
    reads = 0;
    for (auto& row : mem) row.fill(0xcc);
    if (flag) setenv("VJ_DS41_RESTORE_COALESCE", flag, 1);
    else unsetenv("VJ_DS41_RESTORE_COALESCE");
    enable_fixed_runs(io, replica, backend);
    backend.corrupt = fault == Fault::Corrupt;
    backend.reject = fault == Fault::Upload;
    if (fault == Fault::BadVA) replica.st[2].prefix_kv_regions[1].va = 0;
    if (fault == Fault::WrongSize) replica.st[2].prefix_kv_regions[1].bytes--;
    RestorePlan plan;
    RestoreRequirements req;
    req.slot_generation = &gen;
    req.expected_generation = 42;
    req.require_dspark_seed = true;
    const bool ok = cache.restore(tokens.data(), 128, io, [&](std::string*) {
        ++resets;
        if (fault == Fault::CancelReset) ++gen;
        return true;
    }, &plan, &why, req, [&](const RestorePlan&, std::string*) {
        ++finishes;
        if (fault == Fault::CancelCommit) ++gen;
        return true;
    });
    assert(resets == 1 && cache.stats().restore_reserved_bytes == 0);
    if (fault != Fault::None) {
        assert(!ok && !plan.anchor_tokens && !cache.stats().hits);
        assert(finishes == unsigned(fault == Fault::CancelCommit));
        if (fault == Fault::Corrupt) assert(cache.stats().restore_verify_failures == 1);
        if (fault == Fault::CancelReset) assert(!writes && backend.runs.empty());
        if (fault == Fault::CancelRead) assert(reads == 6);
        if (fault == Fault::BadVA || fault == Fault::WrongSize) assert(backend.runs.empty());
        return;
    }
    assert(ok && mem == expected && reads == 15 && finishes == 1 && cache.stats().hits == 1);
    assert(plan.anchor_tokens == 128 && plan.anchor_flags == kAnchorDsparkSeeded);
    assert(plan.net_skipped_tokens == 127 && plan.replay_tokens == 1);
    const bool on = flag && !std::strcmp(flag, "1");
    assert(plan.write_calls == writes + backend.runs.size());
    if (!on) assert(writes == 5 && backend.runs.empty());
    else if (gap) assert(writes == 2 && backend.runs == std::vector<size_t>({144, 128}));
    else assert(writes == 2 && backend.runs == std::vector<size_t>({272}));
}

// Exact staging limit, followed by a fixed range that must be split off.
// This also exercises reset at the first fixed range (no compressed rows).
static void staging_limit() {
    constexpr size_t half = 2u << 20;
    Layout layout{{{K::Pool, 0, 1, 0, 0, half}, {K::Pool, 1, 1, 0, 0, half},
                   {K::Hidden, 2, 1, 0, 0, 32}}};
    PrefixCache cache(layout, 64u << 20);
    StateIO io;
    io.read = [](size_t i, uint64_t, uint8_t* dst, size_t n, std::string*) {
        std::memset(dst, int(i + 1), n);
        return true;
    };
    std::vector<int32_t> tokens(128, 42);
    std::string why;
    assert(cache.save_chunk(tokens.data(), 128, 0, io, true, &why));
    unsigned resets = 0, runs = 0, singles = 0;
    io.write_fixed_run = [&](const Layout&, size_t i, size_t end, const uint8_t* data, std::string*) {
        assert(resets == 1 && i == 0 && end == 2 && data[half - 1] == 1 && data[half] == 2);
        ++runs;
        return end;
    };
    io.write = [&](size_t i, uint64_t off, const uint8_t* src, size_t n, std::string*) {
        assert(i == 2 && off == 0 && n == 32 && src[0] == 3);
        ++singles;
        return true;
    };
    RestorePlan plan;
    assert(cache.restore(tokens.data(), 128, io, [&](std::string*) { ++resets; return true; }, &plan, &why));
    assert(resets == 1 && runs == 1 && singles == 1 && plan.write_calls == 2);
}

int main() {
    staging_limit();
    check(nullptr, false);
    check("true", false);
    check("0", false);
    check("1", false);
    check("1", true);
    for (auto fault : {Fault::Corrupt, Fault::Upload, Fault::CancelReset, Fault::CancelRead,
                       Fault::CancelCommit, Fault::BadVA, Fault::WrongSize}) check("1", false, fault);
    std::puts("PASS: TP3 fixed restore 5 -> 3 broadcasts (4 with rank-2 gap), 15 reads, 7 fault controls");
}
