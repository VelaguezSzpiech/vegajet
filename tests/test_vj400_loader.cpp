// SPDX-License-Identifier: AGPL-3.0-only
#include "core/weight_loader.hpp"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
using namespace vegajet::load;
namespace {
void check(bool yes, const char* why) { if (!yes) throw std::runtime_error(why); }
template<class F> void rejects(F f) {
    bool threw = false;
    try { f(); } catch (const std::exception&) { threw = true; }
    check(threw, "expected refusal");
}
struct Fixture {
    std::string path;
    int fd = -1;
    std::vector<uint8_t> bytes;
    Fixture(const std::string& dir, uint64_t row_bytes, uint64_t rows, uint64_t prefix = 0) {
        std::string name = dir + "/vj400-XXXXXX";
        std::vector<char> n(name.begin(), name.end()); n.push_back(0);
        fd = mkstemp(n.data());
        if (fd < 0) throw std::runtime_error("fixture: mkstemp");
        path = n.data();
        bytes.resize(size_t(prefix + rows * row_bytes));
        for (size_t i = 0; i < bytes.size(); ++i) bytes[i] = uint8_t((i * 131 + i / 4093) & 255);
        size_t written = 0;
        while (written < bytes.size()) {
            const auto count = write(fd, bytes.data() + written, bytes.size() - written);
            if (count < 0 && errno == EINTR) continue;
            check(count > 0, "fixture: write"); written += size_t(count);
        }
        check(fsync(fd) == 0, "fixture: fsync");
    }
    ~Fixture() { if (fd >= 0) close(fd); if (!path.empty()) unlink(path.c_str()); }
    void equal(RowView v, uint64_t offset) const {
        std::vector<uint8_t> direct(v.bytes);
        check(pread(fd, direct.data(), direct.size(), off_t(offset)) == ssize_t(direct.size()), "fixture: direct read");
        check(!memcmp(v.data, direct.data(), v.bytes), "row differs from independent pread");
    }
};
void byte_paths(const std::string& dir) {
    for (const uint64_t size : {512ull, 4096ull, 4097ull, 16384ull, 1048576ull}) {
        for (const uint64_t prefix : {0ull, 37ull}) {
            Fixture f(dir, size, 9, prefix);
            for (auto mode : {SourceMode::Mmap, SourceMode::Direct}) {
                LoaderOptions o; o.slots = 2; o.iodepth = 2; o.queue_capacity = 3;
                o.io.simulate_unavailable = true;
                WeightLoader loader(std::make_unique<RowSource>(f.path, size, 9, mode, prefix), o);
                for (uint64_t row : {8, 0, 7, 1, 6, 2, 5, 3, 4}) f.equal(loader.fetch(row), prefix + row * size);
                check(loader.stats().peak_in_flight <= 2, "unbounded I/O");
                const size_t limit = ((loader.source().slot_bytes() * 2 + (2u << 20) - 1) / (2u << 20)) * (2u << 20);
                check(loader.allocated_bytes() == limit, "payload exceeds fixed slots/hugepage padding");
                if (mode == SourceMode::Direct) check(!loader.ring_ok() && !loader.registered(), "forced fallback missing");
            }
        }
    }
    std::cout << "byte-exact mmap/direct/preadv: " << dir << " PASS\n";
}
void source_errors(const std::string& dir) {
    Fixture f(dir, 4097, 3, 37);
    RowSource source(f.path, 4097, 3, SourceMode::Direct, 37);
    RegisteredArena arena(source.slot_bytes(), 2);
    check(reinterpret_cast<uintptr_t>(arena.slot(0)) % 4096 == 0, "arena not aligned");
    auto r = source.prepare(2, arena.slot(0), 0);
    // Force a direct completion error to cover buffered repair independently of
    // whether this filesystem accepts O_DIRECT or the kernel permits io_uring.
    if (r.direct) {
        check(source.finish(r, -EINVAL), "direct completion repair failed");
        f.equal({r.data, 4097}, 37 + 2 * 4097);
        check(source.fallbacks() == 1 && !source.direct(), "direct fallback not reported");
    }
    rejects([&] { (void)source.prepare(3, arena.slot(0), 0); });
    rejects([&] { (void)source.prepare(0, static_cast<uint8_t*>(arena.slot(0)) + 1, 0); });
    rejects([&] { RowSource bad(f.path, 4097, UINT64_MAX); });
    rejects([&] { RowSource bad(f.path, 4097, 4); });
    rejects([&] { RegisteredArena bad(4096, 0); });
    rejects([&] { RegisteredArena bad(SIZE_MAX, 2); });
    WeightLoader truncated(std::make_unique<RowSource>(f.path, 4097, 3, SourceMode::Direct, 37));
    check(ftruncate(f.fd, 37 + 4097) == 0, "truncate");
    rejects([&] { (void)truncated.fetch(2); });
    check(truncated.stats().errors == 1, "loader did not record failed completion");
    auto missing = source.prepare(2, arena.slot(1), 0);
    std::string error;
    check(!source.finish(missing, vegajet::prefetch::preadv_full(missing.op), &error) && !error.empty(), "truncated read accepted");
}
void lru_trace(const std::string& dir) {
    Fixture f(dir, 16384, 64);
    LoaderOptions o; o.slots = 4; o.iodepth = 4; o.queue_capacity = 4; o.io.simulate_unavailable = true;
    WeightLoader loader(std::make_unique<RowSource>(f.path, 16384, 64), o);
    WeightLoader baseline(std::make_unique<RowSource>(f.path, 16384, 64), o);
    for (uint64_t step = 0; step < 100; ++step)
        for (uint64_t i = 0; i < 4; ++i) (void)baseline.fetch((step % 16) * 4 + i);
    check(baseline.stats().misses == 400 && baseline.stats().hits == 0, "baseline trace hit rate");
    const size_t allocated = loader.allocated_bytes();
    for (uint64_t step = 0; step < 100; ++step) {
        uint64_t ids[4]; for (uint64_t i = 0; i < 4; ++i) ids[i] = ((step % 16) * 4 + i);
        check(loader.prefetch(ids, 4) == 4, "prefetch admission");
        loader.wait_idle();
        for (auto row : ids) f.equal(loader.fetch(row), row * 16384);
        check(loader.allocated_bytes() == allocated, "arena grew on trace");
    }
    check(loader.stats().hits == 400 && loader.stats().prefetch_hits == 400, "prefetch trace hit rate");
    check(loader.stats().peak_queue <= 4 && loader.stats().peak_in_flight <= 4, "unbounded queue");
    const auto reads = loader.stats().reads;
    // Final trace wave is 12..15. Refresh 12, add 16 -> LRU must evict 13.
    (void)loader.fetch(12); (void)loader.fetch(16);
    const auto before = loader.stats().reads;
    (void)loader.fetch(12); check(loader.stats().reads == before, "MRU evicted");
    (void)loader.fetch(13); check(loader.stats().reads == reads + 2, "LRU not evicted");
    uint64_t flood[64]; for (uint64_t i = 0; i < 64; ++i) flood[i] = i;
    loader.prefetch(flood, 64); loader.wait_idle();
    check(loader.stats().dropped > 0 && loader.stats().peak_queue == 4, "queue not bounded on flood");
    rejects([&] { (void)loader.fetch(64); });
    uint64_t invalid[] = {0, 64};
    rejects([&] { loader.prefetch(invalid, 2); });
    std::cout << "synthetic routing trace: prefetch hits=400/400 (100%), fixed arena=" << allocated << " bytes, LRU/bounded queue PASS\n";
}
int uring(const std::string& dir) {
    Fixture f(dir, 16384, 64);
    LoaderOptions o; o.slots = 8; o.iodepth = 8;
    WeightLoader loader(std::make_unique<RowSource>(f.path, 16384, 64), o);
    std::string why;
    if (!loader.ring_ok(&why)) { std::cout << "SKIP io_uring: " << why << '\n'; return 77; }
    if (!loader.registered()) { std::cout << "SKIP io_uring: kernel refused registered buffers\n"; return 77; }
    for (uint64_t begin = 0; begin < 64; begin += 8) {
        uint64_t ids[8]; for (uint64_t i = 0; i < 8; ++i) ids[i] = begin + i;
        loader.prefetch(ids, 8); loader.wait_idle();
        for (auto row : ids) f.equal(loader.fetch(row), row * 16384);
    }
    check(loader.registered_bytes() == 8 * 16384, "registered bytes accounting");
    check(loader.io_stats().sqes >= 64 && loader.io_stats().cqes >= 64 && !loader.io_stats().inline_ops, "uring path was not exercised");
    {
        WeightLoader pending(std::make_unique<RowSource>(f.path, 16384, 64), o);
        uint64_t ids[] = {0, 1, 2, 3, 4, 5, 6, 7};
        pending.prefetch(ids, 8); // destruction must drain BEFORE unregister/unmap
    }
    o.io.simulate_enter_errno = EOPNOTSUPP;
    WeightLoader degraded(std::make_unique<RowSource>(f.path, 16384, 64), o);
    f.equal(degraded.fetch(0), 0);
    check(degraded.io_stats().degraded && degraded.io_stats().inline_ops, "runtime fallback missing");
    std::cout << "registered io_uring READ_FIXED rows=64, runtime fallback PASS\n";
    return 0;
}
}
int main(int argc, char** argv) {
    try {
        check(argc >= 2, "usage: test_vj400_loader fixture-directory [--uring]");
        if (argc == 3 && std::string(argv[2]) == "--uring") return uring(argv[1]);
        byte_paths(argv[1]);
        if (access("/dev/shm", W_OK) == 0) byte_paths("/dev/shm");
        else std::cout << "SKIP tmpfs fixture: no writable shared-memory mount\n";
        source_errors(argv[1]); lru_trace(argv[1]);
        std::cout << "VJ-400 loader CPU checks PASS\n";
        return 0;
    } catch (const std::exception& e) { std::cerr << "FAIL: " << e.what() << '\n'; return 1; }
}
