// SPDX-License-Identifier: AGPL-3.0-only
#include "core/forensic_timeout.hpp"
#include "core/ds41_seeded_replay.hpp"
#include <array>
#include <cstdlib>
#ifdef VJ_FORENSIC_HOST_RINGS
#include "core/kfd_aql.hpp"
#include "core/vj_engram_t0_prefetch.hpp"
#include <filesystem>
#include <sys/wait.h>
#include <unistd.h>
#endif

namespace {
using namespace vegajet;

void check(bool ok) {
    if (!ok) std::abort();
}

struct Replica {
    std::array<uint32_t, 3> ranks = {2, 0, 1};
    struct State { uint32_t epoch; } st[3] = {{8}, {9}, {10}};
};

// Deliberately no submit/download API: diagnostic GPU work would fail to compile.
struct HostQueues {
    kfd::KfdAqlQueue queues[3];
    kfd::AmdSignal signals[3]{};
    uint64_t read[3] = {42, 4294967299ULL, 100};
    uint64_t write[3] = {55, 4294967300ULL, 100};
    mutable std::string events;

    HostQueues() {
        for (size_t t = 0; t < 3; ++t) {
            auto& q = queues[t];
            q.queue_active = true;
            q.read_ptr = &read[t];
            q.write_ptr = &write[t];
            q.completion_sig = &signals[t];
        }
        signals[0].value = 1;
        signals[1].value = -2;
    }
    bool snapshot_queue_state(uint32_t rank, kfd::QueueSnapshot& out) const {
        events += "S" + std::to_string(rank);
        return queues[rank].snapshot(out);
    }
};

void missing_mappings() {
    HostQueues be;
    be.queues[0].completion_sig = nullptr;
    be.queues[1].read_ptr = nullptr;
    be.queues[2].write_ptr = nullptr;
    FILE* log = std::tmpfile();
    check(log != nullptr);
    kfd::report_queue_failure(be, 3, 0, "group", [&] {
        check(be.events == "S0S1S2" && std::ftell(log) == 0);
        std::fputs("quarantine\n", log);
    }, log);
    std::rewind(log);
    char buf[1024];
    const std::string lines(buf, std::fread(buf, 1, sizeof buf, log));
    std::fclose(log);
    check(lines == "quarantine\n[vegajet::kfd] group failed GPU 0\n"
        "[vegajet::kfd] wait snapshot rank=0 rptr=NA wptr=NA gap=NA sig=NA phase=group failed_gpu=0\n"
        "[vegajet::kfd] wait snapshot rank=1 rptr=NA wptr=NA gap=NA sig=NA phase=group failed_gpu=0\n"
        "[vegajet::kfd] wait snapshot rank=2 rptr=NA wptr=NA gap=NA sig=NA phase=group failed_gpu=0\n");
}

void run(bool timeout, bool raw) {
    Replica r;
    HostQueues be;
    FILE* log = std::tmpfile();
    check(log != nullptr);
    std::string why;
    auto wait = [&](uint32_t rank, std::string* err) {
        be.events += "W" + std::to_string(rank);
        if (!timeout || rank == 2) return true;
        if (rank == 1) be.read[1] = be.write[1]; // later wait must not change the snapshot
        if (err) *err = std::to_string(rank);
        return false;
    };
    auto failed = [&] {
        vmengine::report_wait_failure(be, r, "proposal", 77, [&](size_t t) {
            check(be.events == "W2W0S2S0S1"); // all counters sampled before formatting any line
            return 11 + t;
        }, log);
    };
    const bool drained = raw ? rawfast::drain_all(r.ranks, wait, &why, failed)
                             : vmengine::drain_with_snapshot(r.ranks, wait, failed, &why);
    check(drained == !timeout);
    check(why == (timeout ? "0" : ""));
    check(be.events == (timeout ? "W2W0S2S0S1W1" : "W2W0W1"));
    std::rewind(log);
    char buf[1024];
    const std::string lines(buf, std::fread(buf, 1, sizeof buf, log));
    std::fclose(log);
    check(lines == (timeout ?
        "[vj] wait snapshot rank=2 rptr=100 wptr=100 gap=0 sig=0 phase=proposal pos=77 launches=11 epoch_end=8\n"
        "[vj] wait snapshot rank=0 rptr=42 wptr=55 gap=13 sig=1 phase=proposal pos=77 launches=12 epoch_end=9\n"
        "[vj] wait snapshot rank=1 rptr=4294967299 wptr=4294967300 gap=1 sig=-2 phase=proposal pos=77 launches=13 epoch_end=10\n" : ""));
}
#ifdef VJ_FORENSIC_HOST_RINGS
void failed_address(bool split) {
    vj::HashTables tables;
    std::string err;
    check(tables.load((std::filesystem::path(__FILE__).parent_path() / "data/engram_hash_tables.bin").string(), &err));
    char path[] = "forensic-row-XXXXXX";
    const int fd = ::mkstemp(path);
    check(fd >= 0 && ::ftruncate(fd, 16384) == 0 && ::close(fd) == 0);
    vj::TableSource src;
    src.path = path;
    src.layer_id = tables.layer_id(0);
    src.n_rows = 2;
    src.two_region = split;
    src.scale_offset = 4096;
    vj::T0Config cfg;
    cfg.force_pread = true;
    cfg.lru_bytes = 65536;
    cfg.io_fold_rows = {3}; // row 2 reaches the real address bounds check
    vj::T0Prefetcher reader;
    check(reader.open({src}, tables, cfg, &err));
    check(::unlink(path) == 0 && reader.using_lru());
    std::vector<uint32_t> ids(tables.n_layers() * tables.n_hash_cols(), 2);
    for (int attempt = 0; attempt < 2; ++attempt) {
        reader.submit_t0_prefetch_ids(ids.data(), 1);
        reader.await_layer_engram(src.layer_id);
        check(reader.last_error().find("outside table") != std::string::npos);
        check(reader.state() != vj::T0State::Ready && !reader.layer_complete_now(src.layer_id));
        check(!reader.layer_rows(src.layer_id, nullptr, nullptr, nullptr));
        check(reader.lru_size() == 0 && !reader.stats().lru_hits && !reader.stats().lru_puts);
    }
}
#endif
} // namespace

#ifdef VJ_FORENSIC_HOST_RINGS
namespace vegajet::kfd {
struct QueueStartupTest {
    static void run() {
        Device dev;
        dev.open_ = true;
        dev.active_compute_ranks_ = 2;
        dev.queues_.resize(2);
        AmdSignal sig[2]{};
        uint64_t cursor[2]{7, 9}, bell[2]{};
        AqlDispatchPacket packets[2][16]{};
        for (size_t t = 0; t < 2; ++t) {
            auto& q = dev.queues_[t];
            q.queue_active = true;
            q.read_ptr = q.write_ptr = &cursor[t];
            q.doorbell = &bell[t];
            q.completion_sig = &sig[t];
            q.ring_packets = 16;
            q.ring_guard.retune(16);
            q.ring_buf.host_ptr = packets[t];
            q.next_write_idx = q.kernarg_fence_end = cursor[t];
        }
        const uint32_t ranks[]{1, 0};
        size_t staged = 0;
        check(!dev.submit_group(ranks, 2, 1, [&](size_t i) {
            auto& q = dev.queues_[ranks[i]];
            q.staged_packets = 1;
            q.kernarg_fence_end = ++q.next_write_idx;
            q.completion_sig->value = 1;
            ++staged;
            return i == 0;
        }, true));
        check(staged == 2 && !bell[0] && !bell[1] && dev.queues_idle_preflight(false));
        check(dev.wait_idle(0, 0) && !Device::process_poisoned());
        // Each timeout permanently poisons its process. Exercise both an already
        // published chunk and a forced doorbell with a completed signal.
        for (bool forced : {false, true}) {
            const pid_t child = ::fork();
            check(child >= 0);
            if (!child) {
                auto& q = dev.queues_[0];
                uint64_t stalled = cursor[0] - 1;
                q.read_ptr = &stalled;
                if (forced) ++q.next_write_idx;
                check(sig[0].value == 0 && !Device::process_poisoned());
                check(!(forced ? dev.aql_guard_flush_and_drain(q, 0, 0) : dev.wait_chunk_complete(0, 0)));
                check(cursor[0] == q.next_write_idx && bell[0] == (forced ? cursor[0] - 1 : 0));
                check(dev.poisoned_ && Device::process_poisoned());
                ::_exit(0);
            }
            int status = 0;
            check(::waitpid(child, &status, 0) == child && WIFEXITED(status) && WEXITSTATUS(status) == 0);
        }
        sig[1].value = 1;
        check(!dev.wait_idle(1, 0) && dev.poisoned_ && Device::process_poisoned());
    }
};
} // namespace vegajet::kfd
#endif

int main() {
    missing_mappings();
    for (bool raw : {false, true}) {
        run(false, raw);
        run(true, raw);
    }
    vegajet::kfd::KfdAqlQueue inactive;
    vegajet::kfd::QueueSnapshot out{};
    check(!inactive.snapshot(out));
    inactive.queue_active = true;
    check(!inactive.snapshot(out));
#ifdef VJ_FORENSIC_HOST_RINGS
    failed_address(false);
    failed_address(true);
    vegajet::kfd::QueueStartupTest::run(); // sticky process poison: always last
    std::puts("PASS: invalid addresses never cached; rollback idle; chunk, forced drain and wait_idle timeouts quarantined");
#endif
    std::puts("PASS: first timeout captured all queues before peer drain; success captured none");
    return 0;
}
