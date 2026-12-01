// SPDX-License-Identifier: AGPL-3.0-only
// VJ-400 upload-lease checks: a CPU mock device copies every row asynchronously,
// so any host buffer released before its upload completed shows up either as a
// corrupted destination or (under -DVJ400_TSAN=ON) as a data race.
#include "core/load_upload.hpp"
#include "core/row_source.hpp"
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

using namespace vegajet;
using namespace vegajet::load;
namespace st = vegajet::status;
namespace tr = vegajet::transport;
using tr::Completion;

namespace {
void check(bool yes, const char* why) {
    if (!yes) throw std::runtime_error(why);
}
template <class F> void rejects(F f) {
    bool threw = false;
    try {
        f();
    } catch (const std::exception&) {
        threw = true;
    }
    check(threw, "expected refusal");
}
std::atomic<uint64_t> mock_issuer{1};

struct Rows {
    std::string path;
    int fd = -1;
    uint64_t row_bytes, rows;
    std::vector<uint8_t> bytes;
    Rows(const std::string& dir, uint64_t row, uint64_t count) : row_bytes(row), rows(count) {
        std::string name = dir + "/vj400-up-XXXXXX";
        std::vector<char> n(name.begin(), name.end());
        n.push_back(0);
        fd = mkstemp(n.data());
        if (fd < 0) throw std::runtime_error("fixture: mkstemp");
        path = n.data();
        bytes.resize(size_t(row * count));
        for (size_t i = 0; i < bytes.size(); ++i)
            bytes[i] = uint8_t((i * 131 + i / 4093) & 255);
        size_t written = 0;
        while (written < bytes.size()) {
            const auto count_written = write(fd, bytes.data() + written, bytes.size() - written);
            if (count_written < 0 && errno == EINTR) continue;
            check(count_written > 0, "fixture: write");
            written += size_t(count_written);
        }
        check(fsync(fd) == 0, "fixture: fsync");
    }
    ~Rows() {
        if (fd >= 0) close(fd);
        if (!path.empty()) unlink(path.c_str());
    }
    const uint8_t* row(uint64_t id) const { return bytes.data() + id * row_bytes; }
    bool matches(const uint8_t* dst, uint64_t id) const { return !std::memcmp(dst, row(id), size_t(row_bytes)); }
};
struct Destination {
    uint8_t* data = nullptr;
    explicit Destination(size_t bytes, size_t align = 64)
        : data(static_cast<uint8_t*>(std::aligned_alloc(align, bytes))) {
        if (!data) throw std::runtime_error("destination: aligned_alloc");
    }
    ~Destination() { std::free(data); }
    Destination(const Destination&) = delete;
    Destination& operator=(const Destination&) = delete;
    tr::DeviceBuffer buffer(size_t bytes, size_t align = 64) const {
        return {tr::host_device, reinterpret_cast<uintptr_t>(data), bytes, tr::DType::U8,
                align,           tr::AddressKind::VirtualAddress};
    }
};

// Async loopback device: bounded queue, optional gate, injectable submit/wait faults.
class MockDevice final : public tr::Transport {
  public:
    struct Shared {
        std::atomic<uint64_t> completed{0}, rejected{0};
    };

    MockDevice(size_t queue, std::shared_ptr<Shared> shared, int delay_us = 150)
        : issuer_(mock_issuer.fetch_add(1)), queue_(queue), shared_(std::move(shared)), delay_us_(delay_us),
          thread_([this] { run(); }) {}
    ~MockDevice() override {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        cv_.notify_all();
        thread_.join();
    }
    tr::Kind kind() const override { return tr::Kind::Loopback; }
    size_t rank_count() const override { return 1; }
    tr::Capabilities capabilities(int32_t, int32_t) const override { return {}; }
    void hold(bool yes) {
        std::lock_guard<std::mutex> lock(mutex_);
        hold_ = yes;
        cv_.notify_all();
    }
    void fail_next(uint64_t count) {
        std::lock_guard<std::mutex> lock(mutex_);
        fail_ = count;
    }
    void reject_next(uint64_t count) {
        std::lock_guard<std::mutex> lock(mutex_);
        reject_ = count;
    }

    tr::Submission submit(const tr::Operation& op) override {
        const auto* copy = std::get_if<tr::Copy>(&op);
        std::lock_guard<std::mutex> lock(mutex_);
        if (reject_) {
            --reject_;
            return {{}, {st::ErrorCode::InvalidInput, "mock: injected submit refusal"}};
        }
        if (!copy || !copy->bytes || copy->destination.bytes < copy->bytes || !copy->destination.address ||
            !copy->source.address)
            return {{}, {st::ErrorCode::InvalidInput, "mock: malformed copy"}};
        if (jobs_.size() >= queue_) return {{}, {st::ErrorCode::Busy, "mock: queue full"}};
        Job job;
        job.ticket = {next_++, issuer_};
        job.src = reinterpret_cast<const uint8_t*>(copy->source.address);
        job.dst = reinterpret_cast<uint8_t*>(copy->destination.address);
        job.bytes = size_t(copy->bytes);
        jobs_.push_back(job);
        cv_.notify_all();
        return {job.ticket, {}};
    }
    tr::WaitStatus wait(tr::Ticket ticket, tr::Timeout timeout) override {
        std::unique_lock<std::mutex> lock(mutex_);
        if (ticket.issuer != issuer_ || !ticket.value)
            return {Completion::Failed, {st::ErrorCode::InvalidInput, "mock: foreign ticket"}};
        const auto done = [&] { return results_.count(ticket.value) != 0; };
        if (timeout == tr::Timeout::zero()) {
            if (!done()) return {Completion::Pending, {}};
        } else if (timeout == tr::Timeout::max()) {
            cv_.wait(lock, done);
        } else if (!cv_.wait_for(lock, timeout, done)) {
            return {Completion::Pending, {st::ErrorCode::Timeout, "mock: still copying"}};
        }
        return results_.at(ticket.value);
    }

  private:
    struct Job {
        tr::Ticket ticket;
        const uint8_t* src = nullptr;
        uint8_t* dst = nullptr;
        size_t bytes = 0;
    };
    void run() {
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return stop_ || (!hold_ && !jobs_.empty()); });
                if (stop_) return;
                job = jobs_.front();
                jobs_.pop_front();
            }
            std::this_thread::sleep_for(std::chrono::microseconds(delay_us_));
            tr::WaitStatus result;
            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (fail_) {
                    --fail_;
                    result = {Completion::Failed, {st::ErrorCode::ExecutionFailed, "mock: injected copy failure"}};
                }
            }
            if (!result.error) {
                std::memcpy(job.dst, job.src, job.bytes);
                result = {Completion::Complete, {}};
            }
            {
                std::lock_guard<std::mutex> lock(mutex_);
                ++shared_->completed;
                results_[job.ticket.value] = result;
                cv_.notify_all();
            }
        }
    }
    const uint64_t issuer_;
    const size_t queue_;
    std::shared_ptr<Shared> shared_;
    const int delay_us_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::deque<Job> jobs_;
    std::map<uint64_t, tr::WaitStatus> results_;
    uint64_t next_ = 1, fail_ = 0, reject_ = 0;
    bool hold_ = false, stop_ = false;
    std::thread thread_;
};

std::unique_ptr<WeightLoader> open_loader(const Rows& rows, uint32_t slots) {
    LoaderOptions o;
    o.slots = slots;
    o.iodepth = slots;
    o.queue_capacity = 16;
    o.io.simulate_unavailable = true;
    return std::make_unique<WeightLoader>(
        std::make_unique<RowSource>(rows.path, rows.row_bytes, rows.rows, SourceMode::Direct), o);
}

tr::WaitStatus wait_max(UploadQueue& queue, UploadLease lease) {
    return queue.wait(lease, tr::Timeout::max());
}

void round_trip(const std::string& dir) {
    Rows rows(dir, 4096, 8);
    auto shared = std::make_shared<MockDevice::Shared>();
    UploadQueue queue(open_loader(rows, 2), std::make_unique<MockDevice>(4, shared), 4);
    std::vector<std::unique_ptr<Destination>> dst;
    for (uint64_t i = 0; i < 8; ++i)
        dst.push_back(std::make_unique<Destination>(4096));
    for (uint64_t id : {7ull, 0ull, 3ull, 3ull, 1ull, 6ull, 2ull, 5ull, 4ull}) {
        const auto submitted = queue.submit(id, dst[size_t(id)]->buffer(4096));
        check(!submitted.error, "upload submit refused");
        const auto status = wait_max(queue, submitted.lease);
        check(status.completion == Completion::Complete && !status.error, "upload did not complete");
        check(rows.matches(dst[size_t(id)]->data, id), "uploaded bytes differ from the file");
        check(!queue.release(submitted.lease), "release refused");
    }
    const auto stats = queue.stats();
    check(stats.submitted == 9 && stats.completed == 9 && !stats.failed && !stats.rejected, "upload accounting");
    check(stats.completed_bytes == 9 * 4096 && stats.submitted_bytes == 9 * 4096, "upload byte accounting");
    check(stats.in_flight == 0 && stats.peak_in_flight <= 4, "upload in-flight bound");
    const auto loaded = queue.load_stats();
    check(loaded.reads + loaded.hits == 9 && loaded.hits >= 1, "loader hit/miss accounting");
    check(loaded.peak_in_flight <= 2 && loaded.bytes == loaded.reads * 4096, "loader accounting under the queue");
    check(shared->completed == 9, "device did not copy every row");
    std::cout << "upload round trip rows=8 slots=2 reads=" << loaded.reads << " PASS\n";
}

void lease_ordering(const std::string& dir) {
    Rows rows(dir, 4096, 4);
    auto shared = std::make_shared<MockDevice::Shared>();
    auto device = std::make_unique<MockDevice>(1, shared);
    auto* mock = device.get();
    UploadQueue queue(open_loader(rows, 1), std::move(device), 1);
    std::vector<std::unique_ptr<Destination>> dst;
    for (uint64_t i = 0; i < 4; ++i)
        dst.push_back(std::make_unique<Destination>(4096));
    mock->hold(true);
    const auto first = queue.submit(0, dst[0]->buffer(4096));
    check(!first.error, "held submit refused");
    // The only host slot is leased: a second upload must be refused, not queue.
    const auto blocked = queue.submit(1, dst[1]->buffer(4096));
    check(blocked.error.code == st::ErrorCode::Busy, "held lease did not bound the loader");
    check(queue.stats().rejected == 1 && queue.stats().in_flight == 1, "refusal accounting");
    // Pending is not cancellation: the lease and the row stay borrowed.
    const auto pending = queue.wait(first.lease, tr::Timeout::zero());
    check(pending.completion == Completion::Pending, "held upload reported terminal");
    check(queue.release(first.lease).code == st::ErrorCode::Busy, "release during upload accepted");
    mock->hold(false);
    const auto done = wait_max(queue, first.lease);
    check(done.completion == Completion::Complete, "held upload failed");
    check(rows.matches(dst[0]->data, 0), "held upload bytes");
    const auto again = queue.wait(first.lease, tr::Timeout::zero());
    check(again.completion == Completion::Complete, "terminal wait not repeatable");
    check(!queue.release(first.lease), "release after completion refused");
    check(queue.release(first.lease).code == st::ErrorCode::InvalidInput, "double release accepted");
    // Reuse is now legal: the same slot carries a fresh generation.
    const auto second = queue.submit(1, dst[1]->buffer(4096));
    check(!second.error, "post-release submit refused");
    check(second.lease.index == first.lease.index && second.lease.generation != first.lease.generation,
          "slot generation did not advance");
    check(queue.wait(first.lease, tr::Timeout::zero()).completion == Completion::Failed, "stale lease waited");
    check(queue.release(first.lease).code == st::ErrorCode::InvalidInput, "stale lease released");
    check(wait_max(queue, second.lease).completion == Completion::Complete, "second upload failed");
    check(rows.matches(dst[1]->data, 1), "second upload bytes");
    check(!queue.release(second.lease), "second release refused");
    std::cout << "lease ordering: held lease blocks, generations advance PASS\n";
}

void errors(const std::string& dir) {
    Rows rows(dir, 4096, 4);
    auto shared = std::make_shared<MockDevice::Shared>();
    auto device = std::make_unique<MockDevice>(2, shared);
    auto* mock = device.get();
    UploadQueue queue(open_loader(rows, 1), std::move(device), 2);
    Destination dst(4096);
    // Destination validation is refused before any loader work.
    auto bad = dst.buffer(4096);
    bad.bytes = 4095;
    check(queue.submit(0, bad).error.code == st::ErrorCode::InvalidInput, "short destination accepted");
    auto handle = dst.buffer(4096);
    handle.address_kind = tr::AddressKind::RegisteredHandle;
    check(queue.submit(0, handle).error.code == st::ErrorCode::InvalidInput, "opaque destination accepted");
    auto misaligned = dst.buffer(4096);
    misaligned.address += 3;
    check(queue.submit(0, misaligned).error.code == st::ErrorCode::InvalidInput, "misaligned destination accepted");
    check(queue.submit(4, dst.buffer(4096)).error.code == st::ErrorCode::InvalidInput, "row out of range accepted");
    // Device submit refusal: no in-flight state, the host lease is given back.
    mock->reject_next(1);
    check(queue.submit(0, dst.buffer(4096)).error.code == st::ErrorCode::InvalidInput, "device refusal lost");
    const auto after_reject = queue.submit(1, dst.buffer(4096));
    check(!after_reject.error, "lease leaked after submit refusal");
    check(wait_max(queue, after_reject.lease).completion == Completion::Complete, "upload after refusal failed");
    check(!queue.release(after_reject.lease), "release after submit refusal");
    // Asynchronous failure is terminal, propagates the device message and frees storage.
    mock->fail_next(1);
    const auto failing = queue.submit(2, dst.buffer(4096));
    check(!failing.error, "failing submit refused");
    const auto failed = wait_max(queue, failing.lease);
    check(failed.completion == Completion::Failed && !failed.error.message.empty(), "device failure lost");
    check(queue.stats().failed == 1 && queue.stats().failed_bytes == 4096, "failure accounting");
    check(!queue.release(failing.lease), "failed slot not releasable");
    const auto recovery = queue.submit(3, dst.buffer(4096));
    check(!recovery.error, "lease leaked after failure");
    check(wait_max(queue, recovery.lease).completion == Completion::Complete, "recovery upload failed");
    std::cout << "upload refusal/failure propagation and lease recovery PASS\n";
}

void concurrent(const std::string& dir) {
    Rows rows(dir, 4096, 8);
    auto shared = std::make_shared<MockDevice::Shared>();
    UploadQueue queue(open_loader(rows, 2), std::make_unique<MockDevice>(6, shared, 40), 6);
    constexpr uint64_t threads = 4, iterations = 60;
    std::atomic<uint64_t> corruption{0}, busy{0};
    std::vector<std::thread> workers;
    for (uint64_t t = 0; t < threads; ++t) {
        workers.emplace_back([&, t] {
            for (uint64_t i = 0; i < iterations; ++i) {
                const uint64_t id = (i * 5 + t * 3) % 8;
                Destination dst(4096);
                UploadSubmission submitted;
                for (uint64_t attempt = 0; attempt < 1000; ++attempt) {
                    submitted = queue.submit(id, dst.buffer(4096));
                    if (!submitted.error) break;
                    if (submitted.error.code != st::ErrorCode::Busy) {
                        ++corruption;
                        return;
                    }
                    ++busy;
                    std::this_thread::sleep_for(std::chrono::microseconds(200));
                }
                if (submitted.error) {
                    ++corruption;
                    return;
                }
                const auto done = wait_max(queue, submitted.lease);
                if (done.completion != Completion::Complete || done.error) {
                    ++corruption;
                    return;
                }
                if (!rows.matches(dst.data, id)) ++corruption;
                if (queue.release(submitted.lease).code != st::ErrorCode::None) ++corruption;
            }
        });
    }
    for (auto& worker : workers)
        worker.join();
    check(corruption == 0, "concurrent upload corrupted a destination or lease");
    const auto stats = queue.stats();
    check(stats.submitted == threads * iterations && stats.completed == threads * iterations && !stats.failed,
          "concurrent upload accounting");
    check(stats.completed_bytes == threads * iterations * 4096, "concurrent byte accounting");
    check(stats.in_flight == 0 && stats.peak_in_flight <= 6, "concurrent in-flight bound");
    check(queue.load_stats().peak_in_flight <= 2 && queue.load_stats().errors == 0, "concurrent loader bound");
    std::cout << "concurrent uploads=" << threads * iterations << " retries=" << busy.load()
              << " peak_in_flight=" << stats.peak_in_flight << " PASS\n";
}

void destruction_drains(const std::string& dir) {
    Rows rows(dir, 4096, 2);
    auto shared = std::make_shared<MockDevice::Shared>();
    Destination dst(4096);
    {
        UploadQueue queue(open_loader(rows, 2), std::make_unique<MockDevice>(2, shared), 2);
        for (uint64_t id : {0ull, 1ull})
            check(!queue.submit(id, dst.buffer(4096)).error, "drain submit refused");
    }
    check(shared->completed == 2, "destroying the queue abandoned an accepted upload");
    std::cout << "destruction drains accepted uploads PASS\n";
}
} // namespace

int main(int argc, char** argv) {
    try {
        check(argc >= 2, "usage: test_vj400_upload fixture-directory");
        round_trip(argv[1]);
        lease_ordering(argv[1]);
        errors(argv[1]);
        concurrent(argv[1]);
        destruction_drains(argv[1]);
        std::cout << "VJ-400 upload lease checks PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
