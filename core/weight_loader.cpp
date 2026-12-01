// SPDX-License-Identifier: AGPL-3.0-only
#include "core/weight_loader.hpp"
#include <algorithm>
#include <atomic>
#include <limits>
#include <stdexcept>

namespace vegajet::load {
namespace {
std::atomic<uint64_t> next_issuer{1};
size_t rounded_stride(size_t bytes) {
    if (!bytes || bytes > size_t(INT32_MAX) - 4095) throw std::invalid_argument("arena: slot size");
    return (bytes + 4095) & ~size_t(4095);
}
size_t arena_bytes(size_t bytes, uint32_t slots) {
    if (!slots || slots > 65535 || bytes > std::numeric_limits<size_t>::max() / slots)
        throw std::invalid_argument("arena: invalid/overflowing fixed slots");
    return bytes * slots;
}
size_t source_stride(const std::unique_ptr<RowSource>& source) {
    if (!source) throw std::invalid_argument("loader: null source");
    return source->slot_bytes();
}
}
RegisteredArena::RegisteredArena(size_t bytes, uint32_t slots, bool pin)
    : stride_(rounded_stride(bytes)), slots_(slots), memory_(arena_bytes(stride_, slots), -1, pin) {
    // Register once in roughly 2 MiB regions, never splitting a slot. Every
    // single-row request therefore qualifies for the existing READ_FIXED path.
    const uint32_t per_region = uint32_t(std::max<size_t>(1, offload::huge_bytes / stride_));
    for (uint32_t i = 0; i < slots_;) {
        const uint32_t n = std::min(per_region, slots_ - i);
        regions_.push_back({slot(i), stride_ * n});
        i += n;
    }
}
void* RegisteredArena::slot(uint32_t index) const {
    if (index >= slots_) throw std::out_of_range("arena: slot index");
    return static_cast<uint8_t*>(memory_.data()) + stride_ * index;
}
WeightLoader::WeightLoader(std::unique_ptr<RowSource> source, LoaderOptions options)
    : source_(std::move(source)), options_(options),
      arena_(source_stride(source_), options.slots, options.pin), slots_(options.slots),
      issuer_(next_issuer.fetch_add(1)) {
    if (!options.iodepth || options.iodepth > 128 || !options.queue_capacity || options.queue_capacity > 65535)
        throw std::invalid_argument("loader: invalid I/O depth or bounded queue");
    options_.iodepth = std::min(options_.iodepth, options_.slots);
    if (!source_->mapped()) {
        auto io = options.io;
        io.entries = options_.iodepth;
        io.registered_buffers = arena_.regions();
        io_ = std::make_unique<prefetch::IoUringBackend>(std::move(io));
    }
    resident_.reserve(options_.slots);
    completions_.reserve(options_.slots);
}
WeightLoader::~WeightLoader() {
    // IoUringBackend drains accepted requests on destruction; do not free the
    // registered memory or file descriptors until its ring has gone away.
    io_.reset();
}
uint64_t WeightLoader::registered_bytes() const {
    uint64_t bytes = 0;
    if (registered()) for (const auto& region : arena_.regions()) bytes += region.iov_len;
    return bytes;
}
const char* WeightLoader::backend_name() const { return io_ ? io_->name() : "mmap"; }
prefetch::IoUringStats WeightLoader::io_stats() const { return io_ ? io_->stats() : prefetch::IoUringStats{}; }
int WeightLoader::available() const {
    int oldest = -1;
    for (uint32_t i = 0; i < slots_.size(); ++i) {
        if (slots_[i].leased) continue;
        if (slots_[i].state == State::Empty) return int(i);
        if (slots_[i].state != State::Reading && (oldest < 0 || slots_[i].age < slots_[size_t(oldest)].age))
            oldest = int(i);
    }
    return oldest;
}
void WeightLoader::issue(uint64_t row, uint32_t index, bool prefetched, std::vector<prefetch::ReadOp>* batch) {
    auto& s = slots_[index];
    if (s.state != State::Empty) { resident_.erase(s.row); ++stats_.evictions; }
    s = Slot{};
    s.row = row; s.age = ++clock_; s.prefetched = prefetched;
    s.read = source_->prepare(row, arena_.slot(index), index);
    s.state = State::Reading;
    resident_[row] = index;
    ++stats_.reads; ++in_flight_;
    stats_.peak_in_flight = std::max(stats_.peak_in_flight, in_flight_);
    if (source_->mapped()) complete(index, source_->mapped_read(s.read));
    else if (batch) batch->push_back(s.read.op);
    else io_->submit({s.read.op});
}
void WeightLoader::complete(uint32_t index, int64_t result) {
    auto& s = slots_.at(index);
    if (s.state != State::Reading) throw std::logic_error("loader: duplicate completion");
    --in_flight_;
    if (source_->finish(s.read, result, &s.error)) {
        s.state = State::Ready;
        stats_.bytes += source_->row_bytes();
    } else { s.state = State::Failed; ++stats_.errors; }
}
void WeightLoader::reap(int wait_ms) {
    if (!io_ || !in_flight_) return;
    completions_.clear();
    io_->reap(completions_, wait_ms);
    for (const auto& c : completions_) complete(uint32_t(c.user_data), c.result);
}
void WeightLoader::pump() {
    std::vector<prefetch::ReadOp> batch;
    batch.reserve(options_.iodepth);
    while (!queue_.empty() && in_flight_ < options_.iodepth) {
        const int index = available();
        if (index < 0) break;
        const uint64_t row = queue_.front(); queue_.pop_front();
        if (!resident_.count(row)) issue(row, uint32_t(index), true, &batch);
    }
    if (!batch.empty()) io_->submit(std::move(batch));
}
size_t WeightLoader::prefetch(const uint64_t* rows, size_t count) {
    if (count && !rows) throw std::invalid_argument("loader: null prefetch list");
    // Validate before changing state; never partially accept a malformed trace.
    for (size_t i = 0; i < count; ++i)
        if (rows[i] >= source_->rows()) throw std::out_of_range("loader: prefetch row");
    size_t accepted = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto row = rows[i];
        if (resident_.count(row) || std::find(queue_.begin(), queue_.end(), row) != queue_.end()) continue;
        if (queue_.size() == options_.queue_capacity) { ++stats_.dropped; continue; }
        queue_.push_back(row); ++accepted; ++stats_.queued;
        stats_.peak_queue = std::max(stats_.peak_queue, uint32_t(queue_.size()));
    }
    pump();
    return accepted;
}
void WeightLoader::poll() { reap(0); pump(); }
void WeightLoader::wait_idle() {
    while (in_flight_ || !queue_.empty()) {
        pump();
        if (!in_flight_ && !queue_.empty() && available() < 0) throw LoaderBusy();
        reap(10);
    }
}
RowView WeightLoader::fetch(uint64_t row) {
    if (row >= source_->rows()) throw std::out_of_range("loader: fetch row");
    auto found = resident_.find(row);
    if (found != resident_.end() && slots_[found->second].state == State::Ready) {
        ++stats_.hits;
        auto& s = slots_[found->second];
        if (s.prefetched) { ++stats_.prefetch_hits; s.prefetched = false; }
    } else ++stats_.misses;
    // Demand outranks speculative reads. Do not pump the queue while waiting:
    // that could evict the demanded completion before returning its view.
    queue_.erase(std::remove(queue_.begin(), queue_.end(), row), queue_.end());
    if (found == resident_.end()) {
        while (in_flight_ >= options_.iodepth || available() < 0) {
            if (!in_flight_) throw LoaderBusy();
            reap(10);
        }
        issue(row, uint32_t(available()), false);
    }
    const uint32_t index = resident_.at(row);
    while (slots_[index].state == State::Reading) reap(10);
    auto& s = slots_[index];
    if (s.state != State::Ready) throw std::runtime_error(s.error);
    s.age = ++clock_;
    return {s.read.data, size_t(source_->row_bytes())};
}
RowLease WeightLoader::lease(uint64_t row) {
    if (generation_ == UINT64_MAX) throw std::overflow_error("loader: lease generation exhausted");
    const auto found = resident_.find(row);
    if (found != resident_.end() && slots_[found->second].leased) throw LoaderBusy();
    const auto view = fetch(row);
    const auto index = resident_.at(row);
    auto& slot = slots_[index];
    slot.leased = true;
    slot.generation = ++generation_;
    return {index, slot.generation, issuer_, view};
}
bool WeightLoader::release(RowLease lease) {
    if (lease.issuer != issuer_ || !lease.generation || lease.index >= slots_.size()) return false;
    auto& slot = slots_[lease.index];
    if (!slot.leased || slot.generation != lease.generation) return false;
    slot.leased = false;
    return true;
}
} // namespace vegajet::load
