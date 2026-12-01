// SPDX-License-Identifier: AGPL-3.0-only
#include "core/load_upload.hpp"
#include <algorithm>
#include <atomic>
#include <thread>

namespace vegajet::load {
namespace {
std::atomic<uint64_t> next_issuer{1};
using status::ErrorCode;
using transport::Completion;
status::Error invalid() {
    return {ErrorCode::InvalidInput, "upload: invalid/stale/foreign lease"};
}
} // namespace
UploadQueue::UploadQueue(std::unique_ptr<WeightLoader> loader, std::unique_ptr<transport::Transport> device,
                         size_t capacity)
    : loader_(std::move(loader)), device_(std::move(device)), entries_(capacity), issuer_(next_issuer.fetch_add(1)) {
    if (!loader_ || !device_ || !capacity || capacity > 65535)
        throw std::invalid_argument("upload: invalid loader/device/capacity");
}
UploadQueue::~UploadQueue() {
    for (auto& e : entries_) {
        while (e.state == State::InFlight) {
            wait_locked(e, transport::Timeout::max());
            // A timeout/exception is never cancellation. An adapter that cannot
            // drain must not let us unmap storage still borrowed by its device.
            if (e.state == State::InFlight) std::this_thread::yield();
        }
    }
}
UploadQueue::Entry* UploadQueue::entry(UploadLease token) {
    if (token.issuer != issuer_ || !token.generation || token.index >= entries_.size()) return nullptr;
    auto& e = entries_[token.index];
    return e.state != State::Free && e.generation == token.generation ? &e : nullptr;
}
UploadSubmission UploadQueue::submit(uint64_t row, transport::DeviceBuffer dst) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto reject = [&](status::Error error) {
        ++stats_.rejected;
        return UploadSubmission{{}, std::move(error)};
    };
    const auto bytes = loader_->source().row_bytes();
    if (row >= loader_->source().rows() || !dst.address || dst.bytes < bytes ||
        dst.address_kind != transport::AddressKind::VirtualAddress || dst.address > UINT64_MAX - bytes ||
        !dst.alignment_bytes || (dst.alignment_bytes & (dst.alignment_bytes - 1)) || dst.address % dst.alignment_bytes)
        return reject({ErrorCode::InvalidInput, "upload: row/destination bounds"});
    auto it = std::find_if(entries_.begin(), entries_.end(), [](const auto& e) { return e.state == State::Free; });
    if (it == entries_.end()) return reject({ErrorCode::Busy, "upload: bounded queue full"});
    if (generation_ == UINT64_MAX) return reject({ErrorCode::ExecutionFailed, "upload: generation exhausted"});
    RowLease host;
    try {
        host = loader_->lease(row);
    } catch (const LoaderBusy& e) {
        return reject({ErrorCode::Busy, e.what()});
    } catch (const std::exception& e) {
        return reject({ErrorCode::ExecutionFailed, e.what()});
    }
    transport::DeviceBuffer src{transport::host_device,
                                reinterpret_cast<uintptr_t>(host.view.data),
                                bytes,
                                transport::DType::U8,
                                1,
                                transport::AddressKind::VirtualAddress};
    transport::Submission submitted;
    try {
        submitted = device_->submit(transport::Copy{
            src, dst, 0, 0, bytes,
            dst.device_index == transport::host_device ? transport::CopyKind::H2H : transport::CopyKind::H2D, 0, 0});
    } catch (const std::exception& e) {
        // Transport's submit contract forbids accepting work then throwing.
        loader_->release(host);
        return reject({ErrorCode::ExecutionFailed, e.what()});
    }
    if (submitted.error || !submitted.ticket.value || !submitted.ticket.issuer) {
        loader_->release(host);
        return reject(submitted.error ? submitted.error
                                      : status::Error{ErrorCode::ExecutionFailed, "upload: invalid device ticket"});
    }
    it->state = State::InFlight;
    it->generation = ++generation_;
    it->row = host;
    it->ticket = submitted.ticket;
    it->result = {};
    ++stats_.submitted;
    stats_.submitted_bytes += bytes;
    ++stats_.in_flight;
    stats_.peak_in_flight = std::max(stats_.peak_in_flight, stats_.in_flight);
    return {{size_t(it - entries_.begin()), it->generation, issuer_}, {}};
}
transport::WaitStatus UploadQueue::wait_locked(Entry& e, transport::Timeout timeout) {
    if (e.state == State::Terminal) return e.result;
    transport::WaitStatus result;
    try {
        result = device_->wait(e.ticket, timeout);
    } catch (const std::exception& error) {
        return {Completion::Pending, {ErrorCode::ExecutionFailed, error.what()}};
    }
    if (result.completion == Completion::Pending) return result;
    if (result.completion == Completion::Complete && result.error) result.completion = Completion::Failed;
    if (result.completion == Completion::Failed && !result.error)
        result.error = {ErrorCode::ExecutionFailed, "upload: device failed without diagnostic"};
    if (!loader_->release(e.row)) std::terminate(); // private lease corruption
    --stats_.in_flight;
    if (result.completion == Completion::Complete) {
        ++stats_.completed;
        stats_.completed_bytes += e.row.view.bytes;
    } else {
        ++stats_.failed;
        stats_.failed_bytes += e.row.view.bytes;
    }
    e.state = State::Terminal;
    e.result = result;
    return result;
}
transport::WaitStatus UploadQueue::wait(UploadLease token, transport::Timeout timeout) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto e = entry(token);
    if (!e || timeout < transport::Timeout::zero()) return {Completion::Failed, invalid()};
    return wait_locked(*e, timeout);
}
status::Error UploadQueue::release(UploadLease token) {
    std::lock_guard<std::mutex> lock(mutex_);
    auto e = entry(token);
    if (!e) return invalid();
    if (e->state == State::InFlight) return {ErrorCode::Busy, "upload: device still borrows host storage"};
    e->state = State::Free;
    return {};
}
UploadStats UploadQueue::stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stats_;
}
LoadStats UploadQueue::load_stats() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return loader_->stats();
}
} // namespace vegajet::load
