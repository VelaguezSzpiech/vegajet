// SPDX-License-Identifier: AGPL-3.0-only
#include "core/transport/xgmi_peer.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <set>
#include <stdexcept>

namespace vegajet::transport::xgmi {
namespace {
using status::Error;
using status::ErrorCode;
Error invalid(const char* message) { return {ErrorCode::InvalidInput, message}; }
Error failed(const char* message) { return {ErrorCode::ExecutionFailed, message}; }
WaitStatus pending() { return {Completion::Pending, {ErrorCode::Timeout, "Work pending"}}; }
uint64_t issuer() {
    static std::atomic<uint64_t> next{1};
    uint64_t value = next.load();
    for (;;) {
        if (value == UINT64_MAX) throw std::overflow_error("Transport issuer exhausted");
        if (next.compare_exchange_weak(value, value + 1)) return value;
    }
}
uint64_t width(DType dtype) {
    if (dtype == DType::F32 || dtype == DType::U32) return 4;
    if (dtype == DType::F16 || dtype == DType::BF16) return 2;
    if (dtype == DType::U8 || dtype == DType::I8) return 1;
    return 0;
}
bool descriptor(const DeviceBuffer& b) {
    return b.device_index >= 0 && b.address_kind == AddressKind::VirtualAddress && b.address && b.bytes &&
           b.bytes <= UINT64_MAX - b.address && b.alignment_bytes &&
           !(b.alignment_bytes & (b.alignment_bytes - 1)) && b.address % b.alignment_bytes == 0;
}
bool range(const DeviceBuffer& b, uint64_t offset, uint64_t bytes) {
    return offset <= b.bytes && bytes <= b.bytes - offset;
}
bool overlap(const DeviceBuffer& a, const DeviceBuffer& b) {
    return a.address < b.address + b.bytes && b.address < a.address + a.bytes;
}
Error safe_unmap(KfdOps& ops, uint64_t handle, const std::vector<uint32_t>& ids) {
    try { return ops.unmap(handle, ids); }
    catch (const std::exception& e) { return failed(e.what()); }
    catch (...) { return failed("Unmap threw"); }
}
} // namespace
PeerGroup::PeerGroup(Topology topology, Kind selection, std::vector<Region> regions, KfdOps& ops)
    : topology_(std::move(topology)), selection_(selection), regions_(std::move(regions)), ops_(ops) {
    if (selection != Kind::Xgmi && selection != Kind::Bar0P2p) throw std::invalid_argument("Explicit peer kind required");
    ring_ = topology_.ring(selection == Kind::Xgmi ? hw::LinkKind::Xgmi : hw::LinkKind::Pcie);
    if (ring_.empty() || regions_.size() != topology_.nodes.size()) throw std::invalid_argument("No usable peer ring");
    std::set<uint64_t> handles;
    std::vector<DeviceBuffer> allocations;
    std::vector<uint32_t> ids;
    for (size_t i = 0; i < regions_.size(); ++i) {
        const auto& r = regions_[i];
        if (!descriptor(r.payload) || !descriptor(r.scratch) || r.payload.device_index != static_cast<int32_t>(i) ||
            r.scratch.device_index != static_cast<int32_t>(i) || r.scratch.bytes < r.payload.bytes || r.scratch.address % 4 ||
            !r.payload_handle || !r.scratch_handle || !handles.insert(r.payload_handle).second ||
            !handles.insert(r.scratch_handle).second) throw std::invalid_argument("Invalid borrowed peer region");
        for (const auto& b : {r.payload, r.scratch}) {
            for (const auto& prior : allocations) if (overlap(b, prior)) throw std::invalid_argument("Aliased peer allocations");
            allocations.push_back(b);
        }
        ids.push_back(topology_.nodes[i].gpu_id);
    }
    // Reserve all bookkeeping before mapping so allocation failure cannot lose a mapping.
    mappings_.reserve(allocations.size());
    issued_.resize(regions_.size());
    collective_.resize(regions_.size());
    collective_work_.resize(regions_.size(), nullptr);
    try {
        for (const auto& r : regions_) for (uint64_t h : {r.payload_handle, r.scratch_handle}) {
            Mapping mapping{h, ids};
            size_t success = 0;
            Error error;
            try { error = ops_.map(h, ids, success); }
            catch (...) {
                // The seam requires n_success even when map throws.
                mapping.ids.resize(std::min(success, ids.size()));
                if (!mapping.ids.empty()) mappings_.push_back(std::move(mapping));
                throw;
            }
            if (success > ids.size()) {
                mappings_.push_back(std::move(mapping));
                throw std::runtime_error("Invalid map success count");
            }
            mapping.ids.resize(success);
            if (success) mappings_.push_back(std::move(mapping));
            if (error || success != ids.size()) throw std::runtime_error("Peer map failed or partially mapped");
        }
    } catch (...) {
        bool rollback_failed = false;
        for (auto it = mappings_.rbegin(); it != mappings_.rend(); ++it)
            if (safe_unmap(ops_, it->handle, it->ids)) rollback_failed = true;
        if (rollback_failed) throw std::runtime_error("Peer mapping rollback failed; retain allocations and recover mappings");
        throw;
    }
}
PeerGroup::~PeerGroup() { (void)close(); } // Caller must explicitly close and check before freeing borrowed storage.
Error PeerGroup::close() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (pending_copies_) return {ErrorCode::Busy, "Copies not drained"};
    for (const auto* w : collective_work_) if (w) return {ErrorCode::Busy, "Collective not drained"};
    closing_ = true; // A partially unmapped group may only retry teardown.
    for (auto it = mappings_.begin(); it != mappings_.end();) {
        auto error = safe_unmap(ops_, it->handle, it->ids);
        if (error) return error;
        it = mappings_.erase(it);
    }
    closed_ = true;
    return {};
}
std::unique_ptr<PeerTransport> PeerGroup::rank(size_t ordinal) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closing_ || ordinal >= regions_.size() || issued_[ordinal]) throw std::invalid_argument("Invalid or duplicate rank");
    auto result = std::unique_ptr<PeerTransport>(new PeerTransport(shared_from_this(), ordinal));
    issued_[ordinal] = true;
    return result;
}
Error PeerGroup::validate(const Operation& operation, size_t rank) const {
    auto valid_buffer = [&](const DeviceBuffer& b) {
        if (!descriptor(b) || static_cast<size_t>(b.device_index) >= regions_.size()) return false;
        const auto& base = regions_[static_cast<size_t>(b.device_index)].payload;
        return b.address >= base.address && b.address - base.address <= base.bytes &&
               b.bytes <= base.bytes - (b.address - base.address);
    };
    if (closing_) return invalid("Peer group closing or closed");
    if (const auto* c = std::get_if<Copy>(&operation)) {
        if (!valid_buffer(c->source) || !valid_buffer(c->destination) || c->source.dtype != c->destination.dtype ||
            !range(c->source, c->source_offset_bytes, c->bytes) || !range(c->destination, c->destination_offset_bytes, c->bytes))
            return invalid("Invalid copy buffer or extent");
        if (!width(c->source.dtype)) return {ErrorCode::Unsupported, "Packed or unknown copy dtype"};
        if (c->source_rank != static_cast<uint32_t>(c->source.device_index) ||
            c->destination_rank != static_cast<uint32_t>(c->destination.device_index) || c->source_rank != rank)
            return invalid("Copy rank/device roles do not match");
        const bool same = c->source.device_index == c->destination.device_index;
        if ((same && c->kind != CopyKind::D2D) || (!same && c->kind != CopyKind::Peer)) return invalid("Invalid copy kind");
        if (!same) {
            const auto expected = selection_ == Kind::Xgmi ? hw::LinkKind::Xgmi : hw::LinkKind::Pcie;
            if (topology_.peers[c->source_rank][c->destination_rank].link.kind != expected)
                return {ErrorCode::Unsupported, "No selected directional peer link"};
        }
        auto a = c->source, b = c->destination;
        a.address += c->source_offset_bytes; a.bytes = c->bytes;
        b.address += c->destination_offset_bytes; b.bytes = c->bytes;
        if (c->bytes && overlap(a, b)) return invalid("Overlapping copy");
        return {};
    }
    const auto& a = std::get<AllReduce>(operation);
    if (a.buffer.dtype != DType::F32 && a.buffer.dtype != DType::F16)
        return {ErrorCode::Unsupported, "Only f32/f16 sum supported"};
    if (a.reduction != Reduction::Sum) return {ErrorCode::Unsupported, "Unsupported reduction"};
    const auto bytes = width(a.buffer.dtype);
    if (!valid_buffer(a.buffer) || a.buffer.device_index != static_cast<int32_t>(rank) ||
        a.count_elements > UINT64_MAX / bytes || a.offset_bytes % bytes || a.buffer.address % bytes ||
        !range(a.buffer, a.offset_bytes, a.count_elements * bytes)) return invalid("Invalid reduction extent");
    for (const auto& other : collective_) if (other &&
        (other->buffer.dtype != a.buffer.dtype || other->count_elements != a.count_elements))
        return invalid("Collective count/dtype mismatch");
    return {};
}
void PeerGroup::schedule() {
    if (std::any_of(collective_.begin(), collective_.end(), [](const auto& a) { return !a; })) return;
    const auto n = ring_.size();
    const uint64_t count = collective_.front()->count_elements;
    const auto dtype = collective_.front()->buffer.dtype;
    const uint64_t bytes = width(dtype);
    auto view = [&](size_t rank, uint64_t start, uint64_t length) {
        auto b = collective_[rank]->buffer;
        b.address += collective_[rank]->offset_bytes + start * bytes;
        b.bytes = length * bytes; b.alignment_bytes = bytes;
        return b;
    };
    // Partition without padding: travelling reduce followed by ring broadcast.
    // Each original chunk is consumed once before it is overwritten. No all-to-all.
    for (size_t chunk = 0; chunk < n; ++chunk) {
        const uint64_t start = (count / n) * chunk + std::min<uint64_t>(count % n, chunk);
        const uint64_t length = count / n + (chunk < count % n ? 1 : 0);
        if (!length) continue;
        for (size_t step = 0; step < n - 1; ++step) {
            const size_t src = ring_[(chunk + step) % n], dst = ring_[(chunk + step + 1) % n];
            auto temp = regions_[dst].scratch; temp.bytes = length * bytes; temp.dtype = dtype;
            Copy copy{view(src, start, length), temp, 0, 0, length * bytes, CopyKind::Peer,
                      static_cast<uint32_t>(src), static_cast<uint32_t>(dst)};
            actions_.push_back({copy, false, 0});
            copy.source = temp; copy.destination = view(dst, start, length); copy.kind = CopyKind::D2D;
            copy.source_rank = static_cast<uint32_t>(dst);
            actions_.push_back({copy, true, length});
        }
        for (size_t step = 0; step < n - 1; ++step) {
            const size_t src = ring_[(chunk + n - 1 + step) % n], dst = ring_[(chunk + step) % n];
            actions_.push_back({{view(src, start, length), view(dst, start, length), 0, 0, length * bytes,
                                CopyKind::Peer, static_cast<uint32_t>(src), static_cast<uint32_t>(dst)}, false, 0});
        }
    }
}
void PeerGroup::progress(Timeout timeout) {
    if (std::any_of(collective_.begin(), collective_.end(), [](const auto& a) { return !a; })) return;
    const auto begin = std::chrono::steady_clock::now();
    Error error;
    try {
        while (action_ < actions_.size()) {
            if (timeout != Timeout::max() && std::chrono::steady_clock::now() - begin >= timeout) return;
            const auto& a = actions_[action_++];
            error = a.reduce ? ops_.add(a.copy.source, a.copy.destination, 0, a.count) : ops_.copy(a.copy);
            if (error) break;
        }
    } catch (const std::exception& e) { error = failed(e.what()); }
    catch (...) { error = failed("Peer execution threw"); }
    if (error && error.code != ErrorCode::ExecutionFailed) error = failed(error.message.c_str());
    for (size_t i = 0; i < collective_.size(); ++i) {
        collective_work_[i]->result = {error ? Completion::Failed : Completion::Complete, error};
        collective_[i].reset(); collective_work_[i] = nullptr;
    }
    actions_.clear(); action_ = 0;
    ready_.notify_all();
}
PeerTransport::PeerTransport(std::shared_ptr<PeerGroup> group, size_t ordinal)
    : group_(std::move(group)), ordinal_(ordinal), issuer_(issuer()) {}
Kind PeerTransport::kind() const { return group_->selection_; }
size_t PeerTransport::rank_count() const { return group_->regions_.size(); }
Capabilities PeerTransport::capabilities(int32_t source, int32_t destination) const {
    std::lock_guard<std::mutex> lock(group_->mutex_);
    if (group_->closing_ || source < 0 || destination < 0 || static_cast<size_t>(source) >= rank_count() ||
        static_cast<size_t>(destination) >= rank_count() || source == destination) return {};
    const auto kind = group_->topology_.peers[source][destination].link.kind;
    const auto selected = group_->selection_ == Kind::Xgmi ? hw::LinkKind::Xgmi : hw::LinkKind::Pcie;
    return {kind == selected, false, kind == selected && kind == hw::LinkKind::Xgmi};
}
Submission PeerTransport::submit(const Operation& operation) {
    std::lock_guard<std::mutex> lock(group_->mutex_);
    for (const auto& w : work_) if (w.second.result.completion == Completion::Pending)
        return {{}, {ErrorCode::Busy, "One outstanding operation per rank"}};
    if (group_->pending_copies_ && std::holds_alternative<AllReduce>(operation))
        return {{}, {ErrorCode::Busy, "Drain copies before collective"}};
    if (std::holds_alternative<Copy>(operation) && std::any_of(group_->collective_.begin(), group_->collective_.end(),
        [](const auto& a) { return a.has_value(); })) return {{}, {ErrorCode::Busy, "Collective in progress"}};
    if (auto error = group_->validate(operation, ordinal_)) return {{}, error};
    if (next_ == UINT64_MAX) return {{}, {ErrorCode::Busy, "Ticket space exhausted"}};
    auto it = work_.emplace(next_, PeerGroup::Work{operation, pending()}).first;
    if (const auto* a = std::get_if<AllReduce>(&operation)) {
        group_->collective_[ordinal_] = *a; group_->collective_work_[ordinal_] = &it->second;
        try { group_->schedule(); }
        catch (...) {
            // No callback has run yet. Reject this submission and permit retry.
            group_->actions_.clear(); group_->collective_[ordinal_].reset();
            group_->collective_work_[ordinal_] = nullptr; work_.erase(it);
            throw;
        }
    }
    if (std::holds_alternative<Copy>(operation)) ++group_->pending_copies_;
    group_->ready_.notify_all();
    return {{next_++, issuer_}, {}};
}
WaitStatus PeerTransport::wait(Ticket ticket, Timeout timeout) {
    std::unique_lock<std::mutex> lock(group_->mutex_);
    auto it = work_.find(ticket.value);
    if (timeout < Timeout::zero() || !ticket.value || ticket.issuer != issuer_ || it == work_.end())
        return {Completion::Failed, invalid("Invalid ticket or timeout")};
    auto& w = it->second;
    if (w.result.completion != Completion::Pending) return w.result;
    if (timeout == Timeout::zero()) return pending();
    if (const auto* copy = std::get_if<Copy>(&w.operation)) {
        Error error;
        try { error = group_->ops_.copy(*copy); }
        catch (const std::exception& e) { error = failed(e.what()); }
        catch (...) { error = failed("Peer copy threw"); }
        if (error) error = failed(error.message.c_str());
        --group_->pending_copies_;
        w.result = {error ? Completion::Failed : Completion::Complete, error};
    } else {
        const auto ready = [&] {
            return w.result.completion != Completion::Pending ||
                std::all_of(group_->collective_.begin(), group_->collective_.end(),
                            [](const auto& a) { return a.has_value(); });
        };
        if (timeout == Timeout::max()) {
            group_->ready_.wait(lock, ready);
            if (w.result.completion == Completion::Pending) group_->progress(timeout);
        } else {
            // Saturate the deadline rather than overflow on a very large finite wait.
            const auto begin = std::chrono::steady_clock::now();
            const auto available = std::chrono::steady_clock::time_point::max() - begin;
            const auto deadline = timeout >= available ? std::chrono::steady_clock::time_point::max() : begin + timeout;
            if (group_->ready_.wait_until(lock, deadline, ready) && w.result.completion == Completion::Pending) {
                const auto now = std::chrono::steady_clock::now();
                if (now < deadline) group_->progress(std::chrono::duration_cast<Timeout>(deadline - now));
            }
        }
    }
    return w.result;
}
} // namespace vegajet::transport::xgmi
