// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/cpu_ring_backend.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <sys/mman.h>
#include <unistd.h>

namespace vegajet::offload {
namespace {
using status::Error;
using status::ErrorCode;
using transport::Completion;
Error invalid(const char* message) { return {ErrorCode::InvalidInput, message}; }
// The offload contract (revision 3) adds per-matrix biases and the GptOss activation to WeightsView. This
// backend executes plain SwiGLU without biases only, so it refuses the rest instead of returning an unbiased
// result (include/vegajet/offload.hpp: "fill must reject unsupported features, never silently ignore them").
bool has_bias(const cut::BiasView& b) { return b.data != nullptr || b.bytes != 0 || b.elements != 0; }
const char* unsupported_feature(const cut::WeightsView& w) {
    if (has_bias(w.gate_bias) || has_bias(w.up_bias) || has_bias(w.down_bias)) return "biased expert FFN";
    if (w.activation.kind != cut::ActivationKind::SwiGLU) return "non-SwiGLU activation (GptOss)";
    return nullptr;
}
bool power_two(uint64_t n) { return n && !(n & (n - 1)); }
uint64_t identity() {
    static std::atomic<uint64_t> next{1};
    auto n = next.load();
    for (;;) {
        if (n == UINT64_MAX) throw std::overflow_error("CPU ring issuer exhausted");
        if (next.compare_exchange_weak(n, n + 1)) return n;
    }
}
bool matrix(const cut::MatrixView& v, cold::Matrix& out) {
    GgmlType type;
    if (v.dtype == transport::DType::Q4_K) type = GgmlType::Q4_K;
    else if (v.dtype == transport::DType::Q8_0) type = GgmlType::Q8_0;
    else if (v.dtype == transport::DType::Q4_0) type = GgmlType::Q4_0;
    else return false;
    const auto t = ggml_type_traits(static_cast<uint32_t>(type));
    if (!v.data || !v.rows || !v.cols || v.cols % t.block_elems ||
        v.bytes > SIZE_MAX || v.rows > SIZE_MAX || v.cols > SIZE_MAX ||
        v.cols / t.block_elems > SIZE_MAX / t.block_bytes) return false;
    size_t rb = v.cols / t.block_elems * t.block_bytes;
    if (v.rows > v.bytes / rb ||
        reinterpret_cast<uintptr_t>(v.data) > UINTPTR_MAX - v.bytes) return false;
    out = {type, static_cast<const uint8_t*>(v.data), size_t(v.bytes), size_t(v.rows), size_t(v.cols)};
    return true;
}
bool buffer(const transport::DeviceBuffer& b, uint64_t bytes, bool host) {
    return (!host || b.device_index == transport::host_device) &&
        b.device_index >= transport::host_device &&
        b.address_kind == transport::AddressKind::VirtualAddress &&
        b.dtype == transport::DType::F32 && b.address && b.bytes >= bytes &&
        b.bytes <= UINTPTR_MAX && b.address <= UINTPTR_MAX - b.bytes &&
        power_two(b.alignment_bytes) && b.alignment_bytes >= alignof(float) &&
        b.address % b.alignment_bytes == 0;
}
} // namespace

struct CpuRingBackend::Impl {
    enum class State { Free, Acquired, Filled, InFlight, Complete, Failed };
    struct Entry {
        State state = State::Free;
        uint64_t generation = 0, ticket = 0;
        cut::ExpertId expert;
        cold::Matrix gate, up, down;
        cut::Compute request;
    };
    struct Record { bool done = false, success = false; };
    const cut::RingConfig cfg;
    const cold::Isa isa;
    const uint64_t issuer = identity();
    Hooks hooks;
    std::vector<Entry> slots;
    std::vector<size_t> queue;
    // The contract requires repeatable terminal waits until destruction. Only
    // this small ticket history grows, never the pinned slot arena or work queue.
    std::map<uint64_t, Record> records;
    size_t head = 0, queued = 0, stride = 0, arena_bytes = 0, mapping_bytes = 0;
    void* mapping = nullptr;
    uint8_t* arena = nullptr;
    bool registered = false, stopping = false;
    uint64_t next_ticket = 1;
    std::mutex mutex;
    std::condition_variable work, completion;
    std::thread worker;

    Impl(cut::RingConfig config, cold::Isa selected, Hooks callbacks)
        : cfg(config), isa(selected), hooks(std::move(callbacks)) {
        if (!cfg.slot_count || !cfg.slot_bytes || !power_two(cfg.alignment_bytes) ||
            !cold::available(isa) || bool(hooks.register_arena) != bool(hooks.unregister_arena))
            throw std::invalid_argument("CPU ring configuration/ISA/registration hooks");
        const long page = sysconf(_SC_PAGESIZE);
        if (page <= 0) throw std::runtime_error("CPU ring page size");
        const uint64_t alignment = std::max<uint64_t>(cfg.alignment_bytes, size_t(page));
        if (!power_two(alignment) || alignment > SIZE_MAX ||
            cfg.slot_bytes > SIZE_MAX - (alignment - 1))
            throw std::invalid_argument("CPU ring alignment overflow");
        stride = (cfg.slot_bytes + alignment - 1) & ~(alignment - 1);
        if (cfg.slot_count > SIZE_MAX / stride)
            throw std::invalid_argument("CPU ring capacity overflow");
        arena_bytes = cfg.slot_count * stride;
        if (arena_bytes > SIZE_MAX - (alignment - 1))
            throw std::invalid_argument("CPU ring mapping overflow");
        mapping_bytes = arena_bytes + alignment - 1;
        slots.resize(cfg.slot_count);
        queue.resize(cfg.slot_count);
        mapping = mmap(nullptr, mapping_bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapping == MAP_FAILED) { mapping = nullptr; throw std::runtime_error("CPU ring mmap"); }
        arena = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(mapping) + alignment - 1) & ~(alignment - 1));
        if (mlock(arena, arena_bytes) != 0) {
            munmap(mapping, mapping_bytes); mapping = nullptr;
            throw std::runtime_error("CPU ring mlock (no pageable fallback)");
        }
        try {
            std::memset(arena, 0, arena_bytes);
            if (hooks.register_arena) {
                if (!hooks.register_arena(arena, arena_bytes))
                    throw std::runtime_error("CPU ring registration failed");
                registered = true;
            }
            worker = std::thread([this] { run(); });
        } catch (const ArenaOwnershipUncertain&) {
            // A device mapping over the arena may still be live: unmapping or unlocking would release pages the
            // device can reach. Keep the whole mapping and its lock; process teardown reclaims them.
            mapping = nullptr; registered = false;
            throw;
        } catch (...) { cleanup(); throw; }
    }
    void cleanup() noexcept {
        if (registered) {
            // A throwing unregister cannot establish safe unmapping. Fail closed.
            try { hooks.unregister_arena(arena, arena_bytes); } catch (...) { std::terminate(); }
            registered = false;
        }
        if (mapping) { munlock(arena, arena_bytes); munmap(mapping, mapping_bytes); mapping = nullptr; }
    }
    ~Impl() {
        { std::lock_guard<std::mutex> lock(mutex); stopping = true; }
        work.notify_all();
        worker.join(); // drains queued work before registration or pages disappear
        cleanup();
    }
    Entry* entry(cut::Slot lease) {
        if (lease.issuer != issuer || !lease.generation || lease.index >= slots.size()) return nullptr;
        auto& e = slots[lease.index];
        return e.state != State::Free && e.generation == lease.generation ? &e : nullptr;
    }
    void run() {
        for (;;) {
            size_t index;
            Entry job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                work.wait(lock, [&] { return stopping || queued; });
                if (!queued) return;
                index = queue[head]; head = (head + 1) % queue.size(); --queued;
                job = slots[index];
            }
            bool success = false;
            try {
                const size_t n = job.request.hidden_elements;
                auto* input = reinterpret_cast<float*>(arena + index * stride);
                auto* output = input + n;
                std::vector<float> x(input, input + n);
                auto y = cold::ffn(job.gate, job.up, job.down, x, isa);
                std::memcpy(output, y.data(), n * sizeof(float));
                if (hooks.return_copy) success = hooks.return_copy(output, n, job.request.outputs);
                else {
                    std::memcpy(reinterpret_cast<void*>(job.request.outputs.address), output, n * sizeof(float));
                    success = true;
                }
            } catch (...) { success = false; }
            {
                std::lock_guard<std::mutex> lock(mutex);
                slots[index].state = success ? State::Complete : State::Failed;
                records.at(job.ticket) = {true, success};
            }
            completion.notify_all();
        }
    }
};
CpuRingBackend::CpuRingBackend(cut::RingConfig cfg, cold::Isa isa)
    : CpuRingBackend(cfg, isa, Hooks{}) {}
CpuRingBackend::CpuRingBackend(cut::RingConfig cfg, cold::Isa isa, Hooks hooks)
    : impl_(std::make_unique<Impl>(cfg, isa, std::move(hooks))) {}
CpuRingBackend::~CpuRingBackend() = default;
cut::RingConfig CpuRingBackend::config() const { return impl_->cfg; }
cut::Acquisition CpuRingBackend::acquire_slot() {
    auto& p = *impl_; std::lock_guard<std::mutex> lock(p.mutex);
    for (size_t i = 0; i < p.slots.size(); ++i) {
        auto& e = p.slots[i];
        if (e.state == Impl::State::Free && e.generation != UINT64_MAX) {
            ++e.generation; e.state = Impl::State::Acquired;
            return {{i, e.generation, p.issuer}, {}};
        }
    }
    return {{}, {ErrorCode::Busy, "CPU ring slots exhausted"}};
}
Error CpuRingBackend::fill(cut::Slot slot, cut::ExpertId expert, const cut::WeightsView& weights) {
    auto& p = *impl_; std::lock_guard<std::mutex> lock(p.mutex);
    auto* e = p.entry(slot);
    if (!e || e->state != Impl::State::Acquired) return invalid("CPU ring fill lease/state");
    if (const char* f = unsupported_feature(weights))
        return {ErrorCode::Unsupported, std::string("CPU ring backend: ") + f + " is not supported"};
    cold::Matrix g, u, d;
    if (!matrix(weights.gate, g) || !matrix(weights.up, u) || !matrix(weights.down, d) ||
        g.rows != u.rows || g.cols != u.cols || d.rows != g.cols || d.cols != g.rows)
        return invalid("CPU ring packed FFN weights/shape");
    e->gate = g; e->up = u; e->down = d; e->expert = expert; e->state = Impl::State::Filled;
    return {};
}
transport::Submission CpuRingBackend::compute(cut::Slot slot, const cut::Compute& request) {
    auto& p = *impl_; std::lock_guard<std::mutex> lock(p.mutex);
    auto* e = p.entry(slot);
    if (!e || e->state != Impl::State::Filled) return {{}, invalid("CPU ring compute lease/state")};
    const auto n = request.hidden_elements;
    if (!n || n != e->gate.cols || n > p.cfg.slot_bytes / (2 * sizeof(float)))
        return {{}, invalid("CPU ring payload exceeds slot/hidden width")};
    const uint64_t bytes = n * sizeof(float);
    if (!buffer(request.inputs, bytes, true) || !buffer(request.outputs, bytes, !p.hooks.return_copy))
        return {{}, invalid("CPU ring F32 buffer extent/device/alignment")};
    const auto& a = request.inputs; const auto& b = request.outputs;
    if (a.device_index == b.device_index && a.address < b.address + b.bytes && b.address < a.address + a.bytes)
        return {{}, invalid("CPU ring input/output alias")};
    if (p.next_ticket == UINT64_MAX) return {{}, {ErrorCode::ExecutionFailed, "CPU ring ticket exhausted"}};
    const auto ticket = p.next_ticket;
    try { p.records.emplace(ticket, Impl::Record{}); }
    catch (...) { return {{}, {ErrorCode::ExecutionFailed, "CPU ring ticket history allocation"}}; }
    std::memcpy(p.arena + slot.index * p.stride, reinterpret_cast<const void*>(a.address), bytes);
    e->request = request; e->ticket = ticket; e->state = Impl::State::InFlight;
    ++p.next_ticket;
    p.queue[(p.head + p.queued) % p.queue.size()] = slot.index; ++p.queued;
    p.work.notify_one();
    return {{ticket, p.issuer}, {}};
}
transport::WaitStatus CpuRingBackend::wait(transport::Ticket ticket, transport::Timeout timeout) {
    auto& p = *impl_; std::unique_lock<std::mutex> lock(p.mutex);
    auto it = p.records.find(ticket.value);
    if (ticket.issuer != p.issuer || !ticket.value || it == p.records.end() || timeout.count() < 0)
        return {Completion::Failed, invalid("CPU ring ticket/timeout")};
    auto done = [&] { return it->second.done; };
    if (timeout == transport::Timeout::max()) p.completion.wait(lock, done);
    else if (!p.completion.wait_for(lock, timeout, done))
        return {Completion::Pending, {ErrorCode::Timeout, "CPU ring wait timeout (not cancellation)"}};
    if (!it->second.success) return {Completion::Failed, {ErrorCode::ExecutionFailed, "CPU ring FFN/return copy failed"}};
    return {Completion::Complete, {}};
}
Error CpuRingBackend::release(cut::Slot slot) {
    auto& p = *impl_; std::lock_guard<std::mutex> lock(p.mutex);
    auto* e = p.entry(slot);
    if (!e) return invalid("CPU ring release lease");
    if (e->state == Impl::State::InFlight) return {ErrorCode::Busy, "CPU ring slot in flight"};
    const auto generation = e->generation;
    *e = Impl::Entry{}; e->generation = generation;
    return {};
}
} // namespace vegajet::offload
