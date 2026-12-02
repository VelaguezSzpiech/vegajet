// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ddr_backend.hpp"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace vegajet::offload {
namespace {
std::atomic<uint64_t> next_issuer{1};
std::atomic<uint64_t> next_ticket{1};
using status::ErrorCode;
using transport::Completion;

status::Error invalid(const char* what) {
    return {ErrorCode::InvalidInput, what};
}
// The offload contract (revision 3) adds per-matrix biases and the GptOss activation to WeightsView. This
// backend executes plain SwiGLU without biases only, so it refuses the rest instead of returning an unbiased
// result (include/vegajet/offload.hpp: "fill must reject unsupported features, never silently ignore them").
bool has_bias(const cut::BiasView& b) { return b.data != nullptr || b.bytes != 0 || b.elements != 0; }
const char* unsupported_feature(const cut::WeightsView& w) {
    if (has_bias(w.gate_bias) || has_bias(w.up_bias) || has_bias(w.down_bias)) return "biased expert FFN";
    if (w.activation.kind != cut::ActivationKind::SwiGLU) return "non-SwiGLU activation (GptOss)";
    return nullptr;
}
// Exact loop order of the CPU reference (ir/cpu.cpp): gate/up dot products
// accumulate columns ascending, SwiGLU is silu(gate)*up, down accumulates the
// intermediate ascending. -ffp-contract=off keeps both sides comparable.
float silu(float x) {
    return x >= 0 ? x / (1 + std::exp(-x)) : x * std::exp(x) / (1 + std::exp(x));
}
} // namespace

struct DdrBackend::Impl {
    enum class State { Free, Acquired, Filled, InFlight, Completed, Failed };
    struct SlotState {
        State state = State::Free;
        uint64_t generation = 0;
        cut::ExpertId expert{};
        const float* gate = nullptr;
        const float* up = nullptr;
        const float* down = nullptr;
        uint64_t weight_bytes = 0;
        bool leased = false;
        load::RowLease lease;
        uint64_t ticket = 0;
        transport::WaitStatus result;
    };
    struct Job {
        size_t index = 0;
        uint64_t generation = 0, ticket = 0;
        const float* gate = nullptr;
        const float* up = nullptr;
        const float* down = nullptr;
        const float* input = nullptr;
        float* output = nullptr;
    };

    cut::RingConfig config;
    uint64_t hidden = 0, intermediate = 0, expert_bytes = 0;
    std::map<std::pair<uint32_t, uint32_t>, planning::Residency> tiers;
    std::map<std::pair<uint32_t, uint32_t>, uint64_t> rows;
    std::map<std::pair<uint32_t, uint32_t>, std::vector<float>> ddr_store;
    std::unique_ptr<load::WeightLoader> loader;
    std::vector<SlotState> slots;
    const uint64_t issuer = next_issuer.fetch_add(1);
    const uint64_t ddr_budget;

    mutable std::mutex mutex;
    std::condition_variable cv;
    std::deque<Job> jobs;
    std::thread worker;
    bool stop = false;
    bool held = false; // test hook: queued jobs stay in flight while held
    uint64_t generation = 0;
    DdrStats totals;
    uint64_t ddr_resident_bytes = 0;

    Impl(const planning::CapacityPlan& plan, const std::vector<ExpertRow>& mapping,
         std::unique_ptr<load::WeightLoader> source, uint64_t hidden_elements, uint64_t intermediate_elements,
         cut::RingConfig ring)
        : config(ring), hidden(hidden_elements), intermediate(intermediate_elements), loader(std::move(source)),
          ddr_budget(plan.ddr_bytes) {
        if (!plan.capacity_fits) throw std::invalid_argument("ddr backend: capacity plan did not fit");
        if (!hidden || !intermediate || hidden > (1ull << 20) || intermediate > (1ull << 20) ||
            intermediate > std::numeric_limits<uint64_t>::max() / 12 / hidden)
            throw std::invalid_argument("ddr backend: invalid hidden/intermediate geometry");
        expert_bytes = 12 * hidden * intermediate; // 3 matrices * 4 bytes
        if (!config.slot_count || config.slot_count > 65535 || !config.slot_bytes || config.slot_bytes < expert_bytes ||
            !config.alignment_bytes || (config.alignment_bytes & (config.alignment_bytes - 1)))
            throw std::invalid_argument("ddr backend: invalid ring configuration");
        if (!loader) throw std::invalid_argument("ddr backend: null loader");
        if (loader->source().row_bytes() != expert_bytes)
            throw std::invalid_argument("ddr backend: loader row size does not match expert geometry");
        for (const auto& placement : plan.experts)
            tiers[{placement.id.layer, placement.id.expert}] = placement.tier;
        for (const auto& entry : mapping) {
            const auto key = std::make_pair(entry.id.layer, entry.id.expert);
            if (!tiers.count(key)) throw std::invalid_argument("ddr backend: expert is not in the plan");
            if (!rows.emplace(key, entry.row).second) throw std::invalid_argument("ddr backend: duplicate expert row");
            if (entry.row >= loader->source().rows())
                throw std::invalid_argument("ddr backend: expert row out of range");
        }
        slots.resize(config.slot_count);
        worker = std::thread([this] { run(); });
    }
    ~Impl() {
        {
            std::unique_lock<std::mutex> lock(mutex);
            // Drain: every issued job reaches a terminal state before the loader
            // and borrowed buffers may be destroyed.
            cv.wait(lock, [this] { return totals.in_flight == 0; });
            stop = true;
        }
        cv.notify_all();
        if (worker.joinable()) worker.join();
    }

    const std::pair<uint32_t, uint32_t> key(cut::ExpertId id) const { return {id.layer, id.expert}; }
    SlotState* valid(cut::Slot slot) {
        if (slot.issuer != issuer || !slot.generation || slot.index >= slots.size()) return nullptr;
        auto& s = slots[slot.index];
        return s.generation == slot.generation && s.state != State::Free ? &s : nullptr;
    }
    const float* load_ddr(const std::pair<uint32_t, uint32_t>& id, status::Error* error) {
        auto& cached = ddr_store[id];
        if (cached.empty()) {
            auto it = rows.find(id);
            if (it == rows.end()) {
                ddr_store.erase(id);
                *error = invalid("ddr backend: expert has no loader row");
                return nullptr;
            }
            if (ddr_resident_bytes > ddr_budget || expert_bytes > ddr_budget - ddr_resident_bytes) {
                ddr_store.erase(id);
                *error = {ErrorCode::ExecutionFailed, "ddr backend: DDR residency budget exhausted"};
                return nullptr;
            }
            load::RowLease lease;
            try {
                lease = loader->lease(it->second);
            } catch (const load::LoaderBusy& e) {
                ddr_store.erase(id);
                *error = {ErrorCode::Busy, e.what()};
                return nullptr;
            } catch (const std::exception& e) {
                ddr_store.erase(id);
                *error = {ErrorCode::ExecutionFailed, e.what()};
                return nullptr;
            }
            cached.resize(size_t(expert_bytes / sizeof(float)));
            std::memcpy(cached.data(), lease.view.data, size_t(expert_bytes));
            if (!loader->release(lease)) {
                ddr_store.erase(id);
                *error = {ErrorCode::ExecutionFailed, "ddr backend: loader lease corruption"};
                return nullptr;
            }
            ddr_resident_bytes += expert_bytes;
            ++totals.ddr_fills;
        }
        return cached.data();
    }
    void run() {
        std::vector<float> acts(static_cast<size_t>(intermediate));
        std::vector<float> hidden_out(static_cast<size_t>(hidden));
        for (;;) {
            Job job;
            {
                std::unique_lock<std::mutex> lock(mutex);
                cv.wait(lock, [this] { return stop || (!held && !jobs.empty()); });
                if (jobs.empty()) return;
                job = jobs.front();
                jobs.pop_front();
            }
            transport::WaitStatus result;
            try {
                const size_t d = size_t(hidden), f = size_t(intermediate);
                for (size_t r = 0; r < f; ++r) {
                    float gate = 0, up = 0;
                    for (size_t c = 0; c < d; ++c) {
                        gate += job.gate[r * d + c] * job.input[c];
                        up += job.up[r * d + c] * job.input[c];
                    }
                    acts[r] = silu(gate) * up;
                }
                for (size_t c = 0; c < d; ++c) {
                    float sum = 0;
                    for (size_t r = 0; r < f; ++r)
                        sum += job.down[c * f + r] * acts[r];
                    hidden_out[c] = sum;
                }
                std::memcpy(job.output, hidden_out.data(), size_t(hidden) * sizeof(float));
                result.completion = Completion::Complete;
            } catch (const std::exception& e) {
                result.completion = Completion::Failed;
                result.error = {ErrorCode::ExecutionFailed, e.what()};
            }
            std::lock_guard<std::mutex> lock(mutex);
            auto& s = slots[job.index];
            if (s.generation != job.generation || s.ticket != job.ticket) continue;
            s.state = result.completion == Completion::Complete ? State::Completed : State::Failed;
            s.result = result;
            --totals.in_flight;
            if (result.completion == Completion::Complete)
                ++totals.completed;
            else
                ++totals.failed;
            cv.notify_all();
        }
    }
};

DdrBackend::DdrBackend(const planning::CapacityPlan& plan, const std::vector<ExpertRow>& mapping,
                       std::unique_ptr<load::WeightLoader> loader, uint64_t hidden, uint64_t intermediate,
                       cut::RingConfig config)
    : impl_(std::make_unique<Impl>(plan, mapping, std::move(loader), hidden, intermediate, config)) {}
DdrBackend::~DdrBackend() = default;

void DdrBackend::hold_compute(bool on) {
    {
        std::lock_guard<std::mutex> lock(impl_->mutex);
        impl_->held = on;
    }
    impl_->cv.notify_all();
}
cut::RingConfig DdrBackend::config() const {
    return impl_->config;
}

cut::Acquisition DdrBackend::acquire_slot() {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    if (impl_->generation == std::numeric_limits<uint64_t>::max())
        return {{}, {ErrorCode::ExecutionFailed, "ddr backend: slot generation exhausted"}};
    for (size_t i = 0; i < impl_->slots.size(); ++i) {
        auto& s = impl_->slots[i];
        if (s.state != Impl::State::Free) continue;
        s = Impl::SlotState{};
        s.state = Impl::State::Acquired;
        s.generation = ++impl_->generation;
        return {{i, s.generation, impl_->issuer}, {}};
    }
    return {{}, {ErrorCode::Busy, "ddr backend: no free slot"}};
}

status::Error DdrBackend::fill(cut::Slot slot, cut::ExpertId expert, const cut::WeightsView& weights) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* s = impl_->valid(slot);
    if (!s) return invalid("ddr backend: invalid/stale/foreign slot");
    if (s->state != Impl::State::Acquired) return invalid("ddr backend: fill requires an acquired slot");
    if (const char* f = unsupported_feature(weights))
        return {ErrorCode::Unsupported, std::string("ddr backend: ") + f + " is not supported"};
    const auto id = impl_->key(expert);
    const auto tier = impl_->tiers.find(id);
    if (tier == impl_->tiers.end()) return invalid("ddr backend: expert is not in the plan");
    if (tier->second == planning::Residency::Vram)
        return invalid("ddr backend: VRAM-resident expert is not a cold expert");
    const auto shape_ok = [&](const cut::MatrixView& m, uint64_t rows, uint64_t cols) {
        return m.data && m.dtype == transport::DType::F32 && m.rows == rows && m.cols == cols &&
               m.bytes == rows * cols * sizeof(float);
    };
    if (!shape_ok(weights.gate, impl_->intermediate, impl_->hidden) ||
        !shape_ok(weights.up, impl_->intermediate, impl_->hidden) ||
        !shape_ok(weights.down, impl_->hidden, impl_->intermediate))
        return invalid("ddr backend: weights must be exact contiguous F32 gate[F,D]/up[F,D]/down[D,F]");
    s->expert = expert;
    s->gate = static_cast<const float*>(weights.gate.data);
    s->up = static_cast<const float*>(weights.up.data);
    s->down = static_cast<const float*>(weights.down.data);
    s->weight_bytes = impl_->expert_bytes;
    s->state = Impl::State::Filled;
    impl_->totals.weight_bytes += impl_->expert_bytes;
    return {};
}

status::Error DdrBackend::fill_from_loader(cut::Slot slot, cut::ExpertId expert) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* s = impl_->valid(slot);
    if (!s) return invalid("ddr backend: invalid/stale/foreign slot");
    if (s->state != Impl::State::Acquired) return invalid("ddr backend: fill_from_loader requires an acquired slot");
    const auto id = impl_->key(expert);
    const auto tier = impl_->tiers.find(id);
    if (tier == impl_->tiers.end()) return invalid("ddr backend: expert is not in the plan");
    if (tier->second == planning::Residency::Vram)
        return invalid("ddr backend: VRAM-resident expert is not a cold expert");
    const size_t d = size_t(impl_->hidden), f = size_t(impl_->intermediate);
    const float* base = nullptr;
    if (tier->second == planning::Residency::Ddr) {
        status::Error error;
        base = impl_->load_ddr(id, &error);
        if (!base) return error;
    } else {
        const auto row = impl_->rows.find(id);
        if (row == impl_->rows.end()) return invalid("ddr backend: expert has no loader row");
        load::RowLease lease;
        try {
            lease = impl_->loader->lease(row->second);
        } catch (const load::LoaderBusy& e) {
            return {ErrorCode::Busy, e.what()};
        } catch (const std::exception& e) {
            return {ErrorCode::ExecutionFailed, e.what()};
        }
        s->leased = true;
        s->lease = lease;
        base = static_cast<const float*>(static_cast<const void*>(lease.view.data));
        ++impl_->totals.disk_fills;
    }
    s->expert = expert;
    s->gate = base;
    s->up = base + f * d;
    s->down = base + 2 * f * d;
    s->weight_bytes = impl_->expert_bytes;
    s->state = Impl::State::Filled;
    impl_->totals.weight_bytes += impl_->expert_bytes;
    return {};
}

transport::Submission DdrBackend::compute(cut::Slot slot, const cut::Compute& request) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* s = impl_->valid(slot);
    if (!s) return {{}, invalid("ddr backend: invalid/stale/foreign slot")};
    if (s->state != Impl::State::Filled) return {{}, invalid("ddr backend: compute requires a filled slot")};
    if (request.hidden_elements != impl_->hidden) return {{}, invalid("ddr backend: hidden width mismatch")};
    const uint64_t bytes = impl_->hidden * sizeof(float);
    const auto host = [&](const transport::DeviceBuffer& b) {
        return b.device_index == transport::host_device && b.address && b.dtype == transport::DType::F32 &&
               b.bytes >= bytes && b.address_kind == transport::AddressKind::VirtualAddress &&
               b.address % alignof(float) == 0;
    };
    if (!host(request.inputs) || !host(request.outputs)) return {{}, invalid("ddr backend: host F32 buffers required")};
    const uint64_t in = request.inputs.address, out = request.outputs.address;
    if (out < in + bytes && in < out + bytes) return {{}, invalid("ddr backend: input and output alias")};
    const uint64_t ticket = next_ticket.fetch_add(1);
    s->ticket = ticket;
    s->state = Impl::State::InFlight;
    s->result = {};
    impl_->jobs.push_back({size_t(slot.index), slot.generation, ticket, s->gate, s->up, s->down,
                           reinterpret_cast<const float*>(in), reinterpret_cast<float*>(out)});
    ++impl_->totals.submitted;
    impl_->totals.input_bytes += bytes;
    impl_->totals.output_bytes += bytes;
    ++impl_->totals.in_flight;
    impl_->totals.peak_in_flight = std::max(impl_->totals.peak_in_flight, impl_->totals.in_flight);
    impl_->cv.notify_all();
    return {{ticket, impl_->issuer}, {}};
}

transport::WaitStatus DdrBackend::wait(transport::Ticket ticket, transport::Timeout timeout) {
    std::unique_lock<std::mutex> lock(impl_->mutex);
    if (ticket.issuer != impl_->issuer || !ticket.value || timeout < transport::Timeout::zero())
        return {Completion::Failed, invalid("ddr backend: foreign/invalid ticket")};
    auto it = std::find_if(impl_->slots.begin(), impl_->slots.end(),
                           [&](const Impl::SlotState& s) { return s.ticket == ticket.value; });
    if (it == impl_->slots.end()) return {Completion::Failed, invalid("ddr backend: unknown/released ticket")};
    auto& s = *it;
    const auto done = [&] { return s.state != Impl::State::InFlight; };
    if (timeout == transport::Timeout::zero()) {
        if (!done()) return {Completion::Pending, {}};
    } else if (timeout == transport::Timeout::max()) {
        impl_->cv.wait(lock, done);
    } else if (!impl_->cv.wait_for(lock, timeout, done)) {
        return {Completion::Pending, {ErrorCode::Timeout, "ddr backend: still in flight"}};
    }
    return s.result;
}

status::Error DdrBackend::release(cut::Slot slot) {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    auto* s = impl_->valid(slot);
    if (!s) return invalid("ddr backend: invalid/stale/foreign slot");
    if (s->state == Impl::State::InFlight) return {ErrorCode::Busy, "ddr backend: compute still in flight"};
    if (s->leased && !impl_->loader->release(s->lease))
        return {ErrorCode::ExecutionFailed, "ddr backend: loader lease corruption"};
    s->state = Impl::State::Free;
    s->gate = s->up = s->down = nullptr;
    s->leased = false;
    s->ticket = 0;
    return {};
}

DdrStats DdrBackend::stats() const {
    std::lock_guard<std::mutex> lock(impl_->mutex);
    DdrStats out = impl_->totals;
    out.ddr_resident_bytes = impl_->ddr_resident_bytes;
    out.in_flight = impl_->totals.in_flight;
    out.loader = impl_->loader->stats();
    return out;
}
} // namespace vegajet::offload
