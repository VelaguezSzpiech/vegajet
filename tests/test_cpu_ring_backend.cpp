// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/cpu_ring_backend.hpp"
#include <atomic>
#include <cassert>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <future>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>
#ifndef __has_feature
#define __has_feature(x) 0
#endif
#if defined(__SANITIZE_ADDRESS__) || __has_feature(address_sanitizer)
// ASan's mlock/munlock interceptors report success without touching the kernel.
// Override them only in this test executable so the backend's actual pinning
// call still exercises RLIMIT_MEMLOCK refusal, rather than skipping the check.
extern "C" int mlock(const void* address, size_t bytes) noexcept {
    return static_cast<int>(syscall(SYS_mlock, address, bytes));
}
extern "C" int munlock(const void* address, size_t bytes) noexcept {
    return static_cast<int>(syscall(SYS_munlock, address, bytes));
}
#endif
using namespace vegajet;
using offload::CpuRingBackend;
using offload::cold::Isa;
using status::ErrorCode;
using transport::Completion;
using transport::Timeout;
namespace {
constexpr size_t width = 256;
struct Fixture {
    GgmlType type;
    std::vector<uint8_t> g, u, d;
    cut::WeightsView weights;
    std::vector<float> x = std::vector<float>(width);
    std::vector<float> reference;
    explicit Fixture(GgmlType t) : type(t) {
        std::mt19937 rng(208);
        auto traits = ggml_type_traits(static_cast<uint32_t>(type));
        auto make = [&] {
            std::vector<uint8_t> w(width * width / traits.block_elems * traits.block_bytes);
            for (auto& b : w) b = uint8_t(rng());
            for (size_t i = 0; i < w.size(); i += traits.block_bytes) {
                auto h = quant::f32_to_fp16(0.001f);
                std::memcpy(w.data() + i, &h, 2);
                if (type == GgmlType::Q4_K) {
                    h = quant::f32_to_fp16(0.0005f); std::memcpy(w.data() + i + 2, &h, 2);
                }
            }
            return w;
        };
        g = make(); u = make(); d = make();
        auto dtype = type == GgmlType::Q4_K ? transport::DType::Q4_K :
            type == GgmlType::Q8_0 ? transport::DType::Q8_0 : transport::DType::Q4_0;
        weights = {{g.data(), g.size(), width, width, dtype},
                   {u.data(), u.size(), width, width, dtype},
                   {d.data(), d.size(), width, width, dtype}};
        for (auto& v : x) v = float(int(rng() % 2001) - 1000) / 10000;
        reference = offload::cold::ffn(
            {type, g.data(), g.size(), width, width},
            {type, u.data(), u.size(), width, width},
            {type, d.data(), d.size(), width, width}, x, Isa::Scalar);
    }
    void check(const std::vector<float>& y) const {
        for (size_t i = 0; i < width; ++i) {
            assert(std::isfinite(y[i]));
            assert(std::abs(y[i] - reference[i]) <= 1e-6f + 3e-4f * std::abs(reference[i]));
        }
    }
};
transport::DeviceBuffer host(std::vector<float>& data) {
    return {transport::host_device, reinterpret_cast<uintptr_t>(data.data()), data.size() * sizeof(float),
            transport::DType::F32, alignof(float), transport::AddressKind::VirtualAddress};
}
cut::Compute request(Fixture& f, std::vector<float>& output) { return {host(f.x), host(output), width}; }
cut::Slot acquire(CpuRingBackend& backend) {
    auto got = backend.acquire_slot(); assert(!got.error); assert(got.slot.issuer && got.slot.generation); return got.slot;
}
transport::Ticket submit(CpuRingBackend& b, cut::Slot s, Fixture& f, std::vector<float>& y) {
    assert(!b.fill(s, {3, 7}, f.weights));
    auto got = b.compute(s, request(f, y)); assert(!got.error); assert(got.ticket.value); return got.ticket;
}
void complete(CpuRingBackend& b, transport::Ticket ticket) {
    auto got = b.wait(ticket, Timeout::max()); assert(got.completion == Completion::Complete && !got.error);
}
template<class F> void invalid(F fn) {
    bool caught = false; try { fn(); } catch (const std::invalid_argument&) { caught = true; } assert(caught);
}
// Deliberately blocks the return hook, making Pending/Busy assertions deterministic.
struct Gate {
    std::mutex mutex;
    std::condition_variable cv;
    bool entered = false, open = false;
    bool copy(const float* src, size_t n, const transport::DeviceBuffer& dst) {
        std::unique_lock<std::mutex> lock(mutex);
        entered = true; cv.notify_all(); cv.wait(lock, [&] { return open; });
        std::memcpy(reinterpret_cast<void*>(dst.address), src, n * sizeof(float)); return true;
    }
    void await() { std::unique_lock<std::mutex> lock(mutex); cv.wait(lock, [&] { return entered; }); }
    void unblock() { std::lock_guard<std::mutex> lock(mutex); open = true; cv.notify_all(); }
};
void lifecycle(Fixture& f) {
    Gate gate;
    std::vector<uint64_t> order;
    CpuRingBackend::Hooks hooks;
    hooks.return_copy = [&](auto p, auto n, const auto& dst) {
        bool ok = gate.copy(p, n, dst); order.push_back(dst.address); return ok;
    };
    CpuRingBackend b({2, width * sizeof(float) * 2, 64}, Isa::Auto, hooks);
    assert(b.config().slot_count == 2 && b.config().slot_bytes == width * 8);
    std::vector<float> a(width), z(width);
    auto s = acquire(b), t = acquire(b);
    auto busy = b.acquire_slot(); assert(busy.error.code == ErrorCode::Busy && !busy.slot.issuer);
    assert(b.compute(s, request(f, a)).error.code == ErrorCode::InvalidInput);
    auto first = submit(b, s, f, a); gate.await();
    auto second = submit(b, t, f, z);
    assert(second.value > first.value);
    assert(b.compute(s, request(f, a)).error.code == ErrorCode::InvalidInput);
    assert(b.release(s).code == ErrorCode::Busy);
    assert(b.wait(first, Timeout::zero()).error.code == ErrorCode::Timeout);
    assert(b.wait(first, std::chrono::milliseconds(1)).completion == Completion::Pending);
    assert(b.wait(second, Timeout::zero()).completion == Completion::Pending);
    assert(b.acquire_slot().error.code == ErrorCode::Busy);
    gate.unblock(); complete(b, second); complete(b, first);
    assert((order == std::vector<uint64_t>{host(a).address, host(z).address}));
    f.check(a); f.check(z);
    // Completion does not recycle the slot. Explicit release is required.
    assert(b.acquire_slot().error.code == ErrorCode::Busy);
    assert(!b.release(s)); assert(b.release(s).code == ErrorCode::InvalidInput);
    auto reused = acquire(b); assert(reused.index == s.index && reused.generation != s.generation);
    assert(b.fill(s, {}, f.weights).code == ErrorCode::InvalidInput);
    assert(b.release(s).code == ErrorCode::InvalidInput);
    assert(!b.release(reused)); assert(!b.release(t));
    complete(b, first); // terminal history survives slot reuse
    CpuRingBackend other({1, width * 8, 1});
    assert(other.release(t).code == ErrorCode::InvalidInput);
    assert(other.wait(first, Timeout::zero()).error.code == ErrorCode::InvalidInput);
    assert(b.wait({}, Timeout::zero()).error.code == ErrorCode::InvalidInput);
    assert(b.wait({first.value + 100, first.issuer}, Timeout::zero()).error.code == ErrorCode::InvalidInput);
    assert(b.wait(first, Timeout(-1)).error.code == ErrorCode::InvalidInput);
    assert(b.release({999, 1, s.issuer}).code == ErrorCode::InvalidInput);
    assert(b.fill({999, 1, s.issuer}, {}, f.weights).code == ErrorCode::InvalidInput);
}
void validation(Fixture& f) {
    invalid([] { CpuRingBackend b({0, 2048, 1}); });
    invalid([] { CpuRingBackend b({1, 0, 1}); });
    invalid([] { CpuRingBackend b({1, 2048, 3}); });
    invalid([] { CpuRingBackend b({SIZE_MAX, 4096, 1}); });
    invalid([] { CpuRingBackend b({1, UINT64_MAX, 1}); });
    invalid([] { CpuRingBackend b({2, uint64_t(1) << 63, 1}); });
    CpuRingBackend b({1, width * 8, 1});
    auto s = acquire(b); std::vector<float> y(width);
    auto malformed = f.weights; malformed.gate.bytes = 1;
    assert(b.fill(s, {}, malformed).code == ErrorCode::InvalidInput);
    malformed = f.weights; malformed.up.rows--;
    assert(b.fill(s, {}, malformed).code == ErrorCode::InvalidInput);
    malformed = f.weights; malformed.down.cols = UINT64_MAX;
    assert(b.fill(s, {}, malformed).code == ErrorCode::InvalidInput);
    malformed = f.weights; malformed.up.dtype = transport::DType::F32;
    assert(b.fill(s, {}, malformed).code == ErrorCode::InvalidInput);
    {   // contract rev 3: a biased or GptOss view is refused, never computed as unbiased SwiGLU
        auto biased = f.weights;
        const float bias[1] = {0.5f};
        biased.down_bias = {bias, sizeof bias, 1, transport::DType::F32};
        assert(b.fill(s, {}, biased).code == ErrorCode::Unsupported);
        auto gptoss = f.weights;
        gptoss.activation.kind = cut::ActivationKind::GptOss;
        assert(b.fill(s, {}, gptoss).code == ErrorCode::Unsupported);
    }
    assert(!b.fill(s, {}, f.weights));
    auto reject = [&](cut::Compute req) {
        auto got = b.compute(s, req); assert(got.error.code == ErrorCode::InvalidInput && !got.ticket.value);
    };
    auto req = request(f, y); req.hidden_elements = UINT64_MAX; reject(req);
    req = request(f, y); req.outputs.bytes--; reject(req);
    req = request(f, y); req.inputs.address = 0; reject(req);
    req = request(f, y); req.outputs.address = UINT64_MAX - 3; reject(req);
    req = request(f, y); req.outputs = req.inputs; reject(req);
    req = request(f, y); req.inputs.alignment_bytes = 3; reject(req);
    req = request(f, y); req.outputs.dtype = transport::DType::F16; reject(req);
    req = request(f, y); req.inputs.device_index = 0; reject(req);
    req = request(f, y); req.outputs.device_index = 0; reject(req);
    req = request(f, y); req.inputs.address_kind = transport::AddressKind::RegisteredHandle; reject(req);
    // Rejections preserve Filled and permit a subsequent valid compute.
    auto accepted = b.compute(s, request(f, y)); assert(!accepted.error);
    complete(b, accepted.ticket); f.check(y); assert(!b.release(s));
    auto abandon = acquire(b); assert(!b.release(abandon));
    abandon = acquire(b); assert(!b.fill(abandon, {}, f.weights)); assert(!b.release(abandon));
    CpuRingBackend tiny({1, width * 8 - 1, 1});
    auto small = acquire(tiny); assert(!tiny.fill(small, {}, f.weights));
    assert(tiny.compute(small, request(f, y)).error.code == ErrorCode::InvalidInput);
    assert(!tiny.release(small));
}
void hooks_and_failure(Fixture& f) {
    unsigned registrations = 0, unregistrations = 0, copies = 0;
    void* base = nullptr; size_t length = 0;
    CpuRingBackend::Hooks h;
    h.register_arena = [&](void* p, size_t n) {
        ++registrations; base = p; length = n; assert(n >= 4096); assert(reinterpret_cast<uintptr_t>(p) % 8192 == 0); return true;
    };
    h.unregister_arena = [&](void* p, size_t n) { assert(p == base && n == length); ++unregistrations; };
    h.return_copy = [&](const float* p, size_t n, const auto& dst) {
        ++copies;
        assert(reinterpret_cast<uintptr_t>(p) >= reinterpret_cast<uintptr_t>(base));
        assert(reinterpret_cast<uintptr_t>(p + n) <= reinterpret_cast<uintptr_t>(base) + length);
        if (copies == 1) return false;
        if (copies == 2) throw std::runtime_error("injected return failure");
        std::memcpy(reinterpret_cast<void*>(dst.address), p, n * sizeof(float)); return true;
    };
    {
        CpuRingBackend b({1, width * 8, 8192}, Isa::Scalar, h);
        std::vector<float> y(width);
        for (int i = 0; i < 3; ++i) {
            auto s = acquire(b); auto ticket = submit(b, s, f, y);
            auto result = b.wait(ticket, Timeout::max());
            if (i < 2) {
                assert(result.completion == Completion::Failed && result.error.code == ErrorCode::ExecutionFailed);
                assert(b.wait(ticket, Timeout::zero()).completion == Completion::Failed);
            } else { assert(result.completion == Completion::Complete); f.check(y); }
            assert(b.acquire_slot().error.code == ErrorCode::Busy); assert(!b.release(s));
        }
        assert(registrations == 1 && unregistrations == 0);
    }
    assert(unregistrations == 1 && copies == 3);
    h.register_arena = [](void*, size_t) { return false; };
    bool failed = false;
    try { CpuRingBackend b({1, width * 8, 8192}, Isa::Scalar, h); }
    catch (const std::runtime_error&) { failed = true; }
    assert(failed && unregistrations == 1);
    h.register_arena = [](void*, size_t) -> bool { throw std::runtime_error("register failed"); };
    failed = false;
    try { CpuRingBackend b({1, width * 8, 8192}, Isa::Scalar, h); }
    catch (const std::runtime_error&) { failed = true; }
    assert(failed && unregistrations == 1);
    // Ownership uncertain (a device mapping may survive the failed registration): the backend rethrows and keeps the
    // whole mapping and its lock instead of unmapping pages a device could still reach.
    void* kept = nullptr;
    h.register_arena = [&](void* p, size_t) -> bool { kept = p; throw offload::ArenaOwnershipUncertain("uncertain"); };
    bool uncertain = false;
    try { CpuRingBackend b({1, width * 8, 8192}, Isa::Scalar, h); }
    catch (const offload::ArenaOwnershipUncertain&) { uncertain = true; }
    unsigned char resident = 0;
    assert(uncertain && kept && unregistrations == 1 && mincore(kept, 4096, &resident) == 0);   // still mapped, never unregistered
    h.unregister_arena = {}; invalid([&] { CpuRingBackend b({1, 2048, 1}, Isa::Scalar, h); });
}
void pin_refusal() {
#if defined(__SANITIZE_THREAD__) || __has_feature(thread_sanitizer)
    // TSan intercepts mlock as a no-op returning success. Pinning is verified
    // by the ordinary build, not inferred from a sanitizer-instrumented run.
    std::cout << "SKIP pin refusal: TSan mlock interceptor\n";
#else
    // Isolate the memlock limit change; do not lower the test runner's limit.
    const auto pid = fork(); assert(pid >= 0);
    if (!pid) {
        rlimit limit{0, 0};
        if (setrlimit(RLIMIT_MEMLOCK, &limit)) _exit(2);
        try { CpuRingBackend b({1, width * 8, 1}); }
        catch (const std::runtime_error& error) {
            _exit(std::strcmp(error.what(), "CPU ring mlock (no pageable fallback)") == 0 ? 0 : 4);
        }
        _exit(3); // Pinning refusal must never degrade to pageable storage.
    }
    int result = 0;
    assert(waitpid(pid, &result, 0) == pid);
    assert(WIFEXITED(result) && WEXITSTATUS(result) == 0);
#endif
}
void drain_and_device_hook(Fixture& f) {
    Gate gate;
    std::atomic<bool> unregistered{false};
    CpuRingBackend::Hooks h;
    h.register_arena = [](void*, size_t) { return true; };
    h.unregister_arena = [&](void*, size_t) { unregistered = true; };
    std::vector<float> output(width);
    h.return_copy = [&](const float* p, size_t n, const transport::DeviceBuffer& dst) {
        // Fake device descriptor: only the hook, never the CPU default memcpy,
        // may interpret it. This tests dispatch, not hardware transport.
        assert(dst.device_index == 0 && dst.address == 4096);
        return gate.copy(p, n, host(output));
    };
    auto b = std::make_unique<CpuRingBackend>(cut::RingConfig{1, width * 8, 64}, Isa::Auto, h);
    auto s = acquire(*b); assert(!b->fill(s, {}, f.weights));
    auto req = request(f, output); req.outputs.device_index = 0; req.outputs.address = 4096;
    assert(!b->compute(s, req).error); gate.await();
    std::promise<void> entered;
    auto draining = std::async(std::launch::async, [&] { entered.set_value(); b.reset(); });
    entered.get_future().wait();
    assert(draining.wait_for(std::chrono::milliseconds(1)) == std::future_status::timeout);
    assert(!unregistered);
    gate.unblock(); draining.get(); assert(unregistered); f.check(output);
}
void rectangular_ffn() {
    // Hidden and intermediate widths differ in real experts. Square fixtures
    // alone cannot catch swapped gate/down dimensions in the adapter.
    Fixture f(GgmlType::Q8_0);
    constexpr size_t intermediate = 32;
    auto weights = f.weights;
    const auto traits = ggml_type_traits(static_cast<uint32_t>(f.type));
    weights.gate.rows = weights.up.rows = intermediate;
    weights.gate.bytes = weights.up.bytes = intermediate * width / traits.block_elems * traits.block_bytes;
    weights.down.cols = intermediate;
    weights.down.bytes = width * intermediate / traits.block_elems * traits.block_bytes;
    auto matrix = [&](const cut::MatrixView& v) {
        return offload::cold::Matrix{f.type, static_cast<const uint8_t*>(v.data),
                                    size_t(v.bytes), size_t(v.rows), size_t(v.cols)};
    };
    f.reference = offload::cold::ffn(matrix(weights.gate), matrix(weights.up),
                                   matrix(weights.down), f.x, Isa::Scalar);
    for (auto isa : {Isa::Scalar, Isa::Avx2, Isa::Avx512, Isa::Auto}) {
        if (!offload::cold::available(isa)) continue;
        CpuRingBackend backend({1, width * 8, 64}, isa);
        auto slot = acquire(backend);
        auto malformed = weights; malformed.down.rows--;
        assert(backend.fill(slot, {}, malformed).code == ErrorCode::InvalidInput);
        malformed = weights; malformed.down.cols = width;
        assert(backend.fill(slot, {}, malformed).code == ErrorCode::InvalidInput);
        assert(!backend.fill(slot, {}, weights));
        std::vector<float> output(width);
        auto submitted = backend.compute(slot, request(f, output)); assert(!submitted.error);
        complete(backend, submitted.ticket); f.check(output);
        assert(!backend.release(slot));
    }
}
void pool(Fixture& f, Isa isa) {
    CpuRingBackend backend({3, width * 8, 64}, isa);
    std::atomic<unsigned> finished{0};
    std::vector<std::future<void>> workers;
    // Fixed client thread pool simultaneously acquires/submits/waits/releases;
    // backend has its own persistent FIFO compute worker, never per-job threads.
    for (unsigned worker = 0; worker < 8; ++worker) workers.push_back(std::async(std::launch::async, [&] {
        for (unsigned i = 0; i < 20; ++i) {
            cut::Acquisition lease;
            do { lease = backend.acquire_slot(); if (lease.error) { assert(lease.error.code == ErrorCode::Busy); std::this_thread::yield(); } }
            while (lease.error);
            std::vector<float> output(width);
            auto ticket = submit(backend, lease.slot, f, output);
            complete(backend, ticket); f.check(output);
            assert(!backend.release(lease.slot)); ++finished;
        }
    }));
    for (auto& worker : workers) worker.get();
    assert(finished == 160);
}
} // namespace
int main() {
    pin_refusal();
    Fixture q4(GgmlType::Q4_K);
    lifecycle(q4); validation(q4); hooks_and_failure(q4); drain_and_device_hook(q4); rectangular_ffn();
    for (auto type : {GgmlType::Q4_K, GgmlType::Q8_0, GgmlType::Q4_0}) {
        Fixture f(type);
        for (auto isa : {Isa::Scalar, Isa::Avx2, Isa::Avx512, Isa::Auto}) {
            if (offload::cold::available(isa)) pool(f, isa);
            else std::cout << "SKIP unavailable ISA " << int(isa) << '\n';
        }
    }
    std::cout << "PASS cpu_ring_backend lifecycle FIFO backpressure thread-pool scalar-parity errors registration\n";
}
