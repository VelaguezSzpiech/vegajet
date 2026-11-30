// SPDX-License-Identifier: AGPL-3.0-only
#include "core/transport/userptr_staging.hpp"
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <vector>
using namespace vegajet::transport;
using vegajet::status::Error;
using vegajet::status::ErrorCode;
#define CHECK(x) do { if (!(x)) { std::cerr << __LINE__ << ": " #x "\n"; std::abort(); } } while (false)
struct Fake final : KfdOps {
    struct Registration { uint64_t va, size; bool mapped = false; };
    struct Job { uint64_t dst, src, bytes; DType dtype; bool done = false; };
    std::map<uint64_t, Registration> registrations;
    std::map<uint64_t, Job> jobs;
    std::vector<uint64_t> stages, chunks, tokens;
    std::vector<unsigned long> requests;
    uint64_t next_handle = 1, next_token = 1;
    int pins = 0, unpins = 0, alloc_count = 0, map_count = 0, enqueues = 0;
    int fail_alloc = 0, fail_map = 0, fail_enqueue = 0, fail_poll = 0;
    int failure_errno = EINVAL, fail_pin_at = 0, pin_attempts = 0;
    uint64_t hold_token = 0;
    bool fail_pin = false, partial_map = false, short_map = false;
    bool fail_unmap = false, fail_free = false, stall = false;
    bool partial_unmap = false, short_unmap = false;
    uint32_t gpu = 77;
    size_t page = static_cast<size_t>(::sysconf(_SC_PAGESIZE));
    int pin(void* p, size_t n) override {
        CHECK(reinterpret_cast<uintptr_t>(p) % page == 0 && n % page == 0);
        if (++pin_attempts == fail_pin_at || fail_pin) { errno = ENOMEM; return -1; }
        ++pins; return 0;
    }
    void unpin(void*, size_t) override { ++unpins; }
    int control(unsigned long request, void* args) override {
        requests.push_back(request);
        if (request == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU) {
            auto& a = *static_cast<kfd_ioctl_alloc_memory_of_gpu_args*>(args);
            ++alloc_count;
            CHECK(a.handle == 0 && a.va_addr == a.mmap_offset && a.va_addr % page == 0);
            CHECK(a.size && a.size % page == 0 && a.gpu_id == gpu);
            CHECK(a.flags == static_cast<uint32_t>(KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                              KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED));
            if (alloc_count == fail_alloc) { errno = failure_errno; return -1; }
            a.handle = next_handle++;
            registrations.emplace(a.handle, Registration{a.va_addr, a.size});
        } else if (request == AMDKFD_IOC_MAP_MEMORY_TO_GPU) {
            auto& m = *static_cast<kfd_ioctl_map_memory_to_gpu_args*>(args);
            ++map_count;
            CHECK(m.n_devices == 1 && m.n_success == 0);
            CHECK(*reinterpret_cast<uint32_t*>(m.device_ids_array_ptr) == gpu);
            auto& r = registrations.at(m.handle);
            if (map_count == fail_map) {
                m.n_success = partial_map ? 1 : 0; r.mapped = partial_map;
                errno = failure_errno; return -1;
            }
            m.n_success = short_map ? 0 : 1; r.mapped = !short_map;
        } else if (request == AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU) {
            auto& u = *static_cast<kfd_ioctl_unmap_memory_from_gpu_args*>(args);
            CHECK(u.n_devices == 1 && u.n_success == 0);
            CHECK(*reinterpret_cast<uint32_t*>(u.device_ids_array_ptr) == gpu);
            auto& r = registrations.at(u.handle); CHECK(r.mapped);
            if (fail_unmap) {
                if (partial_unmap) { r.mapped = false; u.n_success = 1; }
                errno = EFAULT; return -1;
            }
            if (!short_unmap) { r.mapped = false; u.n_success = 1; }
        } else if (request == AMDKFD_IOC_FREE_MEMORY_OF_GPU) {
            auto& f = *static_cast<kfd_ioctl_free_memory_of_gpu_args*>(args);
            CHECK(!registrations.at(f.handle).mapped);
            if (fail_free) { errno = EFAULT; return -1; }
            registrations.erase(f.handle);
        } else CHECK(false);
        return 0;
    }
    Error enqueue(uint64_t dst, uint64_t src, uint64_t bytes, DType dtype, uint64_t& token) override {
        if (++enqueues == fail_enqueue) return {ErrorCode::ExecutionFailed, "enqueue EFAULT"};
        uint64_t stage = 0;
        for (const auto& entry : registrations) {
            const auto& r = entry.second;
            if (src == r.va || dst == r.va) { CHECK(r.mapped && bytes <= r.size); stage = r.va; }
        }
        CHECK(stage != 0);
        for (const auto& entry : jobs) if (!entry.second.done)
            CHECK(entry.second.src != stage && entry.second.dst != stage); // no slot reuse before retire
        token = next_token++;
        jobs.emplace(token, Job{dst, src, bytes, dtype});
        stages.push_back(stage); chunks.push_back(bytes); tokens.push_back(token);
        return {};
    }
    WaitStatus poll(uint64_t token) override {
        auto& job = jobs.at(token); CHECK(!job.done);
        if (stall || token == hold_token) return {};
        job.done = true;
        if (static_cast<int>(token) == fail_poll) return {Completion::Failed, {ErrorCode::ExecutionFailed, "copy EFAULT"}};
        std::memcpy(reinterpret_cast<void*>(job.dst), reinterpret_cast<void*>(job.src), static_cast<size_t>(job.bytes));
        return {Completion::Complete, {}};
    }
    void clean() const { CHECK(registrations.empty() && pins == unpins); }
};
UserptrStaging::Config config(const Fake& f) { return {true, 0, f.gpu, f.page}; }
Copy descriptor(std::vector<uint8_t>& host, std::vector<uint8_t>& gpu, bool upload, uint64_t n, DType dtype = DType::U8) {
    DeviceBuffer h{host_device, reinterpret_cast<uint64_t>(host.data()), host.size(), dtype};
    DeviceBuffer d{0, reinterpret_cast<uint64_t>(gpu.data()), gpu.size(), dtype};
    return {upload ? h : d, upload ? d : h, 3, 5, n, upload ? CopyKind::H2D : CopyKind::D2H};
}
void transfers() {
    for (bool upload : {false, true}) for (auto dtype : {DType::U8, DType::F32, DType::F16, DType::BF16, DType::I8, DType::U32}) {
        Fake f;
        UserptrStaging t(f, config(f)); CHECK(!t.initialize());
        CHECK(t.kind() == Kind::UserptrStaging && t.rank_count() == 1);
        CHECK(t.capabilities(host_device, 0).userptr && t.capabilities(0, host_device).userptr);
        CHECK(!t.capabilities(0, 0).userptr && !t.capabilities(host_device, 1).userptr);
        CHECK(!t.capabilities(host_device, 0).peer_access);
        const size_t n = 3 * f.page + 17;
        std::vector<uint8_t> host(n + 11, 0xA5), gpu(n + 11, 0x5A);
        auto c = descriptor(host, gpu, upload, n, dtype);
        auto& src = upload ? host : gpu; auto& dst = upload ? gpu : host;
        for (size_t i = 0; i < n; ++i) src[i + 3] = static_cast<uint8_t>(i * 13 + 19);
        const auto expected = src;
        auto s = t.submit(c); CHECK(!s.error && s.ticket.value && f.jobs.empty());
        CHECK(t.submit(c).error.code == ErrorCode::Busy);
        c.bytes = 0; // descriptor is copied
        CHECK(t.wait(s.ticket, Timeout::zero()).completion == Completion::Pending);
        CHECK(f.jobs.size() == 2 && f.stages[0] != f.stages[1]);
        CHECK(t.wait(s.ticket, Timeout::max()).completion == Completion::Complete);
        CHECK(t.wait(s.ticket, Timeout::zero()).completion == Completion::Complete);
        CHECK(std::memcmp(dst.data() + 5, expected.data() + 3, n) == 0);
        CHECK(dst[4] == (upload ? 0x5A : 0xA5) && dst[n + 5] == (upload ? 0x5A : 0xA5));
        CHECK((f.chunks == std::vector<uint64_t>{f.page, f.page, f.page, 17}));
        CHECK(f.stages[0] == f.stages[2] && f.stages[1] == f.stages[3]);
        for (const auto& j : f.jobs) CHECK(j.second.dtype == dtype);
        auto zero = descriptor(host, gpu, upload, 0, dtype);
        auto s2 = t.submit(zero); CHECK(s2.ticket.value > s.ticket.value);
        CHECK(t.wait(s2.ticket, Timeout::zero()).completion == Completion::Complete);
        CHECK(!t.close()); f.clean();
    }
}
void packed_transfers() {
    const std::pair<DType, size_t> types[] = {{DType::Q8_0, 34}, {DType::Q4_K, 144},
                                             {DType::MXFP4, 17}, {DType::Q4_0, 18}};
    for (const auto& type : types) for (bool upload : {false, true}) {
        Fake f; UserptrStaging t(f, config(f)); CHECK(!t.initialize());
        const size_t block = type.second;
        const size_t n = (f.page * 3 / block + 1) * block;
        std::vector<uint8_t> host(n + 2 * block, 0x13), gpu(host.size(), 0x27);
        auto c = descriptor(host, gpu, upload, n, type.first);
        c.source_offset_bytes = block; c.destination_offset_bytes = 2 * block;
        for (auto mutation : {0, 1, 2, 3}) {
            auto bad = c;
            if (mutation == 0) --bad.bytes;
            if (mutation == 1) ++bad.source_offset_bytes;
            if (mutation == 2) ++bad.destination_offset_bytes;
            if (mutation == 3) --bad.source.bytes;
            CHECK(t.submit(bad).error.code == ErrorCode::InvalidInput);
            CHECK(f.jobs.empty());
        }
        auto& src = upload ? host : gpu; auto& dst = upload ? gpu : host;
        for (size_t i = 0; i < n; ++i) src[i + block] = static_cast<uint8_t>(i * 11);
        const auto expected = src;
        auto s = t.submit(c); CHECK(!s.error);
        CHECK(t.wait(s.ticket, Timeout::max()).completion == Completion::Complete);
        CHECK(std::memcmp(expected.data() + block, dst.data() + 2 * block, n) == 0);
        for (const auto& j : f.jobs) CHECK(j.second.dtype == type.first);
        CHECK(!t.close()); f.clean();
    }
}
void failures() {
    for (int e : {EINVAL, ENOMEM, EFAULT}) for (int slot : {1, 2}) for (bool map : {false, true}) for (bool partial : {false, true}) {
        Fake f; f.failure_errno = e;
        if (map) { f.fail_map = slot; f.partial_map = partial; } else f.fail_alloc = slot;
        UserptrStaging t(f, config(f)); CHECK(t.initialize()); f.clean();
        CHECK(!t.close());
    }
    for (int mode = 0; mode < 3; ++mode) {
        Fake f; f.fail_pin = mode == 0; f.short_map = mode == 1;
        auto cfg = config(f); if (mode == 2) cfg.chunk_bytes += 1;
        UserptrStaging t(f, cfg); CHECK(t.initialize()); CHECK(!t.close()); f.clean();
    }
    for (bool unmap : {false, true}) {
        Fake f; UserptrStaging t(f, config(f)); CHECK(!t.initialize());
        f.fail_unmap = unmap; f.fail_free = !unmap;
        CHECK(t.close()); CHECK(!f.registrations.empty() && f.unpins == 0);
        CHECK(!t.capabilities(host_device, 0).userptr);
        f.fail_unmap = f.fail_free = false; CHECK(!t.close()); f.clean();
    }
    for (int slot : {1, 2}) {
        Fake f; f.fail_pin_at = slot;
        UserptrStaging t(f, config(f)); CHECK(t.initialize()); f.clean();
        CHECK(f.pins == slot - 1 && f.alloc_count == slot - 1);
    }
    for (bool partial : {false, true}) {
        Fake f; UserptrStaging t(f, config(f)); CHECK(!t.initialize());
        f.fail_unmap = partial; f.partial_unmap = partial; f.short_unmap = !partial;
        CHECK(t.close()); CHECK(f.registrations.size() == 2 && f.unpins == 0);
        for (const auto& r : f.registrations) CHECK(r.second.mapped == !partial);
        f.fail_unmap = f.short_unmap = false;
        CHECK(!t.close()); f.clean(); // partial success must not unmap twice
    }
    for (bool unmap : {false, true}) {
        Fake f; f.fail_map = 2; f.partial_map = true;
        f.fail_unmap = unmap; f.fail_free = !unmap;
        UserptrStaging t(f, config(f)); CHECK(t.initialize());
        CHECK(f.registrations.size() == 2 && f.unpins == 0);
        CHECK(t.initialize().code == ErrorCode::Busy);
        f.fail_unmap = f.fail_free = false;
        CHECK(!t.close()); f.clean();
        f.fail_map = 0;
        CHECK(!t.initialize()); CHECK(!t.close()); f.clean();
    }
    for (bool enqueue : {false, true}) {
        Fake f; UserptrStaging t(f, config(f)); CHECK(!t.initialize());
        std::vector<uint8_t> a(f.page * 4), b(a.size());
        auto c = descriptor(a, b, true, f.page * 3);
        f.stall = true;
        if (enqueue) f.fail_enqueue = 2; else f.fail_poll = 1;
        auto s = t.submit(c); CHECK(!s.error);
        auto w = t.wait(s.ticket, Timeout::zero()); CHECK(w.completion == Completion::Pending);
        CHECK(t.close().code == ErrorCode::Busy);
        f.stall = false;
        w = t.wait(s.ticket, Timeout::max()); CHECK(w.completion == Completion::Failed && w.error);
        for (const auto& j : f.jobs) CHECK(j.second.done);
        CHECK(t.wait(s.ticket, Timeout::zero()).completion == Completion::Failed);
        CHECK(!t.close()); f.clean();
    }
}
void out_of_order() {
    for (bool fail : {false, true}) {
        Fake f; UserptrStaging t(f, config(f)); CHECK(!t.initialize());
        std::vector<uint8_t> host(f.page * 4, 0), gpu(host.size(), 0x37);
        auto c = descriptor(host, gpu, false, f.page * 3);
        auto s = t.submit(c); CHECK(!s.error);
        CHECK(t.wait(s.ticket, Timeout::zero()).completion == Completion::Pending);
        f.hold_token = fail ? 2 : 1;
        if (fail) f.fail_poll = 1;
        CHECK(t.wait(s.ticket, Timeout::zero()).completion == Completion::Pending);
        CHECK(t.close().code == ErrorCode::Busy);
        if (!fail) {
            CHECK(f.stages.size() == 3 && f.stages[1] == f.stages[2]);
            CHECK(!f.jobs.at(1).done && f.jobs.at(2).done);
            CHECK(host[5] == 0 && host[5 + f.page] == 0x37);
        } else CHECK(f.enqueues == 2); // stop scheduling but drain second GPU access
        f.hold_token = 0;
        CHECK(t.wait(s.ticket, Timeout::max()).completion == (fail ? Completion::Failed : Completion::Complete));
        if (!fail) CHECK(std::memcmp(host.data() + 5, gpu.data() + 3, f.page * 3) == 0);
        CHECK(!t.close()); f.clean();
    }
}
void validation_and_timeout() {
    Fake f; UserptrStaging disabled(f, {}); CHECK(disabled.initialize().code == ErrorCode::Unsupported);
    UserptrStaging t(f, config(f)), other(f, config(f)); CHECK(!t.initialize());
    std::vector<uint8_t> a(f.page * 4), b(a.size());
    auto c = descriptor(a, b, true, f.page * 3);
    auto reject = [&](Copy bad) { auto s = t.submit(bad); CHECK(s.error && !s.ticket.value && f.jobs.empty()); };
    auto bad = c; bad.source.dtype = DType::I8; reject(bad);
    for (auto dtype : {DType::Q8_0, DType::Q4_K, DType::MXFP4, DType::Q4_0, static_cast<DType>(999)}) {
        bad = c; bad.source.dtype = bad.destination.dtype = dtype; reject(bad);
    }
    bad = c; bad.source.alignment_bytes = 3; reject(bad);
    bad = c; bad.source.alignment_bytes = 2; bad.source.address |= 1; reject(bad);
    bad = c; bad.source.address_kind = AddressKind::RegisteredHandle; reject(bad);
    bad = c; bad.bytes = a.size(); reject(bad);
    bad = c; bad.source_offset_bytes = std::numeric_limits<uint64_t>::max(); reject(bad);
    bad = c; bad.destination.address = std::numeric_limits<uint64_t>::max() - 3; reject(bad);
    bad = c; bad.destination.address = bad.source.address; reject(bad);
    bad = c; bad.destination_rank = 1; reject(bad);
    bad = c; bad.source.device_index = 0; reject(bad);
    bad = c; bad.kind = CopyKind::D2D; reject(bad);
    CHECK(t.submit(AllReduce{}).error.code == ErrorCode::Unsupported);
    auto s = t.submit(c); CHECK(!s.error);
    CHECK(t.wait({}, Timeout::zero()).error.code == ErrorCode::InvalidInput);
    CHECK(other.wait(s.ticket, Timeout::zero()).error.code == ErrorCode::InvalidInput);
    CHECK(t.wait({s.ticket.value + 1, s.ticket.issuer}, Timeout::zero()).error.code == ErrorCode::InvalidInput);
    CHECK(t.wait(s.ticket, Timeout(-1)).error.code == ErrorCode::InvalidInput);
    CHECK(f.jobs.empty());
    f.stall = true;
    auto w = t.wait(s.ticket, std::chrono::milliseconds(1));
    CHECK(w.completion == Completion::Pending && w.error.code == ErrorCode::Timeout);
    CHECK(t.submit(c).error.code == ErrorCode::Busy && t.close().code == ErrorCode::Busy);
    f.stall = false;
    CHECK(t.wait(s.ticket, Timeout::max()).completion == Completion::Complete);
    CHECK(!t.close()); f.clean();
}
#ifndef VJ211_RIG
int main() {
    transfers(); packed_transfers(); failures(); out_of_order(); validation_and_timeout();
    std::cout << "USERPTR staging: alignment, odd chunks, ping-pong ordering, ioctl arguments, rollback, dtype, tickets and timeout PASS\n";
}
#else
#include "core/kfd_runtime.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <atomic>
// Qualification-only engine: existing runtime u32 kernel, synchronous within
// wait-driven progress. It does NOT claim DMA/CPU overlap or byte-tail support.
struct RigEngine final : CopyEngine {
    vegajet::kfd::Runtime& runtime;
    uint64_t next = 0;
    explicit RigEngine(vegajet::kfd::Runtime& r) : runtime(r) {}
    Error enqueue(uint64_t dst, uint64_t src, uint64_t n, DType, uint64_t& token) override {
        if ((dst | src | n) % 4) return {ErrorCode::Unsupported, "rig u32 engine requires word alignment"};
        const auto* kernel = runtime.get_kernel(0, "kfd_memcpy_u32");
        if (!kernel) return {ErrorCode::Unsupported, "missing kfd_memcpy_u32 code object"};
        struct { uint64_t dst, src, count; } args{dst, src, n / 4};
        const auto grid = static_cast<uint32_t>(((args.count + 255) / 256) * 256);
        // A runtime timeout does not establish quiescence. Abort this rig-only
        // process instead of returning a terminal transport failure with live DMA.
        CHECK(runtime.dispatch_sync(0, *kernel, grid, 1, 1, 256, 1, 1, &args, sizeof(args)));
        token = ++next;
        return {};
    }
    WaitStatus poll(uint64_t) override { return {Completion::Complete, {}}; }
};
int main(int argc, char** argv) {
    CHECK(argc == 2);
    const bool bar = std::string(argv[1]) == "--rig-bar";
    CHECK(bar || std::string(argv[1]) == "--rig-userptr");
    // Invocation MUST be inside rig_queue, never from CPU ctest.
    vegajet::kfd::Runtime runtime;
    std::string err;
    CHECK(runtime.init(0.125, 4, &err));
    CHECK(runtime.load_hsaco_dir(vegajet::kfd::resolve_hsaco_dir(), &err));
    CHECK(!runtime.devices().empty());
    const int fd = ::open("/dev/kfd", O_RDWR | O_CLOEXEC);
    CHECK(fd >= 0);
    RigEngine engine(runtime);
    IoctlKfdOps ops(fd, engine);
    UserptrStaging staging(ops, {true, 0, runtime.devices()[0].gpu_id, 4 * 1024 * 1024});
    CHECK(!staging.initialize());
    constexpr size_t total = size_t{1} << 30;
    constexpr size_t block = total / 2;
    void* reservation = ::mmap(nullptr, total, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    CHECK(reservation != MAP_FAILED);
    const uint64_t gpu_va = reinterpret_cast<uint64_t>(reservation);
    std::array<uint64_t, 2> handles{};
    std::array<void*, 2> cpu{};
    uint32_t gpu_id = runtime.devices()[0].gpu_id;
    for (size_t i = 0; i < 2; ++i) {
        kfd_ioctl_alloc_memory_of_gpu_args a{};
        a.va_addr = gpu_va + i * block; a.size = block; a.gpu_id = gpu_id;
        a.flags = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                  KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
        if (bar) a.flags |= KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC;
        CHECK(ops.control(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &a) == 0);
        handles[i] = a.handle;
        kfd_ioctl_map_memory_to_gpu_args m{};
        m.handle = a.handle; m.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id); m.n_devices = 1;
        CHECK(ops.control(AMDKFD_IOC_MAP_MEMORY_TO_GPU, &m) == 0 && m.n_success == 1);
        if (bar) {
            cpu[i] = ::mmap(nullptr, block, PROT_READ | PROT_WRITE, MAP_SHARED,
                            runtime.devices()[0].drm_fd, static_cast<off_t>(a.mmap_offset));
            CHECK(cpu[i] != MAP_FAILED); // unavailable BAR is a refusal, not a pass
        }
    }
    std::vector<uint8_t> source(total), destination(total, 0);
    for (size_t i = 0; i < total; ++i) source[i] = static_cast<uint8_t>((i * 13 + (i >> 20) * 7) ^ (i >> 8));
    DeviceBuffer h{host_device, reinterpret_cast<uint64_t>(source.data()), total, DType::U8};
    DeviceBuffer d{0, gpu_va, total, DType::U8};
    auto transfer = [&](Copy c) {
        auto s = staging.submit(c); CHECK(!s.error);
        CHECK(staging.wait(s.ticket, Timeout::max()).completion == Completion::Complete);
    };
    auto begin = std::chrono::steady_clock::now();
    if (bar) {
        for (size_t i = 0; i < 2; ++i) std::memcpy(cpu[i], source.data() + i * block, block);
        std::atomic_thread_fence(std::memory_order_seq_cst);
    } else transfer({h, d, 0, 0, total, CopyKind::H2D});
    const double upload_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    h.address = reinterpret_cast<uint64_t>(destination.data());
    // Always GPU-read the result via USERPTR first, so a BAR CPU cache echo
    // cannot masquerade as VRAM correctness.
    transfer({d, h, 0, 0, total, CopyKind::D2H});
    CHECK(source == destination);
    std::fill(destination.begin(), destination.end(), 0);
    begin = std::chrono::steady_clock::now();
    if (bar) {
        for (size_t i = 0; i < 2; ++i) std::memcpy(destination.data() + i * block, cpu[i], block);
    } else transfer({d, h, 0, 0, total, CopyKind::D2H});
    const double download_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
    CHECK(source == destination);
    CHECK(!staging.close());
    for (size_t i = 0; i < 2; ++i) {
        if (bar) CHECK(::munmap(cpu[i], block) == 0);
        kfd_ioctl_unmap_memory_from_gpu_args u{};
        u.handle = handles[i]; u.device_ids_array_ptr = reinterpret_cast<uint64_t>(&gpu_id); u.n_devices = 1;
        CHECK(ops.control(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &u) == 0 && u.n_success == 1);
        kfd_ioctl_free_memory_of_gpu_args f{}; f.handle = handles[i];
        CHECK(ops.control(AMDKFD_IOC_FREE_MEMORY_OF_GPU, &f) == 0);
    }
    CHECK(::munmap(reservation, total) == 0);
    CHECK(::close(fd) == 0);
    runtime.shutdown();
    std::cout << "VJ-211 " << (bar ? "BAR" : "USERPTR") << " 1 GiB bit-exact PASS; H2D GiB/s="
              << 1.0 / upload_s << " D2H GiB/s=" << 1.0 / download_s << '\n';
}
#endif
