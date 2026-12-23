// SPDX-License-Identifier: AGPL-3.0-only
// No hardware. Real queue code linked with wrapped syscalls and anonymous memory.
#include "core/kfd_aql.hpp"
#include "core/gpu_select.hpp"
#include "core/host_preflight.hpp"
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <linux/kfd_ioctl.h>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstdarg>
#include <set>
#include <string>
#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace {
constexpr int fake_fd = 77777;
constexpr uint32_t cwsr = 65536, stack = 4096;
constexpr uint64_t doorbell_offset = 128;
enum class Case { One, Three, ShortMap, BadVa, BadRing, FailFirst, FailSecond, FailDoorbell, Barrier,
                  DestroyEioOne, DestroyEioMid, SdmaTimeout,
                  // Idle preflight: the queue state is NOT idle, so shutdown must refuse before any DESTROY.
                  IdleAqlBusy, IdlePtrBusy, IdleRptrBad, IdlePartial, IdleDelayedPeer,
                  IdleSdmaBusy, IdleSdmaFence, IdleSdmaPartial };
bool idle_case(Case c) { return c >= Case::IdleAqlBusy; }
// Cases that latch the sticky poison: each runs in a forked child so the process-wide latch cannot leak.
bool poison_case(Case c) {
    return c == Case::DestroyEioOne || c == Case::DestroyEioMid || c == Case::SdmaTimeout || idle_case(c);
}
struct Trace {
    Case mode{};
    int destroy_errno = EIO;
    bool interrupt_first = false, rollback = false, sdma_destroy = false;
    unsigned created = 0, destroyed = 0, maps = 0, allocations = 0, frees = 0;
    unsigned unmaps = 0, closes = 0, ioctls = 0, destroy_calls[3]{}, destroy_failed = 0;
    bool armed = false;      // set once the injected DESTROY error has been returned
    unsigned frees_after_fault = 0, unmaps_after_fault = 0;
    uint64_t ctx[3]{};
    std::set<uint64_t> live_control_handles;
    uint64_t controls[3]{};
} trace;
}

// Not linked into this target. prepare_compute() references them only after the poison gate, so reaching one
// means a poisoned process got past its refusal.
namespace vegajet::preflight {
ArenaCheck check_runtime_free_memory(const std::vector<kfd::DeviceInfo>&, double, const std::string&) { std::abort(); }
std::string device_open_hint(int) { std::abort(); }
}
namespace vegajet::gpusel {
bool parse(const std::string&, Selection&, std::string*) { std::abort(); }
bool pick(const Selection&, size_t, std::vector<size_t>&, std::string*) { std::abort(); }
}

extern "C" int __wrap_open(const char*, int, ...) { std::abort(); }
extern "C" int __real_close(int);
extern "C" int __wrap_close(int fd) {
    assert(fd == fake_fd && trace.live_control_handles.empty());
    ++trace.closes;
    return 0;
}
extern "C" int __wrap_ioctl(int fd, unsigned long op, ...) {
    assert(fd == fake_fd);
    va_list args;
    va_start(args, op);
    void* p = va_arg(args, void*);
    va_end(args);
    ++trace.ioctls;
    if (op == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU) {
        auto& a = *static_cast<kfd_ioctl_alloc_memory_of_gpu_args*>(p);
        a.handle = ++trace.allocations;
        return 0;
    }
    if (op == AMDKFD_IOC_MAP_MEMORY_TO_GPU) {
        auto& a = *static_cast<kfd_ioctl_map_memory_to_gpu_args*>(p);
        ++trace.maps;
        a.n_success = trace.mode == Case::ShortMap && trace.maps == 4 ? 0 : a.n_devices;
        return 0;
    }
    if (op == AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU) {
        auto& a = *static_cast<kfd_ioctl_unmap_memory_from_gpu_args*>(p);
        ++trace.unmaps;
        if (trace.armed) ++trace.unmaps_after_fault;
        assert(!trace.live_control_handles.count(a.handle));
        a.n_success = a.n_devices;
        return 0;
    }
    if (op == AMDKFD_IOC_FREE_MEMORY_OF_GPU) {
        auto& a = *static_cast<kfd_ioctl_free_memory_of_gpu_args*>(p);
        if (trace.armed) ++trace.frees_after_fault;
        assert(!trace.live_control_handles.count(a.handle));
        ++trace.frees;
        return 0;
    }
    if (op == AMDKFD_IOC_CREATE_QUEUE) {
        auto& a = *static_cast<kfd_ioctl_create_queue_args*>(p);
        const unsigned rank = trace.created++;
        assert(rank < 3 && a.gpu_id == rank + 1);
        assert(a.ctx_save_restore_address == trace.ctx[rank]);
        assert(a.ctx_save_restore_size == cwsr + stack && a.ctl_stack_size == stack);
        assert(a.ring_size == 2048 * 64 && a.read_pointer_address == a.write_pointer_address + 0x48);
        if (trace.mode == Case::FailFirst || (trace.mode == Case::FailSecond && rank == 1)) {
            errno = EIO;
            return -1;
        }
        a.queue_id = rank; // zero is a valid queue ID
        a.doorbell_offset = doorbell_offset;
        trace.live_control_handles.insert(trace.controls[rank]);
        return 0;
    }
    if (op == AMDKFD_IOC_DESTROY_QUEUE) {
        const auto id = static_cast<kfd_ioctl_destroy_queue_args*>(p)->queue_id;
        if (trace.sdma_destroy) {
            assert(id == 7 && !trace.destroy_failed);
            ++trace.destroy_failed;
            trace.armed = true;
            errno = EIO;
            return -1;
        }
        assert(id < 3);
        ++trace.destroy_calls[id];
        if (trace.interrupt_first && trace.destroy_calls[id] == 1) { errno = EINTR; return -1; }
        const bool inject = ((trace.mode == Case::DestroyEioOne || trace.rollback) && id == 0) ||
                            (trace.mode == Case::DestroyEioMid && id == 1);
        if (inject) {   // the driver is assumed to keep owning the queue
            trace.armed = true;
            ++trace.destroy_failed;
            errno = trace.destroy_errno;
            return -1;
        }
        assert(trace.live_control_handles.erase(trace.controls[id]) == 1);
        ++trace.destroyed;
        return 0;
    }
    std::abort();
}
extern "C" void* __real_mmap(void*, size_t, int, int, int, off_t);
extern "C" void* __wrap_mmap(void* a, size_t n, int prot, int flags, int fd, off_t off) {
    if (fd == -1) return __real_mmap(a, n, prot, flags, fd, off);
    assert(fd == fake_fd);
    if (!a && trace.mode == Case::FailDoorbell) { errno = ENOMEM; return MAP_FAILED; }
    // Replace only mappings the runtime has already reserved with NOREPLACE.
    return __real_mmap(a, n, prot, MAP_PRIVATE | MAP_ANONYMOUS | (a ? MAP_FIXED : 0), -1, 0);
}

namespace vegajet::kfd {
struct QueueStartupTest {
    static void prebaked() {
        constexpr size_t n = 1233;  // 616 model dispatches and 617 timestamp dispatches.
        std::vector<AqlDispatchPacket> ring(2048);
        std::vector<uint8_t> kernargs(2048 * 1024);
        uint64_t read = 0, write = 0, bell = UINT64_MAX;
        AmdSignal signal{};
        Device d;
        d.open_ = true;
        d.queues_.resize(1);
        d.active_compute_ranks_ = 1;
        auto& q = d.queues_[0];
        q.queue_active = true;
        q.ring_packets = ring.size();
        q.ring_buf.host_ptr = ring.data();
        q.kernarg_host = kernargs.data();
        q.kernarg_va = 0x100000;
        q.read_ptr = &read;
        q.write_ptr = &write;
        q.doorbell = &bell;
        q.completion_sig = &signal;
        assert(!d.uses_vram_kernargs(0));
        q.kernarg_vram = 1;
        assert(d.uses_vram_kernargs(0) && !d.uses_vram_kernargs(1));
        q.deferred_hdr.resize(ring.size());
        LoadedKernel kernel{};
        kernel.kd_gpu_va = 0x6000;
        uint32_t arg = 42;
        std::vector<AqlPrebakedDispatch> specs(n);
        for (auto& s : specs) {
            s.kernel = &kernel;
            s.grid_x = s.block_x = 1;
            s.kernargs = &arg;
            s.kernarg_bytes = sizeof arg;
            s.rank_local = true;
        }
        specs[3].system_collective = 1;
        std::string why;
        const auto limit = q.ring_guard.limit;
        q.ring_guard.limit = 16;
        assert(d.submit_prebaked(0, specs, &why, false) == PrebakedStatus::Error);
        assert(q.next_write_idx == 0 && q.kernarg_slot == 0 && signal.value == 0);
        q.ring_guard.limit = limit;
        d.dlog_fd_ = fake_fd;
        assert(d.submit_prebaked(0, specs, &why, false) == PrebakedStatus::Fallback);
        assert(why.find("VEGAJET_DISPATCH_LOG") != std::string::npos);
        d.dlog_fd_ = -1;
        assert(d.submit_prebaked(0, specs, &why, false) == PrebakedStatus::Submitted);
        assert(write == 0 && bell == UINT64_MAX && q.next_write_idx == n + 1);
        assert(d.publish_prebaked(0));
        assert(write == n + 1 && bell == n && q.kernarg_flushes == 1);
        assert(ring[3].header == make_aql_header(kPacketTypeKernelDispatch, true, kFenceScopeSystem, kFenceScopeSystem));
        assert(ring[4].header == make_aql_header(kPacketTypeKernelDispatch, true, kFenceScopeAgent, kFenceScopeAgent));
        assert(ring[n].header == make_aql_header(kPacketTypeBarrierAnd, true, kFenceScopeSystem, kFenceScopeSystem));
        assert(kernargs[0] == 42);
        read = write;
        signal.value = 0;
        assert(d.wait_idle(0));
        assert(q.kernarg_slot == 0);
        const auto* cached_packets = q.prebaked.packets.data();
        uint32_t replacement = 63;
        for (auto& s : specs) s.kernargs = &replacement;
        assert(d.submit_prebaked(0, specs, &why, false) == PrebakedStatus::Submitted);
        assert(q.prebaked.packets.data() == cached_packets);
        assert(write == n + 1 && bell == n);
        assert(d.publish_prebaked(0));
        assert(write == 2 * (n + 1) && bell == write - 1 && q.kernarg_flushes == 2);
        assert(kernargs[0] == 63);
        read = write;
        signal.value = 0;
        assert(d.wait_idle(0));
        d.queues_.clear();  // This queue owns no KFD resources.
    }

    static void run(Case mode) {
        Device d;
        assert(d.begin_lifetime());
        d.devices_.resize(3);
        d.queues_.resize(3);
        d.kfd_fd_ = fake_fd;
        d.open_ = true;
        // Keep the mock aperture in application memory above the x86-64 ASan shadow gap.
        d.va_cursor_ = 1ull << 45;
        d.va_limit_ = d.va_cursor_ + (1ull << 39) - (1ull << 36);
        for (unsigned i = 0; i < 3; ++i) {
            auto& info = d.devices_[i];
            info.gpu_id = i + 1;
            info.drm_fd = fake_fd;
            info.cwsr_size = cwsr;
            info.ctl_stack_size = stack;
            d.all_gpu_ids_.push_back(i + 1);
            const bool ok = d.prepare_aql_queue(i);
            if (mode == Case::ShortMap) { assert(!ok && !trace.created); return; }
            assert(ok && d.queues_[i].cwsr_buf.va);
            trace.ctx[i] = d.queues_[i].cwsr_buf.va;
            trace.controls[i] = d.queues_[i].rw_ptr_buf.handle;
        }
        assert(!trace.created && d.wait_idle(1, 100));
        d.ring_doorbell(2);
        auto& q = d.queues_[0];
        if (mode == Case::BadVa) q.rw_ptr_buf.va += 4096;
        if (mode == Case::BadRing) ++q.ring_packets;
        LoadedKernel k{};
        k.name = "cpu_mock";
        auto enqueue = [&] { return d.enqueue_kernel(0, k, 64, 1, 1, 64, 1, 1, nullptr, 0); };
        assert(!enqueue() && !d.submit_batch(0) && !trace.created && !q.next_write_idx);
        std::string err;
        const bool tp = mode == Case::Three || mode == Case::FailSecond || mode == Case::DestroyEioMid || idle_case(mode);
        const bool ready = d.activate_compute_ranks(tp ? 3 : 1, &err);
        const bool success = mode == Case::One || mode == Case::Three || mode == Case::Barrier || poison_case(mode);
        assert(ready == success);
        if (!ready) {
            assert(!err.empty() && !enqueue() && !d.submit_batch(0));
            assert(!d.activate_compute_ranks(1, &err));
            if (mode == Case::BadVa || mode == Case::BadRing) assert(!trace.created);
            if (trace.rollback) {
                // Activation already called shutdown. Both CREATE attempts count, only rank 0 was live.
                assert(trace.created == 2 && d.queues_[0].queue_active && !d.queues_[1].queue_active);
                assert(trace.destroy_calls[0] == 1 && trace.destroy_failed == 1 && trace.destroy_calls[1] == 0);
                assert(d.poisoned_ && Device::process_poisoned());
                assert(trace.live_control_handles.count(trace.controls[0]) == 1);
                const unsigned before = trace.ioctls;
                d.shutdown();
                assert(trace.ioctls == before);
            }
            return; // deliberately exercise destructor-only cleanup
        }
        assert(trace.created == (tp ? 3u : 1u));
        assert(!d.activate_compute_ranks(1, &err));
        assert(reinterpret_cast<uintptr_t>(q.doorbell) == reinterpret_cast<uintptr_t>(q.doorbell_map) + doorbell_offset);
        if (!tp) assert(!d.queues_[1].queue_active && !d.submit_batch(1));
        if (mode != Case::Barrier) assert(enqueue() && enqueue());
        assert(d.submit_batch(0) && *q.write_ptr == (mode == Case::Barrier ? 1u : 3u));
        q.completion_sig->value = 0;
        if (mode == Case::SdmaTimeout) {
            // Host-only ring: no consumer advances the fence. Exercise the real bounded wait.
            fake_sdma(d, 0, 0, 0, 0, 0, 0, 0);
            d.sdma_errors_.resize(3);
            auto& copy = d.sdma_[0];
            static uint32_t ring[1024]{};
            static uint64_t doorbell = 0;
            copy.ring_buf.host_ptr = ring;
            copy.ring_bytes = sizeof ring;
            copy.doorbell = &doorbell;
            copy.fence_buf.va = 0x3000;
            const auto before = trace.ioctls;
            assert(!d.sdma_copy(0, 0x1000, 0x2000, 64, nullptr, nullptr, &err));
            assert(err.find("fence timeout") != std::string::npos && Device::process_poisoned());
            assert(copy.queue_active && copy.queue_id == 7 && copy.fence_seq == 1 && !copy.copies);
            assert(doorbell && doorbell == copy.write_cursor && !*copy.read_ptr);
            assert_poison_refusals(d, enqueue);
            assert(trace.ioctls == before && copy.fence_seq == 1 && doorbell == copy.write_cursor);
            return;
        }
        if (trace.sdma_destroy) {
            fake_sdma(d, 1, 64, 64, 64, 5, 5, 5);
            const auto log = capture_shutdown(d);
            assert(log.find("QUARANTINE rank=1 type=SDMA queue_id=7") != std::string::npos);
            assert(trace.destroy_failed == 1 && !trace.destroyed && d.sdma_[1].queue_active);
            assert(d.queues_[0].queue_active && trace.destroy_calls[0] == 0);
            assert_poison_refusals(d, enqueue);
            return;
        }
        if (!poison_case(mode)) { d.shutdown(); return; }
        if (idle_case(mode)) { idle_refusal(d, mode, enqueue); return; }
        poisoned_shutdown(d, mode, tp ? 3u : 1u, enqueue);
    }
    static std::string capture_shutdown(Device& d) {
        int pipefd[2];
        assert(pipe(pipefd) == 0);
        const int saved_err = dup(2);
        dup2(pipefd[1], 2);
        d.shutdown();
        std::fflush(stderr);
        dup2(saved_err, 2);
        __real_close(pipefd[1]);   // the test's own pipe is not a runtime close
        char buf[2048]{};
        const ssize_t n = read(pipefd[0], buf, sizeof buf - 1);
        __real_close(pipefd[0]);
        __real_close(saved_err);
        return std::string(buf, n > 0 ? static_cast<size_t>(n) : 0);
    }
    // Hand-built SDMA record: no ioctl, no device. Storage outlives the Device (static).
    static void fake_sdma(Device& d, size_t idx, uint64_t cursor, uint64_t wptr, uint64_t rptr, uint64_t seq, uint32_t slot,
                          uint32_t last_fence_word) {
        static uint64_t wp[3], rp[3];
        static uint32_t fences[3][16];
        d.sdma_.resize(3);
        auto& s = d.sdma_[idx];
        wp[idx] = wptr; rp[idx] = rptr;
        for (auto& w : fences[idx]) w = 0;
        fences[idx][(slot + 15u) % 16u] = last_fence_word;
        s.gpu_idx = static_cast<uint32_t>(idx);
        s.queue_id = 7;
        s.queue_active = true;
        s.write_ptr = &wp[idx];
        s.read_ptr = &rp[idx];
        s.fence_buf.host_ptr = fences[idx];
        s.write_cursor = cursor;
        s.fence_seq = seq;
        s.fence_slot = slot;
    }
    // Poisoned device: every entry point refuses with zero syscalls and no host-visible side effect.
    template <class Enqueue>
    static void assert_poison_refusals(Device& d, Enqueue enqueue) {
        const unsigned before = trace.ioctls;
        std::string err;
        assert(!d.activate_compute_ranks(1, &err));
        d.active_compute_ranks_ = 3;   // white-box: the poison gate itself must refuse, not the rank count
        assert(!enqueue() && !d.submit_batch(0) && !d.submit_batch(2));
        assert(!d.sdma_copy(0, 0x1000, 0x2000, 64, nullptr, nullptr, &err));
        // direct doorbell path: a new write index must reach neither the write pointer nor the doorbell
        auto& q = d.queues_[0];
        assert(q.doorbell && q.write_ptr);
        const uint64_t wp = *q.write_ptr, db = *q.doorbell, next = q.next_write_idx;
        q.next_write_idx += 1;
        d.ring_doorbell(0);
        assert(*q.write_ptr == wp && *q.doorbell == db);
        q.next_write_idx = next;
        // allocation paths: no ioctl, no VA consumed
        const uint64_t va = d.va_cursor_;
        KfdBuffer b{};
        void* page = aligned_alloc(4096, 4096);
        assert(page);
        assert(!d.alloc_vram(0, 4096, 0, b, false) && !d.alloc_userptr_pinned(4096, b, false) &&
               !d.register_userptr_pinned(page, 4096, b, false) && !d.alloc_queue_gtt(0, 4096, 0, b) &&
               !d.map_to_gpus(b, {1u}));
        std::free(page);
        assert(d.va_cursor_ == va && trace.ioctls == before);
        {
            Device fresh;   // __wrap_open aborts if this ever reaches /dev/kfd
            assert(!fresh.prepare_compute(1.0, 1, &err) && !err.empty());
            assert(!fresh.init(1.0, 1, &err) && !fresh.open(&err));
        }
        d.shutdown();   // second shutdown: still no ioctl, free or close
        assert(trace.ioctls == before && trace.frees == 0 && trace.closes == 0);
    }
    // Idle preflight: shutdown must refuse BEFORE destroying any queue (all ranks scanned first).
    template <class Enqueue>
    static void idle_refusal(Device& d, Case mode, Enqueue enqueue) {
        // Controls: the healthy state is idle and the predicate is read-only (no latch, no syscall, no log).
        const unsigned before_ctl = trace.ioctls;
        assert(d.queues_idle_preflight(false) && !d.poisoned_ && !Device::process_poisoned());
        if (mode == Case::IdleSdmaBusy || mode == Case::IdleSdmaFence || mode == Case::IdleSdmaPartial) {
            fake_sdma(d, 1, 64, 64, 64, 5, 5, 5);   // idle: ptrs drained, last fence word == seq
            assert(d.queues_idle_preflight(false));
        }
        assert(trace.ioctls == before_ctl && !Device::process_poisoned());
        const char* type = "AQL";
        unsigned bad = 0;
        switch (mode) {
            case Case::IdleAqlBusy:   bad = 0; d.queues_[0].completion_sig->value = 1; break;   // batch in flight
            case Case::IdlePtrBusy:   bad = 1; *d.queues_[1].write_ptr = 1; break;              // published, never fenced
            case Case::IdleRptrBad:   bad = 0; *d.queues_[0].read_ptr = 99; break;              // rptr past wptr
            case Case::IdlePartial:   bad = 2; d.queues_[2].completion_sig = nullptr; break;    // active, half-built
            case Case::IdleDelayedPeer: bad = 2; d.queues_[2].completion_sig->value = 1; break; // ranks 0,1 idle, peer late
            case Case::IdleSdmaBusy:  type = "SDMA"; bad = 1; fake_sdma(d, 1, 64, 64, 32, 5, 5, 5); break;
            case Case::IdleSdmaFence: type = "SDMA"; bad = 1; fake_sdma(d, 1, 64, 64, 64, 5, 5, 4); break;
            case Case::IdleSdmaPartial: type = "SDMA"; bad = 1; d.sdma_[1].read_ptr = nullptr; break;
            default: std::abort();
        }
        assert(!d.queues_idle_preflight(false) && !Device::process_poisoned());   // still read-only when it says no
        const unsigned before = trace.ioctls;
        const std::string log = capture_shutdown(d);
        assert(log.find("QUARANTINE") != std::string::npos && log.find(std::string("type=") + type) != std::string::npos);
        assert(log.find("rank=" + std::to_string(bad)) != std::string::npos);
        // nothing at all happened to the hardware or to memory
        assert(trace.ioctls == before && trace.destroy_calls[0] == 0 && trace.destroy_calls[1] == 0 &&
               trace.destroy_calls[2] == 0 && trace.destroyed == 0 && trace.destroy_failed == 0);
        assert(trace.frees == 0 && trace.unmaps == 0 && trace.closes == 0);
        assert(d.poisoned_ && Device::process_poisoned());
        assert(d.queues_.size() == 3 && d.devices_.size() == 3 && d.kfd_fd_ == fake_fd);
        for (unsigned r = 0; r < 3; ++r) {
            assert(d.queues_[r].queue_active && d.queues_[r].queue_id == r && d.queues_[r].doorbell_map);   // no munmap
            assert(trace.live_control_handles.count(trace.controls[r]) == 1);
        }
        if (mode == Case::IdleDelayedPeer) {   // the late peer finishing afterwards must not un-poison anything
            d.queues_[2].completion_sig->value = 0;
            assert(d.queues_idle_preflight(false) && Device::process_poisoned());
            d.shutdown();
            assert(trace.ioctls == before && trace.destroyed == 0);
        }
        assert_poison_refusals(d, enqueue);
    }
    // Q1/Q2: DESTROY_QUEUE fails. Ownership is unknown, so nothing may be released and nothing may be reused.
    template <class Enqueue>
    static void poisoned_shutdown(Device& d, Case mode, unsigned ranks, Enqueue enqueue) {
        const std::string log = capture_shutdown(d);
        assert(log.find("QUARANTINE") != std::string::npos && log.find("type=AQL") != std::string::npos);
        assert(log.find("errno=" + std::to_string(trace.destroy_errno) + ":") != std::string::npos);
        const unsigned bad = mode == Case::DestroyEioMid ? 1u : 0u;
        assert(log.find("rank=" + std::to_string(bad)) != std::string::npos);
        assert(trace.destroy_failed == 1 && trace.destroy_calls[bad] == 1u + trace.interrupt_first);
        for (unsigned r = 0; r < ranks; ++r)   // ranks before the failing one are destroyed, later ones never touched
            assert(trace.destroy_calls[r] == (r <= bad ? 1u + trace.interrupt_first : 0u));
        assert(trace.frees == 0 && trace.unmaps == 0 && trace.closes == 0);
        assert(d.poisoned_ && Device::process_poisoned());
        assert(d.queues_.size() == 3 && d.queues_[bad].queue_active && d.queues_[bad].queue_id == bad);
        assert(trace.live_control_handles.count(trace.controls[bad]) == 1);
        // sticky refusal, with zero syscalls (the doorbell is already unmapped on this path: skip the doorbell probe)
        const unsigned before = trace.ioctls;
        std::string err;
        assert(!enqueue() && !d.submit_batch(0) && !d.activate_compute_ranks(1, &err));
        assert(!d.sdma_copy(0, 0x1000, 0x2000, 64, nullptr, nullptr, &err));
        {
            Device fresh;   // __wrap_open aborts if this ever reaches /dev/kfd
            assert(!fresh.prepare_compute(1.0, 1, &err) && !err.empty());
            assert(!fresh.init(1.0, 1, &err) && !fresh.open(&err));
        }
        d.shutdown();   // second shutdown: still no ioctl, free or close
        assert(trace.ioctls == before && trace.frees == 0 && trace.closes == 0);
    }
};
}
int main() {
    unsetenv("VEGAJET_QUEUE_USERPTR");
    setenv("VJ_AQL_PREBAKED", "1", 1);
    vegajet::kfd::QueueStartupTest::prebaked();
    // Poison cases first, one forked child each: the latch is process-wide and sticky by design.
    const auto isolated = [](Case mode, int error = EIO, bool interrupt = false, bool sdma = false) {
        std::fflush(nullptr);
        const pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0) {
            trace = Trace{};
            trace.mode = mode;
            trace.destroy_errno = error;
            trace.interrupt_first = interrupt;
            trace.rollback = mode == Case::FailSecond;
            trace.sdma_destroy = sdma;
            vegajet::kfd::QueueStartupTest::run(mode);   // destructor runs at scope exit and must stay a no-op
            assert(trace.frees == 0 && trace.unmaps == 0 && trace.closes == 0 && trace.frees_after_fault == 0);
            assert(!trace.live_control_handles.empty() && trace.allocations > 0);
            assert(trace.destroyed == (mode == Case::DestroyEioMid ? 1u : 0u));
            _exit(0);
        }
        int st = 0;
        assert(waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0);
    };
    for (Case mode : {Case::DestroyEioOne, Case::DestroyEioMid, Case::IdleAqlBusy, Case::IdlePtrBusy, Case::IdleRptrBad,
                      Case::IdlePartial, Case::IdleDelayedPeer, Case::IdleSdmaBusy, Case::IdleSdmaFence,
                      Case::IdleSdmaPartial}) isolated(mode);
    for (int error : {ETIME, EINVAL, ENOENT}) isolated(Case::DestroyEioOne, error);
    isolated(Case::DestroyEioOne, ENOENT, true);
    isolated(Case::FailSecond);
    isolated(Case::One, EIO, false, true);
    isolated(Case::SdmaTimeout);
    assert(!vegajet::kfd::Device::process_poisoned());   // parent is untouched: success controls run clean
    // A short MAP reply leaves the mapped device set unknowable: the BO is quarantined (no rollback UNMAP/FREE, no
    // host release, process latched) instead of being freed on a guess. Isolated: it sets the sticky latch.
    {
        const pid_t pid = fork();
        assert(pid >= 0);
        if (pid == 0) {
            trace = Trace{};
            trace.mode = Case::ShortMap;
            vegajet::kfd::QueueStartupTest::run(Case::ShortMap);   // asserts the activation failed, no queue was created
            assert(vegajet::kfd::Device::process_poisoned() && trace.created == 0);
            assert(trace.unmaps == 0 && trace.frees == 0 && trace.closes == 0 && trace.allocations > trace.frees);
            _exit(0);
        }
        int st = 0;
        assert(waitpid(pid, &st, 0) == pid && WIFEXITED(st) && WEXITSTATUS(st) == 0);
    }
    for (Case mode : {Case::One, Case::Three, Case::BadVa, Case::FailFirst,
                      Case::FailSecond, Case::FailDoorbell, Case::Barrier, Case::BadRing}) {
        trace = Trace{};
        trace.mode = mode;
        vegajet::kfd::QueueStartupTest::run(mode);
        assert(trace.live_control_handles.empty() && trace.allocations == trace.frees);
        const unsigned failures = mode == Case::FailFirst || mode == Case::FailSecond ? 1 : 0;
        assert(trace.destroyed + failures == trace.created);
    }
    std::puts("PASS: host-only startup, idle preflight, destroy errors, activation rollback and SDMA quarantine");
}
