// SPDX-License-Identifier: AGPL-3.0-only
// No hardware. Real queue code linked with wrapped syscalls and anonymous memory.
#include "core/kfd_device.hpp"
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <linux/kfd_ioctl.h>
#include <cassert>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstdarg>
#include <set>

namespace {
constexpr int fake_fd = 77777;
constexpr uint32_t cwsr = 65536, stack = 4096;
constexpr uint64_t doorbell_offset = 128;
enum class Case { One, Three, ShortMap, BadVa, BadRing, FailFirst, FailSecond, FailDoorbell, Barrier };
struct Trace {
    Case mode{};
    unsigned created = 0, destroyed = 0, maps = 0, allocations = 0, frees = 0;
    uint64_t ctx[3]{};
    std::set<uint64_t> live_control_handles;
    uint64_t controls[3]{};
} trace;
}

extern "C" int __wrap_open(const char*, int, ...) { std::abort(); }
extern "C" int __wrap_close(int fd) {
    assert(fd == fake_fd && trace.live_control_handles.empty());
    return 0;
}
extern "C" int __wrap_ioctl(int fd, unsigned long op, ...) {
    assert(fd == fake_fd);
    va_list args;
    va_start(args, op);
    void* p = va_arg(args, void*);
    va_end(args);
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
        assert(!trace.live_control_handles.count(a.handle));
        a.n_success = a.n_devices;
        return 0;
    }
    if (op == AMDKFD_IOC_FREE_MEMORY_OF_GPU) {
        auto& a = *static_cast<kfd_ioctl_free_memory_of_gpu_args*>(p);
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
        assert(id < 3 && trace.live_control_handles.erase(trace.controls[id]) == 1);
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
    static void run(Case mode) {
        Device d;
        d.devices_.resize(3);
        d.queues_.resize(3);
        d.kfd_fd_ = fake_fd;
        d.open_ = true;
        d.va_cursor_ = 1ull << 36;
        d.va_limit_ = 1ull << 39;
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
        const bool tp = mode == Case::Three || mode == Case::FailSecond;
        const bool ready = d.activate_compute_ranks(tp ? 3 : 1, &err);
        const bool success = mode == Case::One || mode == Case::Three || mode == Case::Barrier;
        assert(ready == success);
        if (!ready) {
            assert(!err.empty() && !enqueue() && !d.submit_batch(0));
            assert(!d.activate_compute_ranks(1, &err));
            if (mode == Case::BadVa || mode == Case::BadRing) assert(!trace.created);
            return; // deliberately exercise destructor-only cleanup
        }
        assert(trace.created == (tp ? 3u : 1u));
        assert(!d.activate_compute_ranks(1, &err));
        assert(reinterpret_cast<uintptr_t>(q.doorbell) == reinterpret_cast<uintptr_t>(q.doorbell_map) + doorbell_offset);
        if (!tp) assert(!d.queues_[1].queue_active && !d.submit_batch(1));
        if (mode != Case::Barrier) assert(enqueue() && enqueue());
        assert(d.submit_batch(0) && *q.write_ptr == (mode == Case::Barrier ? 1u : 3u));
        q.completion_sig->value = 0;
        d.shutdown();
    }
};
}
int main() {
    unsetenv("VEGAJET_QUEUE_USERPTR");
    for (Case mode : {Case::One, Case::Three, Case::ShortMap, Case::BadVa, Case::FailFirst,
                      Case::FailSecond, Case::FailDoorbell, Case::Barrier, Case::BadRing}) {
        trace = Trace{};
        trace.mode = mode;
        vegajet::kfd::QueueStartupTest::run(mode);
        assert(trace.live_control_handles.empty() && trace.allocations == trace.frees);
        const unsigned failures = mode == Case::FailFirst || mode == Case::FailSecond ? 1 : 0;
        assert(trace.destroyed + failures == trace.created);
    }
    std::puts("PASS: nine host-only queue startup and lifetime cases");
}
