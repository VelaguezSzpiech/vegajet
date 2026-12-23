// SPDX-License-Identifier: AGPL-3.0-only
// A02 Q9-v2. No hardware, no /dev/kfd. The real core/kfd_runtime.cpp (included into this TU so its private state and the
// Q7 drain flag are reachable) runs against a mocked KFD kernel. The mock keeps, per BO handle, the mapped device set,
// and records every host-page release (munlock/munmap) so the safety property is checked against what the kernel
// model says is live, not against the runtime's own bookkeeping:
//     NO host page backing a kernel-live BO is ever released, no FREE is issued for a BO whose mapping set is not
//     proven empty, and ownership uncertainty is never turned into success.
// The mock deliberately offers permissive kernels too (FREE of a mapped BO succeeds; UNMAP of an unmapped device is a
// no-op), because the deployed driver contract is UNKNOWN: the runtime must not depend on either behaviour.
// Cases that latch the process-wide poison run in a forked child. The test compiles against the Q7 baseline too
// (free_buffer is void there, release_buffer/host_range_retained do not exist) so the RED run shows behaviour.
#include <linux/kfd_ioctl.h>
#include <stdexcept>
#include <sys/ioctl.h>
// glibc declares ioctl() with __THROW, so a throwing mock behind it would terminate instead of unwinding. The runtime's
// ioctl() calls are routed (in this TU only) to a function that may throw, to exercise the exception paths.
int vj_test_ioctl(int fd, unsigned long op, void* arg);
#define ioctl(fd, op, arg) vj_test_ioctl((fd), (op), (arg))
#include "core/kfd_runtime.cpp"   // unity: private members, Q7 drain flag
#undef ioctl
// Actual owner code of borrowed pages: the CPU ring backend and the VJ-208 bench's arena owner (tools/vj208_offload_bench.cpp,
// built only in GPU presets, so it is pulled in here with its main renamed; its private KfdArena state is opened for the seam).
#include "core/offload/cpu_ring_backend.hpp"
#include "core/gpu_select.hpp"
#ifdef Q9V2_RED_BASELINE   // Q7 baseline has no such type: declare it so the same test compiles (and never matches)
namespace vegajet::offload { struct ArenaOwnershipUncertain : std::runtime_error { using std::runtime_error::runtime_error; }; }
#endif
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#define private public
#define main vj208_bench_main
#include "tools/vj208_offload_bench.cpp"
#undef main
#undef private
#include <sys/mman.h>
#include <sys/ioctl.h>
#include <sys/wait.h>
#include <linux/kfd_ioctl.h>
#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <csignal>
#include <cstring>
#include <functional>
#include <map>
#include <new>
#include <set>
#include <string>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>
// J5: the load_* entry points are referenced by the half-shut matrix, so the loader's gate symbols must link. This target does
// not link core/hsaco_gate.cpp (no CMake change in scope); fail-closed stand-ins: nothing here is ever allowed to load.
namespace vegajet::gate {
bool allow_spills() { return false; }
bool validate_load_no_spill(const uint8_t*, size_t, std::string* why) { if (why) *why = "test stub: gate not linked"; return false; }
std::unordered_map<std::string, uint64_t> elf_function_sizes(const uint8_t*, size_t) { return {}; }
const GateEntry* find_entry(const std::string&) { return nullptr; }
GateResult evaluate(const GateEntry*, const std::string&, uint32_t, uint32_t, uint32_t, uint64_t, std::string* why) {
    if (why) *why = "test stub: gate not linked";
    return GateResult::Fail;
}
}   // namespace vegajet::gate

namespace {
constexpr int fake_fd = 77777;
struct Bo {
    std::set<uint32_t> mapped;
    bool freed = false;
    uintptr_t host = 0;   // USERPTR backing the kernel BO would pin
    uint64_t len = 0;
};
using Range = std::pair<uintptr_t, size_t>;
struct Trace {
    std::map<uint64_t, Bo> bos;
    std::vector<std::vector<uint32_t>> unmap_ids, map_ids;
    std::vector<Range> released;   // every munmap / munlock range the runtime (or code under test) issued
    unsigned ioctls = 0, allocs = 0, unmaps = 0, frees = 0, closes = 0, free_calls = 0, map_calls = 0, unmap_calls = 0;
    unsigned free_while_mapped = 0;
    // kernel models
    bool lenient_unmap = false;      // UNMAP of an unmapped device is a no-op success
    bool permissive_free = false;    // FREE succeeds even while the BO is still mapped
    // injections (1-based call index; 0 = off)
    unsigned alloc_fail_call = 0;
    unsigned map_fail_call = 0, map_fail_after = 0;
    bool map_short_rc0 = false;      // return 0 with a short n_success instead of -1
    bool map_lost_reply = false;     // kernel maps EVERYTHING, then the reply is lost (-1, n_success 0)
    unsigned unmap_fail_call = 0, unmap_short_call = 0, unmap_err_partial_call = 0, free_fail_call = 0, free_eintr_call = 0;
    int fail_errno = EIO;
    bool fail_gtt_mmap = false;
    // B2 injections
    bool reuse_handles = false;      // like upstream amdkfd: ALLOC returns the lowest free handle (idr), freed ones are recycled
    unsigned dup_handle_call = 0;    // this ALLOC returns the handle of dup_handle_of although it is still live (kernel/ID confusion)
    uint64_t dup_handle_of = 0;
    std::function<void(unsigned long)> on_ioctl;   // runs INSIDE the ioctl, i.e. while the runtime is mid-operation
    std::function<void(unsigned long)> after_ioctl;   // J2: runs AFTER the op's effect (e.g. the handle is already freed), before the runtime sees rc
    bool in_hook = false;
    unsigned long throw_op = 0; unsigned throw_call = 0, throw_seen = 0;   // throw std::runtime_error from the n-th ioctl of an op
    bool arm_new = false;            // after every ioctl, make operator new throw until the next ioctl / API return
    unsigned live() const { unsigned n = 0; for (auto& b : bos) n += !b.second.freed; return n; }
} T;
bool g_fail_new = false;
}

[[gnu::noinline]] static void* test_alloc(size_t n) { return std::malloc(n ? n : 1); }
[[gnu::noinline]] static void test_free(void* p) { std::free(p); }
void* operator new(size_t n) {
    if (g_fail_new) throw std::bad_alloc();
    if (void* p = test_alloc(n)) return p;
    throw std::bad_alloc();
}
void* operator new[](size_t n) { return operator new(n); }
void operator delete(void* p) noexcept { test_free(p); }
void operator delete[](void* p) noexcept { test_free(p); }
void operator delete(void* p, size_t) noexcept { test_free(p); }
void operator delete[](void* p, size_t) noexcept { test_free(p); }

namespace vegajet::preflight {   // not linked here; prepare_compute() must refuse before it would reach them
ArenaCheck check_runtime_free_memory(const std::vector<kfd::DeviceInfo>&, double, const std::string&) { std::abort(); }
std::string device_open_hint(int) { std::abort(); }
}
namespace vegajet::gpusel {
bool parse(const std::string&, Selection&, std::string*) { std::abort(); }
bool pick(const Selection&, size_t, std::vector<size_t>&, std::string*) { std::abort(); }
}

extern "C" int __wrap_open(const char*, int, ...) { std::abort(); }
extern "C" int __real_close(int);
extern "C" int __wrap_close(int fd) { if (fd != fake_fd) return __real_close(fd); ++T.closes; return 0; }
extern "C" int __real_munmap(void*, size_t);
extern "C" int __real_munlock(const void*, size_t);
extern "C" int __wrap_munmap(void* p, size_t n) {
    const bool armed = g_fail_new; g_fail_new = false;   // the recorder itself allocates; only the runtime is under test
    T.released.emplace_back(reinterpret_cast<uintptr_t>(p), n);
    g_fail_new = armed;
    return __real_munmap(p, n);
}
extern "C" int __wrap_munlock(const void* p, size_t n) {
    const bool armed = g_fail_new; g_fail_new = false;
    T.released.emplace_back(reinterpret_cast<uintptr_t>(p), n);
    g_fail_new = armed;
    return __real_munlock(p, n);
}
static int mock_ioctl_body(int fd, unsigned long op, void* p);
extern "C" int __wrap_ioctl(int fd, unsigned long op, ...) {
    va_list ap; va_start(ap, op); void* p = va_arg(ap, void*); va_end(ap);
    const int rc = mock_ioctl_body(fd, op, p);
    const int e = errno;
    if (T.after_ioctl && !T.in_hook) {
        const bool armed = g_fail_new; g_fail_new = false;
        T.in_hook = true;
        const auto hook = T.after_ioctl;
        hook(op);
        T.in_hook = false;
        g_fail_new = armed;
        errno = e;
    }
    return rc;
}
static int mock_ioctl_body(int fd, unsigned long op, void* p) {
    assert(fd == fake_fd);
    g_fail_new = false;   // the mock itself allocates freely; the runtime is the armed party between ioctls
    struct Arm { ~Arm() { g_fail_new = T.arm_new; } } arm;
    ++T.ioctls;
    if (T.on_ioctl && !T.in_hook) {
        T.in_hook = true;
        const auto hook = T.on_ioctl;
        hook(op);
        T.in_hook = false;
    }
    auto ids = [](uint64_t ptr, uint32_t n) {
        const auto* a = reinterpret_cast<const uint32_t*>(ptr);
        return std::vector<uint32_t>(a, a + n);
    };
    if (op == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU) {
        auto& a = *static_cast<kfd_ioctl_alloc_memory_of_gpu_args*>(p);
        const unsigned call = ++T.allocs;
        if (T.alloc_fail_call == call) { errno = ENOMEM; return -1; }
        a.handle = call;
        if (T.reuse_handles) { a.handle = 1; while (T.bos.count(a.handle) && !T.bos[a.handle].freed) ++a.handle; }
        if (T.dup_handle_call == call) a.handle = T.dup_handle_of;
        Bo bo;
        if (a.flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) { bo.host = static_cast<uintptr_t>(a.mmap_offset); bo.len = a.size; }
        T.bos[a.handle] = bo;
        return 0;
    }
    if (op == AMDKFD_IOC_MAP_MEMORY_TO_GPU) {
        auto& a = *static_cast<kfd_ioctl_map_memory_to_gpu_args*>(p);
        const auto v = ids(a.device_ids_array_ptr, a.n_devices);
        T.map_ids.push_back(v);
        auto& bo = T.bos.at(a.handle);
        assert(!bo.freed);
        ++T.map_calls;
        a.n_success = 0;
        if (T.map_lost_reply && T.map_fail_call == T.map_calls) {
            for (auto g : v) bo.mapped.insert(g);   // done in the kernel, never reported
            errno = T.fail_errno;
            return -1;
        }
        for (uint32_t i = 0; i < v.size(); ++i) {
            if (T.map_fail_call == T.map_calls && i == T.map_fail_after) {
                if (T.map_short_rc0) return 0;
                errno = T.fail_errno;
                return -1;
            }
            bo.mapped.insert(v[i]);
            ++a.n_success;
        }
        return 0;
    }
    if (op == AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU) {
        auto& a = *static_cast<kfd_ioctl_unmap_memory_from_gpu_args*>(p);
        const auto v = ids(a.device_ids_array_ptr, a.n_devices);
        T.unmap_ids.push_back(v);
        ++T.unmaps; ++T.unmap_calls;
        auto& bo = T.bos.at(a.handle);
        assert(!bo.freed);
        a.n_success = 0;
        if (T.unmap_fail_call == T.unmap_calls) { errno = T.fail_errno; return -1; }
        for (uint32_t i = 0; i < v.size(); ++i) {
            const bool stop = (T.unmap_short_call == T.unmap_calls || T.unmap_err_partial_call == T.unmap_calls) && i == 1;
            if (stop) {
                if (T.unmap_short_call == T.unmap_calls) return 0;   // rc==0 but short n_success
                errno = T.fail_errno;                                // error after partial progress
                return -1;
            }
            if (!bo.mapped.count(v[i])) {
                if (T.lenient_unmap) { ++a.n_success; continue; }
                errno = EINVAL;
                return -1;
            }
            bo.mapped.erase(v[i]);
            ++a.n_success;
        }
        return 0;
    }
    if (op == AMDKFD_IOC_FREE_MEMORY_OF_GPU) {
        auto& a = *static_cast<kfd_ioctl_free_memory_of_gpu_args*>(p);
        ++T.free_calls;
        auto it = T.bos.find(a.handle);
        if (it == T.bos.end() || it->second.freed) { errno = EINVAL; return -1; }   // unknown / double free
        if (T.free_fail_call == T.free_calls) { errno = T.fail_errno; return -1; }
        if (!it->second.mapped.empty()) {
            ++T.free_while_mapped;                       // a FREE that was not preceded by a proven-empty mapping set
            if (!T.permissive_free) { errno = EBUSY; return -1; }
        }
        it->second.freed = true;
        ++T.frees;
        if (T.free_eintr_call == T.free_calls) { errno = EINTR; return -1; }   // freed, but the reply was lost
        return 0;
    }
    std::abort();   // no queue ioctl is expected in this test
}
int vj_test_ioctl(int fd, unsigned long op, void* arg) {
    if (T.throw_op == op && ++T.throw_seen == T.throw_call) throw std::runtime_error("injected ioctl exception");   // before any effect
    return ::ioctl(fd, op, arg);
}
extern "C" void* __real_mmap(void*, size_t, int, int, int, off_t);
extern "C" void* __wrap_mmap(void* a, size_t n, int prot, int flags, int fd, off_t off) {
    if (fd == -1) return __real_mmap(a, n, prot, flags, fd, off);
    assert(fd == fake_fd);
    if (T.fail_gtt_mmap) { errno = ENOMEM; return MAP_FAILED; }
    return __real_mmap(a, n, prot, MAP_PRIVATE | MAP_ANONYMOUS | (a ? MAP_FIXED : 0), -1, 0);
}

namespace {
using Ids = std::vector<uint32_t>;
int g_saved_err = -1, g_tmp_err = -1;
void dump_capture(int) {
    if (g_saved_err < 0 || g_tmp_err < 0) return;
    char buf[512];
    lseek(g_tmp_err, 0, SEEK_SET);
    ssize_t n;
    while ((n = read(g_tmp_err, buf, sizeof buf)) > 0) { ssize_t w = write(g_saved_err, buf, static_cast<size_t>(n)); (void) w; }
}
std::string capture_stderr(const std::function<void()>& fn) {
    std::fflush(stderr);
    FILE* tmp = tmpfile();
    assert(tmp);
    g_saved_err = dup(2);
    g_tmp_err = fileno(tmp);
    signal(SIGABRT, dump_capture);
    dup2(g_tmp_err, 2);
    fn();
    std::fflush(stderr);
    dup2(g_saved_err, 2);
    __real_close(g_saved_err);
    g_saved_err = -1;
    std::string out;
    char buf[512];
    lseek(g_tmp_err, 0, SEEK_SET);
    ssize_t n;
    while ((n = read(g_tmp_err, buf, sizeof buf)) > 0) out.append(buf, static_cast<size_t>(n));
    g_tmp_err = -1;
    fclose(tmp);
    return out;
}
size_t count_of(const std::string& s, const char* needle) {
    size_t c = 0;
    for (size_t pos = s.find(needle); pos != std::string::npos; pos = s.find(needle, pos + 1)) ++c;
    return c;
}
bool mapped_page(void* p) { unsigned char v; return mincore(p, 4096, &v) == 0; }
bool range_released(const void* p, size_t n) {
    const auto a = reinterpret_cast<uintptr_t>(p);
    for (const auto& r : T.released) if (a < r.first + r.second && r.first < a + n) return true;
    return false;
}

// ---- compatibility shims: the same test binary logic compiles against the Q7 baseline (RED) ----
template <class D, class B> auto has_release_(int) -> decltype(std::declval<D&>().release_buffer(std::declval<B&>()), std::true_type{});
template <class D, class B> std::false_type has_release_(...);
template <class D, class B> bool do_release(D& d, B& b) {
    if constexpr (decltype(has_release_<D, B>(0))::value) return d.release_buffer(b);
    else { d.free_buffer(b); return b.handle == 0 && !b.host_ptr; }
}
template <class D> auto has_map1_(int) -> decltype(std::declval<D&>().map_to_gpu(std::declval<const vegajet::kfd::KfdBuffer&>(), 1u), std::true_type{});
template <class D> std::false_type has_map1_(...);
template <class D, class B> bool map_one(D& d, const B& b, uint32_t id) {
    if constexpr (decltype(has_map1_<D>(0))::value) return d.map_to_gpu(b, id);
    else return d.map_to_gpus(b, {id});
}
template <class D> auto has_retained_(int) -> decltype(D::host_range_retained(nullptr, 0), std::true_type{});
template <class D> std::false_type has_retained_(...);
constexpr bool kRegistry = decltype(has_retained_<vegajet::kfd::Device>(0))::value;
template <class D> bool retained(const void* p, uint64_t n) {
    if constexpr (kRegistry) return D::host_range_retained(p, n);
    else return true;   // baseline has no query: the mock-side invariant below is the check
}
template <class D> size_t retained_count() {
    if constexpr (kRegistry) return D::retained_buffer_count();
    else return 0;
}
}

namespace vegajet::kfd { struct Device; }
static vegajet::kfd::Device* g_probe_dev = nullptr;
namespace vegajet::kfd {
struct QueueStartupTest {   // existing friend seam of Device; this TU is a separate executable
    static void setup(Device& d, unsigned gpus = 3) {
        assert(d.begin_lifetime());
        d.devices_.resize(gpus);
        d.kfd_fd_ = fake_fd;
        d.open_ = true;
        d.va_cursor_ = 1ull << 45;   // application memory above the ASan shadow gap
        d.va_limit_ = d.va_cursor_ + (1ull << 39) - (1ull << 36);
        for (unsigned i = 0; i < gpus; ++i) {
            d.devices_[i].gpu_id = i + 1;
            d.devices_[i].drm_fd = fake_fd;
            d.all_gpu_ids_.push_back(i + 1);
        }
    }
    // The property every failure case must end with, judged from the kernel model:
    //  * no munlock/munmap/free of pages backing a BO the kernel still holds;
    //  * no FREE of a BO with an unproven-empty mapping set (even on a permissive kernel).
    static void assert_safe_mock() {
        assert(T.free_while_mapped == 0);
        for (const auto& kv : T.bos)
            if (!kv.second.freed && kv.second.host) assert(!range_released(reinterpret_cast<void*>(kv.second.host), kv.second.len));
    }
    // After a quarantine nothing more reaches the kernel and nothing is closed, cleared or reused.
    static void assert_sealed(Device& d) {
        assert(Device::process_poisoned());
        const unsigned io = T.ioctls;
        const uint64_t cursor = d.va_cursor_;
        KfdBuffer b;
        assert(!d.alloc_vram(0, 4096, 0, b, false) && !d.alloc_userptr_pinned(4096, b, true));
        assert(!d.map_to_gpus(b, {1u}));
        d.shutdown();
        assert(T.ioctls == io && T.closes == 0 && d.va_cursor_ == cursor && d.kfd_fd_ == fake_fd && !d.devices_.empty());
        assert_safe_mock();
    }
    static void sorted_eq(Ids a, Ids b) { std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end()); assert(a == b); }

    // ================= healthy controls =================
    static void owner_only_and_all_rank(bool lenient) {
        const auto before = Device::release_refusal_count();
        T = Trace{}; T.lenient_unmap = lenient;
        Device d; setup(d);
        KfdBuffer own, all, own3;
        assert(d.alloc_vram(1, 4096, 0, own, false));
        assert(d.alloc_userptr_pinned(8192, all, true));
        assert(d.alloc_vram(2, 4096, 0, own3, false));
        assert(T.map_ids == (std::vector<Ids>{{2}, {1, 2, 3}, {3}}));
        assert(d.map_to_gpus(own, {2u, 1u}) && T.map_ids.back() == Ids{1});   // already-mapped id 2 is not resent
        assert(d.map_to_gpus(own, {1u}) && T.map_calls == 4);                 // fully mapped: no ioctl at all
        assert(do_release(d, own) && own.handle == 0);
        sorted_eq(T.unmap_ids.at(0), {1, 2});
        assert(do_release(d, all) && T.unmap_ids.at(1) == (Ids{1, 2, 3}));
        assert(do_release(d, own3) && T.unmap_ids.at(2) == Ids{3});
        assert(T.live() == 0 && T.frees == 3 && !Device::process_poisoned() && retained_count<Device>() == 0);
        assert(Device::teardown_verified(before));
        assert(T.free_while_mapped == 0);
    }
    static void unregistered_release() {
        T = Trace{};
        Device d; setup(d);
        KfdBuffer b{};
        b.handle = 77;
        const auto before = Device::release_refusal_count();
        d.free_buffer(b);
        assert(!Device::teardown_verified(before));
        assert(Device::release_refusal_count() == before + 1 && b.handle == 77 && !T.ioctls);
        assert(T.free_while_mapped == 0);
    }
    static void borrowed_ok(bool all) {
        T = Trace{};
        Device d; setup(d);
        void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        assert(page != MAP_FAILED);
        KfdBuffer b;
        assert(d.register_userptr_pinned(page, 4096, b, all) && b.borrowed_host);
        if (kRegistry) assert(retained<Device>(page, 4096));   // live registration is reported
        assert(do_release(d, b) && b.handle == 0 && T.live() == 0 && T.unmap_ids.at(0) == (all ? Ids{1, 2, 3} : Ids{1}));
        assert(!range_released(page, 4096) && mapped_page(page));   // borrowed pages are never released by the runtime
        if (kRegistry) assert(!retained<Device>(page, 4096));
        munmap(page, 4096);
    }
    static void empty_double_and_noop() {
        T = Trace{};
        Device d; setup(d);
        KfdBuffer e;
        assert(do_release(d, e) && T.ioctls == 0);
        assert(d.map_to_gpus(e, {}) && T.ioctls == 0);
        KfdBuffer b;
        assert(d.alloc_vram(0, 4096, 0, b, false) && do_release(d, b));
        const unsigned io = T.ioctls;
        assert(do_release(d, b) && T.ioctls == io && T.live() == 0);
        assert(!Device::process_poisoned());
    }
    static void shutdown_clean() {
        T = Trace{};
        {
            Device d; setup(d);
            d.code_buffers_.resize(3);
            for (size_t i = 0; i < 3; ++i) assert(d.alloc_vram(i, 4096, 0, d.code_buffers_[i], false));
            d.shutdown();
            assert(d.code_buffers_.empty() && d.devices_.empty() && d.kfd_fd_ == -1 && T.closes == 4);
        }
        assert(T.live() == 0 && T.unmap_ids == (std::vector<Ids>{{1}, {2}, {3}}) && !Device::process_poisoned());
    }


    // ================= B2 (Q9-v2 review): identity, duplicate handles, Releasing state, no lock over ioctl =================
    // Retained-record accounting straight from the registry (this TU includes the runtime).
    static constexpr uint8_t kReleasingState = 4;   // literal so the RED run compiles against the pre-fix registry
    static unsigned bo_state_count(uint8_t st) { unsigned n = 0; for (const auto& r : g_bo) n += r.state == st; return n; }
    static void stale_copy_after_handle_reuse(int kind) {   // 0 userptr (host pages), 1 vram (no host), 2 borrowed
        T = Trace{}; T.reuse_handles = true;
        Device d; setup(d);
        void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        assert(page != MAP_FAILED);
        auto make = [&](KfdBuffer& b) { return kind == 0 ? d.alloc_userptr_pinned(4096, b, true) : kind == 1 ? d.alloc_vram(0, 4096, 0, b, true) : d.register_userptr_pinned(page, 4096, b, true); };
        KfdBuffer a;
        assert(make(a));
        const KfdBuffer stale = a;                 // an aliased copy that survives the release
        assert(do_release(d, a));
        {   // double release from the second copy BEFORE reuse: refused, nothing reaches the kernel or the host
            KfdBuffer again = stale;
            const unsigned io = T.ioctls; const size_t rel = T.released.size();
            assert(!do_release(d, again) && T.ioctls == io && T.released.size() == rel && again.handle == stale.handle);
        }
        KfdBuffer b;
        assert(make(b));
        assert(b.handle == stale.handle);          // the mock recycled the handle exactly like amdkfd's idr does
        T.released.clear();
        KfdBuffer s2 = stale;
        const unsigned io = T.ioctls, frees = T.frees, unmaps = T.unmaps, maps = T.map_calls;
        std::string log;
        bool ok = true;
        log = capture_stderr([&] { ok = do_release(d, s2); });
        assert(!ok);                               // the stale copy must not authorise the release of b
        assert(T.ioctls == io && T.frees == frees && T.unmaps == unmaps && T.live() == 1);   // no ioctl on the new BO
        assert(T.released.empty());                // no second munlock/free/munmap of the stale host pointer
        assert(s2.handle == stale.handle && s2.host_ptr == stale.host_ptr && s2.va == stale.va);   // unchanged, no side effect
        assert(!Device::process_poisoned());       // a refused alias is not an ownership fault
        {   // map through the stale copy: refused, no ioctl, and b keeps its own mapping set
            assert(!d.map_to_gpus(s2, {1u, 2u}) && !map_one(d, s2, 3u));
            assert(T.map_calls == maps && T.ioctls == io && !Device::process_poisoned());
        }
        assert(do_release(d, b) && T.live() == 0 && T.free_while_mapped == 0 && !Device::process_poisoned());
        assert(retained_count<Device>() == 0);
        munmap(page, 4096);
    }
    static void handle_reuse_healthy_cycles() {   // control: recycled handles are fine when every copy is the current one
        T = Trace{}; T.reuse_handles = true;
        Device d; setup(d);
        for (int i = 0; i < 40; ++i) {
            KfdBuffer x, y;
            assert(d.alloc_userptr_pinned(4096, x, i & 1) && d.alloc_vram(1, 4096, 0, y, true));
            assert(do_release(d, i & 2 ? y : x) && do_release(d, i & 2 ? x : y));
        }
        assert(T.live() == 0 && !Device::process_poisoned() && retained_count<Device>() == 0 && T.free_while_mapped == 0);
    }
    // ================= J1 (A02-join review): identity across Device lifetimes =================
    // A second Device in the same process restarts the VA bump cursor (setup() does what prepare_compute does) and the
    // kernel recycles the lowest free handle, so (handle, va, size[, host]) of a new BO equals that of a BO of the dead
    // Device lifetime. A copy that outlived its lifetime must not be able to release / map the new BO.
    static void j1_make(Device& d, int kind, void* page, KfdBuffer& b) {   // 0 userptr, 1 vram, 2 borrowed
        const bool ok = kind == 0 ? d.alloc_userptr_pinned(4096, b, true) : kind == 1 ? d.alloc_vram(0, 4096, 0, b, true)
                                                                                      : d.register_userptr_pinned(page, 4096, b, true);
        assert(ok);
    }
    static void j1_stale_across_lifetimes(int kind, int via) {   // via 0: release through the live second Device, 1: through the closed first
        T = Trace{}; T.reuse_handles = true;
        void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        assert(page != MAP_FAILED);
        Device d1; setup(d1);
        KfdBuffer a;
        j1_make(d1, kind, page, a);
        KfdBuffer stale = a;                             // survives its Device lifetime
        assert(do_release(d1, a));
        d1.shutdown();
        assert(d1.kfd_fd_ < 0 && !Device::process_poisoned());
        Device other;
        Device& d2 = via == 2 ? d1 : other;
        setup(d2);                                      // same cursor, same order, recycled handle
        KfdBuffer b;
        j1_make(d2, kind, page, b);
        // Allocators that quarantine freed memory (ASan) never hand the same pointer back: model that reuse explicitly by
        // giving the stale copy the new pages' address (the case the glibc allocator produces on its own).
        if (b.host_ptr != stale.host_ptr) { assert(kind == 0); stale.host_ptr = b.host_ptr; }
        assert(b.handle == stale.handle && b.va == stale.va && b.size == stale.size && b.host_ptr == stale.host_ptr);   // true collision
        T.released.clear();
        const unsigned io = T.ioctls, frees = T.frees, unmaps = T.unmaps, maps = T.map_calls;
        KfdBuffer s = stale;
        const bool refused_map = !d2.map_to_gpus(s, {1u, 2u}) && !map_one(d2, s, 3u) && !d1.map_to_gpus(s, {1u});
        const bool ok = via == 0 ? do_release(d2, s) : do_release(d1, s);
        assert(refused_map && !ok);                      // refused ...
        assert(T.ioctls == io && T.frees == frees && T.unmaps == unmaps && T.map_calls == maps);   // ... without any ioctl
        assert(T.live() == 1 && T.released.empty());     // new BO live, its pages untouched
        assert(s.handle == stale.handle && s.va == stale.va && s.host_ptr == stale.host_ptr);
        assert(!Device::process_poisoned());             // a stale alias is not an ownership fault, not even via the closed Device
        assert(do_release(d2, b) && T.live() == 0 && T.free_while_mapped == 0 && !Device::process_poisoned());
        assert(retained_count<Device>() == 0);
        munmap(page, 4096);
    }
    static void j1_concurrent_and_owner(int kind) {      // two live Devices: own releases work, cross-owner ones are refused
        T = Trace{}; T.reuse_handles = true;
        void* pg[8];
        for (auto& q : pg) { q = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); assert(q != MAP_FAILED); }
        Device d1; setup(d1); Device d2; setup(d2);      // identical cursors: reused addresses across the two
        KfdBuffer x[4], y[4];
        for (int i = 0; i < 4; ++i) { j1_make(d1, kind, pg[i], x[i]); j1_make(d2, kind, pg[4 + i], y[i]); }
        for (int i = 0; i < 4; ++i) assert(x[i].va == y[i].va && x[i].handle != y[i].handle);   // same addresses, distinct BOs
        const unsigned io = T.ioctls;
        for (int i = 0; i < 4; ++i) {
            KfdBuffer cx = x[i], cy = y[i];
            assert(!do_release(d2, cx) && !do_release(d1, cy));   // owner mismatch: refused, copy untouched
            assert(cx.handle == x[i].handle && cy.handle == y[i].handle);
            assert(!d2.map_to_gpus(x[i], {1u}) && !d1.map_to_gpus(y[i], {1u}));
        }
        assert(T.ioctls == io && T.live() == 8 && !Device::process_poisoned());
        for (int i = 3; i >= 0; --i) assert(map_one(d1, x[i], 1u) && map_one(d2, y[i], 2u));   // legitimate concurrent owners operate
        for (int i = 0; i < 4; ++i) assert(do_release(d2, y[i]) && do_release(d1, x[i]));
        assert(T.live() == 0 && T.free_while_mapped == 0 && !Device::process_poisoned() && retained_count<Device>() == 0);
        for (auto q : pg) munmap(q, 4096);
    }
#ifndef J1_RED_BASELINE
    static void j1_forged_descriptor() {   // right handle/va/size/host but wrong or missing lifetime nonce: refused
        T = Trace{}; T.reuse_handles = true;
        Device d; setup(d);
        KfdBuffer a;
        assert(d.alloc_vram(0, 4096, 0, a, true) && a.lifetime_nonce() != 0);
        for (uint32_t bad : {0u, a.lifetime_nonce() + 1u, a.lifetime_nonce() ^ 0x80000000u, a.lifetime_nonce() ^ 1u}) {
            KfdBuffer f = a; f.set_lifetime_nonce(bad);
            const unsigned io = T.ioctls;
            assert(!d.release_buffer(f) && !d.map_to_gpus(f, {1u}) && T.ioctls == io && f.handle == a.handle);
        }
        Device d2; setup(d2);
        KfdBuffer b;
        assert(d2.alloc_vram(0, 4096, 0, b, true) && b.lifetime_nonce() != a.lifetime_nonce());   // distinct per lifetime
        assert(do_release(d2, b) && do_release(d, a) && !Device::process_poisoned() && T.live() == 0);
    }
#endif

    // ================= J2 / J3 / J4 (A02 j23) =================
    static void j23_after(unsigned long op, std::function<void()> fn) {
        T.after_ioctl = [op, fn](unsigned long o) { if (o == op) { T.after_ioctl = nullptr; fn(); } };
    }
    static void j2_free_window_recycle(int kind) {   // kernel recycles the handle between FREE and the registry clear
        T = Trace{}; T.reuse_handles = true;
        Device d; setup(d);
        KfdBuffer a, b;
        assert(kind == 0 ? d.alloc_userptr_pinned(4096, a, true) : d.alloc_vram(0, 4096, 0, a, true));
        const KfdBuffer keep = a;
        bool bok = true;
        const unsigned refusals = Device::release_refusal_count();
        j23_after(AMDKFD_IOC_FREE_MEMORY_OF_GPU, [&] { bok = kind == 0 ? d.alloc_userptr_pinned(4096, b, true) : d.alloc_vram(0, 4096, 0, b, true); });
        T.released.clear();
        const std::string log = capture_stderr([&] { assert(!d.release_buffer(a)); });
        assert(!bok && Device::process_poisoned());
        assert(T.frees == 1 && Device::release_refusal_count() > refusals);
        assert(bo_state_count(kBoQuarantined) == 2 && bo_state_count(kBoLive) == 0 && bo_state_count(kBoFree) == kBoRegistryCap - 2);   // a's evidence is kept
        if (kind == 0) { assert(!range_released(keep.host_ptr, 4096)); if (kRegistry) assert(retained<Device>(keep.host_ptr, 4096)); }
        assert(a.handle == keep.handle);   // the caller's copy is not reset
        assert(log.find("QUARANTINE") != std::string::npos);
    }
    static void j2_unmap_free_ambiguity() {   // handle becomes ambiguous between UNMAP and FREE: no FREE may be issued
        T = Trace{};
        Device d; setup(d);
        KfdBuffer a, c;
        assert(d.alloc_userptr_pinned(4096, a, true));   // mapped on 3 GPUs
        const KfdBuffer keep = a;
        j23_after(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, [&] { T.dup_handle_call = T.allocs + 1; T.dup_handle_of = keep.handle; (void) d.alloc_vram(0, 4096, 0, c, false); });
        T.released.clear();
        const unsigned frees = T.free_calls;
        capture_stderr([&] { assert(!d.release_buffer(a)); });
        assert(Device::process_poisoned() && T.free_calls == frees && T.frees == 0);   // no FREE ioctl on the ambiguous handle
        assert(bo_state_count(kBoQuarantined) == 2 && !range_released(keep.host_ptr, 4096));
        assert(!T.bos[keep.handle].freed);
    }
    static void j2_map_on_quarantined() {   // MAP reports success while the record was quarantined meanwhile
        T = Trace{};
        Device d; setup(d);
        KfdBuffer v, c;
        assert(d.alloc_vram(0, 4096, 0, v, false));
        const KfdBuffer keep = v;
        j23_after(AMDKFD_IOC_MAP_MEMORY_TO_GPU, [&] { T.dup_handle_call = T.allocs + 1; T.dup_handle_of = keep.handle; (void) d.alloc_vram(1, 4096, 0, c, false); });
        const unsigned refusals = Device::release_refusal_count();
        bool ok = true;
        capture_stderr([&] { ok = d.map_to_gpus(v, {2u}); });
        assert(!ok && Device::process_poisoned() && Device::release_refusal_count() > refusals);
        assert(bo_state_count(kBoQuarantined) == 2);
        for (const auto& r : g_bo) if (r.state == kBoQuarantined) assert(!r.map_busy && r.map_uncertain && r.n_mapped <= 1);
    }
    // queue members of a Device: AQL rank 0 without CWSR (no CREATE ioctl is involved)
    static void j3_queue(Device& d) {
        setup(d);
        d.queues_.resize(3);
        d.devices_[0].cwsr_size = d.devices_[0].ctl_stack_size = 0;
        assert(d.prepare_aql_queue(0));
    }
    static void j3_heal_trusted_va() {   // control: Device-owned member with only a va drift is healed, visibly
        T = Trace{};
        Device d; j3_queue(d);
        auto& q = d.queues_[0];
        unsigned members = 0;
        for (KfdBuffer* qb : {&q.kernarg_buf, &q.rw_ptr_buf, &q.cwsr_buf, &q.eop_buf, &q.ring_buf}) members += qb->handle != 0;
        q.rw_ptr_buf.va += 4096;
        bool ok = false;
        const std::string log = capture_stderr([&] { ok = d.destroy_aql_queue(0); });
        assert(ok && T.live() == 0 && T.frees == members && !Device::process_poisoned());
        assert(log.find("drift healed") != std::string::npos);
    }
    // kind: 0 host drift, 1 handle recycled to a caller VRAM BO (host-less member), 2 handle recycled to a caller userptr BO,
    //       3 size drift, 4 stale lifetime nonce (+ va drift), 5 va + host-less member (eop) drift
    static void j3_untrusted_not_healed(int kind) {
        T = Trace{}; T.reuse_handles = true;
        Device d; j3_queue(d);
        auto& q = d.queues_[0];
        KfdBuffer f;   // a caller-owned BO
        if (kind == 1) assert(d.alloc_vram(0, 4096, 0, f, false));
        if (kind == 2) assert(d.alloc_userptr_pinned(4096, f, true));
        unsigned members = 0;
        for (KfdBuffer* qb : {&q.kernarg_buf, &q.rw_ptr_buf, &q.cwsr_buf, &q.eop_buf, &q.ring_buf}) members += qb->handle != 0;
        KfdBuffer* tgt = kind == 1 ? &q.eop_buf : kind == 2 ? &q.ring_buf : kind == 5 ? &q.eop_buf : kind == 3 ? &q.kernarg_buf : &q.rw_ptr_buf;
        if (kind == 1) assert(tgt->host_ptr == nullptr);
        const uint64_t own_handle = tgt->handle;
        const void* own_host = tgt->host_ptr;
        if (kind == 0) tgt->host_ptr = static_cast<char*>(tgt->host_ptr) + 4096;
        if (kind == 1 || kind == 2) tgt->handle = f.handle;
        if (kind == 3) tgt->size += 4096;
        if (kind == 4) { tgt->set_lifetime_nonce(tgt->lifetime_nonce() ^ 1u); tgt->va += 4096; }
        if (kind == 5) tgt->va += 4096;
        const KfdBuffer before = *tgt;
        T.released.clear();
        const unsigned refusals = Device::release_refusal_count(), frees = T.frees;
        bool ok = true;
        const std::string log = capture_stderr([&] { ok = d.destroy_aql_queue(0); });
        assert(!ok && log.find("drift healed") == std::string::npos);
        assert(!Device::process_poisoned() && Device::release_refusal_count() > refusals);
        assert(std::memcmp(tgt, &before, sizeof before) == 0);                 // descriptor not rewritten from the registry
        assert(T.frees == frees + members - 1 && !T.bos[own_handle].freed);  // every other member freed, this one untouched
        if (own_host) assert(!range_released(own_host, 4096));
        if (kind == 1 || kind == 2) {                                          // the caller's BO is untouched and still releasable
            assert(!T.bos[f.handle].freed);
            if (f.host_ptr) assert(!range_released(f.host_ptr, 4096));
            const uint64_t fh = f.handle;
            assert(d.release_buffer(f) && T.bos[fh].freed);
        }
    }
    static void j4_no_clear_after_unlatched_refusal() {   // a refused release in shutdown (no poison) must not clear, close or reset
        T = Trace{};
        Device d; setup(d);
        d.code_buffers_.resize(2);
        for (size_t i = 0; i < 2; ++i) assert(d.alloc_vram(i, 4096, 0, d.code_buffers_[i], false));
        const uint32_t good = d.code_buffers_[0].lifetime_nonce();
        d.code_buffers_[0].set_lifetime_nonce(good ^ 1u);       // stale/forged copy: refused, not a latch
        const unsigned refusals = Device::release_refusal_count();
        capture_stderr([&] { d.shutdown(); });
        assert(Device::release_refusal_count() > refusals && !Device::process_poisoned());
        assert(d.code_buffers_.size() == 2 && d.devices_.size() == 3 && d.kfd_fd_ == fake_fd && T.closes == 0 && d.open_);
        assert(T.live() == 1 && d.code_buffers_[1].handle == 0);   // the other buffer was released, the refused one stays
        d.code_buffers_[0].set_lifetime_nonce(good);            // restore: teardown completes once the refusal cause is gone
        d.shutdown();
        assert(d.code_buffers_.empty() && d.kfd_fd_ == -1 && T.live() == 0);
    }
    // ---- J5 (P1-1): a half-shut Device refuses new KFD work. The refusal is unlatched (nonce-tampered descriptor in the
    // phase under test), so the process is not poisoned and open_/kfd_fd_ stay as they are. Phases: 0 SDMA, 1 AQL,
    // 2 loaded_modules, 3 code_buffers, 4 p2p, 5 host arena, 6 VRAM arena chunk, 7 VRAM arena slab.
#ifdef J5_RED_BASELINE   // the J4 baseline has no flag: the matrix then shows the unsafe behaviour, not a compile error
    static bool pending(Device& d) { return d.open_ && d.kfd_fd_ >= 0; }   // proxy: still open == half-shut here
#else
    static bool pending(Device& d) { return d.teardown_pending_; }
#endif
    static KfdBuffer* j5_target(Device& d, int phase) {
        switch (phase) {
            case 0: d.sdma_.resize(3); d.sdma_errors_.resize(3); return &d.sdma_[0].bounce_buf;
            case 1: d.queues_.resize(3); return &d.queues_[0].eop_buf;
            case 2: d.loaded_modules_.resize(1); d.loaded_modules_[0].code_buffers.resize(1); return &d.loaded_modules_[0].code_buffers[0];
            case 3: d.code_buffers_.resize(1); return &d.code_buffers_[0];
            case 4: d.p2p_flag_slices_.resize(1); return &d.p2p_flag_slices_[0];
            case 5: return &d.host_pinned_arena_;
            case 6: d.vram_arenas_.resize(1); d.vram_arenas_[0].chunks.resize(1); return &d.vram_arenas_[0].chunks[0];
            default: d.vram_arenas_.resize(1); return &d.vram_arenas_[0].slab;
        }
    }
    static void j5_half_shut_matrix(int phase) {
        T = Trace{};
        Device d; setup(d);
        for (auto& g : d.devices_) g.gfx_target_version = 90006u;   // SDMA path would otherwise stop at the gfx check
        KfdBuffer spare;   // a healthy buffer: release stays allowed, map is the new-work probe
        assert(d.alloc_vram(0, 4096, 0, spare, false));
        KfdBuffer* t = j5_target(d, phase);
        assert(phase == 5 ? d.alloc_userptr_pinned(4096, *t, false) : d.alloc_vram(0, 4096, 0, *t, false));
        const uint32_t good = t->lifetime_nonce();
        t->set_lifetime_nonce(good ^ 1u);
        const KfdBuffer snap = *t;
        const unsigned refusals = Device::release_refusal_count();
        capture_stderr([&] { d.shutdown(); });
        assert(Device::release_refusal_count() > refusals && !Device::process_poisoned());
        assert(d.open_ && d.kfd_fd_ == fake_fd && T.closes == 0 && !d.devices_.empty());
        assert(pending(d));                                    // the half-shut state is explicit
        T.on_ioctl = [](unsigned long op) {
            if (op == AMDKFD_IOC_CREATE_QUEUE) { std::fputs("FAIL: CREATE_QUEUE on a half-shut Device\n", stderr); _exit(3); }
        };
        const unsigned io = T.ioctls, al = T.allocs, mc = T.map_calls;
        const uint64_t cursor = d.va_cursor_;
        auto refused_msg = [](const std::string& e) { return e.find("teardown") != std::string::npos; };
        std::string e;
        KfdBuffer o;
        void* pg = std::aligned_alloc(4096, 4096);
        assert(pg);
        assert(!d.alloc_vram(0, 4096, 0, o, false) && o.handle == 0);
        assert(!d.alloc_userptr_pinned(4096, o, true) && o.handle == 0);
        assert(!d.register_userptr_pinned(pg, 4096, o, true) && o.handle == 0);
        assert(!d.alloc_queue_gtt(0, 4096, 0, o) && o.handle == 0);
        assert(!d.map_to_gpu(spare, 1u) && !d.map_to_gpus(spare, {1u, 2u}));
        assert(!d.prepare_compute(1.0, 1, &e) && refused_msg(e)); e.clear();
        assert(!d.init(1.0, 1, &e) && refused_msg(e)); e.clear();
        assert(!d.activate_compute_ranks(1, &e) && refused_msg(e)); e.clear();
        assert(!d.activate_aql_queue(0));
        assert(!d.prepare_aql_queue(0));
        assert(!d.load_code_object("/nonexistent/j5.hsaco", &e) && refused_msg(e)); e.clear();
        assert(!d.load_hsaco(0, "/nonexistent/j5.hsaco", &e) && refused_msg(e)); e.clear();
        assert(!d.load_hsaco_dir("/nonexistent-j5", &e) && refused_msg(e)); e.clear();
        assert(!d.reload_hsaco("all", &e) && refused_msg(e)); e.clear();
        assert(!d.reload_all_hsacos(&e) && refused_msg(e)); e.clear();
        assert(!d.swap_code_dir("/nonexistent-j5", nullptr, &e) && refused_msg(e)); e.clear();
        assert(!d.sdma_copy(0, 0x1000, 0x2000, 64, nullptr, nullptr, &e) && refused_msg(e)); e.clear();
        assert(!d.sdma_upload(0, 0x1000, pg, 64, &e) && refused_msg(e)); e.clear();
        assert(!d.sdma_download(0, pg, 0x1000, 64, &e) && refused_msg(e)); e.clear();
        assert(!d.upload_to_vram(0, 0x1000, pg, 64) && !d.download_from_vram(0, pg, 0x1000, 64));
        assert(!d.submit_batch(0));
        d.ring_doorbell(0);
        std::free(pg);
        assert(T.ioctls == io && T.allocs == al && T.map_calls == mc && T.closes == 0 && d.va_cursor_ == cursor);
        assert(t->handle == snap.handle && t->va == snap.va && t->lifetime_nonce() == snap.lifetime_nonce() && t->host_ptr == snap.host_ptr);
        assert(d.open_ && d.kfd_fd_ == fake_fd && !Device::process_poisoned());
        // Release stays allowed while the teardown is pending.
        T.on_ioctl = nullptr;
        assert(d.release_buffer(spare) && spare.handle == 0);
        // A retry with the cause still present stays pending and touches nothing it must not.
        capture_stderr([&] { d.shutdown(); });
        assert(pending(d) && d.open_ && d.kfd_fd_ == fake_fd && T.closes == 0);
        // Repaired: the re-shutdown completes, clears the flag, closes and releases everything.
        t->set_lifetime_nonce(good);
        d.shutdown();
        assert(!pending(d) && !d.open_ && d.kfd_fd_ == -1 && T.live() == 0);
        assert(!Device::process_poisoned());
    }
    // Latched/busy early returns (poison) also leave the Device pending, and new work stays refused.
    static void j5_latched_pending() {
        T = Trace{};
        Device d; setup(d);
        d.sdma_.resize(1); d.sdma_[0].queue_active = true;     // unprovable state: preflight latches, nothing is destroyed
        capture_stderr([&] { d.shutdown(); });
        assert(Device::process_poisoned() && pending(d) && d.open_ && T.closes == 0);
        const unsigned io = T.ioctls;
        KfdBuffer b; std::string e;
        assert(!d.alloc_vram(0, 4096, 0, b, false) && !d.activate_compute_ranks(1, &e));
        assert(T.ioctls == io);
    }
    static void duplicate_handle_commit(bool userptr) {
        T = Trace{};
        Device d; setup(d);
        KfdBuffer first, second;
        assert(userptr ? d.alloc_userptr_pinned(4096, first, true) : d.alloc_vram(0, 4096, 0, first, true));
        const unsigned maps_before = T.map_calls;
        T.dup_handle_call = T.allocs + 1; T.dup_handle_of = first.handle;   // the kernel hands out a live handle again
        bool ok = true;
        const std::string log = capture_stderr([&] {
            ok = userptr ? d.alloc_userptr_pinned(4096, second, true) : d.alloc_vram(0, 4096, 0, second, true);
        });
        assert(!ok);
        assert(Device::process_poisoned());
        assert(bo_state_count(kBoLive) == 0 && bo_state_count(kBoQuarantined) == 2);   // nothing silently shadowed
        assert(log.find("QUARANTINE") != std::string::npos && log.find("duplicate") != std::string::npos);
        assert(T.map_calls == maps_before);        // the duplicate is never mapped through the stale mapped[] set
        const unsigned io = T.ioctls;
        assert(!d.map_to_gpus(first, {1u, 2u, 3u}) && !d.map_to_gpus(second, {2u}));
        assert(!do_release(d, first) && !do_release(d, second));
        assert(T.ioctls == io && T.frees == 0 && T.unmaps == 0);
        if (userptr) {
            assert(retained<Device>(first.host_ptr, 4096) && retained<Device>(second.host_ptr, 4096));
            assert(!range_released(first.host_ptr, 4096) && !range_released(second.host_ptr, 4096) && mapped_page(first.host_ptr));
        }
        assert(first.handle != 0 && second.handle != 0);
    }
    // Calls made from INSIDE an ioctl: the runtime must not hold its spinlock there (a nested registry query would hang)
    // and a second/aliased release or map of the BO in flight must refuse without touching anything.
    static void inflight_probe(const KfdBuffer& victim, unsigned& probes) {
        const unsigned io = T.ioctls;
        KfdBuffer c1 = victim, c2 = victim;
        Device& d = *g_probe_dev;
        assert(!d.release_buffer(c1) && !d.release_buffer(c2));
        assert(!d.map_to_gpus(victim, {1u, 2u, 3u}) && !d.map_to_gpu(victim, 2u));
        assert(retained_buffer_count_probe() >= 1);            // takes the registry lock: would deadlock if it were held
        assert(Device::host_range_retained(victim.host_ptr ? victim.host_ptr : g_probe_dev, victim.host_ptr ? 4096 : 1) || !victim.host_ptr);
        assert(T.ioctls == io && c1.handle == victim.handle && c2.handle == victim.handle);
        assert(!Device::process_poisoned());
        ++probes;
    }
    static size_t retained_buffer_count_probe() { return Device::retained_buffer_count(); }
    static void releasing_state(unsigned long op) {   // refuse-while-releasing during UNMAP and during FREE
        T = Trace{};
        Device d; setup(d);
        g_probe_dev = &d;
        KfdBuffer b;
        assert(d.alloc_userptr_pinned(4096, b, true));
        unsigned probes = 0;
        const KfdBuffer victim = b;
        T.on_ioctl = [&](unsigned long o) { if (o == op) inflight_probe(victim, probes); };
        alarm(20);   // a lock held across the ioctl shows up as a hang
        assert(do_release(d, b));
        alarm(0);
        assert(probes == 1 && T.unmaps == 1 && T.frees == 1 && T.live() == 0 && retained_count<Device>() == 0);
        assert(!Device::process_poisoned() && T.free_while_mapped == 0);
    }
    static void mapping_state() {   // a release / second map arriving while a MAP is in flight refuses
        T = Trace{};
        Device d; setup(d);
        g_probe_dev = &d;
        KfdBuffer b;
        assert(d.alloc_vram(0, 4096, 0, b, false));
        unsigned probes = 0;
        const KfdBuffer victim = b;
        T.on_ioctl = [&](unsigned long o) { if (o == AMDKFD_IOC_MAP_MEMORY_TO_GPU) inflight_probe(victim, probes); };
        alarm(20);
        assert(d.map_to_gpus(b, {1u, 2u}));
        alarm(0);
        T.on_ioctl = nullptr;
        assert(probes == 1 && T.map_calls == 2 && !Device::process_poisoned());
        assert(do_release(d, b) && T.live() == 0 && sorted_ok_unmapped());
    }
    static bool sorted_ok_unmapped() { return T.unmap_ids.size() == 1 && T.unmap_ids[0].size() == 2; }
    static void ioctl_throws(unsigned long op) {   // exception out of the ioctl layer: fail closed, never escape, host pages kept
        T = Trace{};
        Device d; setup(d);
        KfdBuffer b;
        if (op == AMDKFD_IOC_MAP_MEMORY_TO_GPU) {
            assert(d.alloc_userptr_pinned(4096, b, false));
            T.throw_op = op; T.throw_call = 1; T.throw_seen = 0;
            bool threw = false, ok = true;
            const std::string log = capture_stderr([&] { try { ok = d.map_to_gpus(b, {2u, 3u}); } catch (...) { threw = true; } });
            assert(!threw && !ok);
            assert(count_of(log, "QUARANTINE") == 1 && log.find("op=MAP") != std::string::npos);
        } else {
            assert(d.alloc_userptr_pinned(4096, b, true));
            T.throw_op = op; T.throw_call = 1; T.throw_seen = 0;
            bool threw = false, ok = true;
            const std::string log = capture_stderr([&] { try { ok = do_release(d, b); } catch (...) { threw = true; } });
            assert(!threw && !ok);
            assert(count_of(log, "QUARANTINE") == 1);
        }
        assert(Device::process_poisoned());
        assert(bo_state_count(kReleasingState) == 0 && bo_state_count(kBoQuarantined) == 1);   // not stuck half-way, not Live
        assert(b.handle != 0 && b.host_ptr != nullptr && retained<Device>(b.host_ptr, 4096));
        assert(!range_released(b.host_ptr, 4096) && mapped_page(b.host_ptr) && T.frees == 0);
        const unsigned io = T.ioctls;
        T.throw_op = 0;
        assert(!do_release(d, b) && T.ioctls == io);
        assert_safe_mock();
    }

    // ================= Block 4: verified progress, uncertain MAP / UNMAP =================
    // Any MAP outcome other than rc==0 && full n_success leaves the mapping set unknowable: the BO is quarantined
    // WITHOUT a rollback attempt, FREE or host release, whatever a permissive kernel would accept.
    static void map_uncertain(unsigned after, bool rc0, bool lost, bool permissive, bool borrowed) {
        T = Trace{}; T.map_fail_call = 1; T.map_fail_after = after; T.map_short_rc0 = rc0; T.map_lost_reply = lost;
        T.permissive_free = permissive;
        Device d; setup(d);
        KfdBuffer b;
        void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        assert(page != MAP_FAILED);
        bool ok = true;
        const std::string log = capture_stderr([&] {
            ok = borrowed ? d.register_userptr_pinned(page, 4096, b, true) : d.alloc_userptr_pinned(4096, b, true);
        });
        assert(!ok);
        assert(T.unmap_calls == 0 && T.free_calls == 0 && T.live() == 1);   // nothing guessed, nothing released
        assert(b.handle != 0 && b.host_ptr != nullptr);                      // the record is not zeroed into "clean"
        assert(count_of(log, "QUARANTINE") == 1 && log.find("op=MAP") != std::string::npos);
        assert(Device::process_poisoned());
        if (kRegistry) {
            assert(retained<Device>(b.host_ptr, 4096) && retained_count<Device>() == 1);
            assert(!do_release(d, b) && b.handle != 0 && T.ioctls == T.map_calls + T.allocs);   // refuses; no new ioctl
            assert(T.unmap_calls == 0 && T.free_calls == 0);
        }
        assert_safe_mock();
        assert_sealed(d);
        if (borrowed) { assert(mapped_page(page)); munmap(page, 4096); }
    }
    // UNMAP progress is verified, not assumed from rc: a short n_success, or an error after partial progress,
    // quarantines before FREE.
    static void unmap_not_proven(bool short_rc0, bool permissive) {
        const auto before = Device::release_refusal_count();
        T = Trace{}; T.permissive_free = permissive;
        if (short_rc0) T.unmap_short_call = 1; else T.unmap_err_partial_call = 1;
        Device d; setup(d);
        KfdBuffer b;
        assert(d.alloc_userptr_pinned(4096, b, true));   // mapped on 3 GPUs
        void* host = b.host_ptr;
        bool ok = true;
        const std::string log = capture_stderr([&] { ok = do_release(d, b); });
        assert(!ok && b.handle != 0 && b.host_ptr == host);
        assert(T.unmap_calls == 1 && T.free_calls == 0 && T.live() == 1);   // FREE never attempted after unproven UNMAP
        assert(!Device::teardown_verified(before) && Device::release_refusal_count() == before + 1);
        assert(count_of(log, "QUARANTINE") == 1 && log.find("op=UNMAP") != std::string::npos);
        if (kRegistry) assert(retained<Device>(host, 4096));
        const unsigned io = T.ioctls;
        assert(!do_release(d, b) && T.ioctls == io);
        assert_safe_mock();
        assert_sealed(d);
    }
    static void unmap_fails(int err) {
        T = Trace{}; T.unmap_fail_call = 1; T.fail_errno = err;
        Device d; setup(d);
        KfdBuffer b;
        assert(d.alloc_userptr_pinned(4096, b, true));
        void* host = b.host_ptr;
        bool ok = true;
        const std::string log = capture_stderr([&] { ok = do_release(d, b); });
        assert(!ok && b.handle != 0 && b.host_ptr == host);
        assert(count_of(log, "QUARANTINE") == 1 && log.find("op=UNMAP") != std::string::npos);
        assert(log.find("errno=" + std::to_string(err) + ":") != std::string::npos);
        assert(T.unmap_calls == 1 && T.free_calls == 0 && T.live() == 1);
        assert_safe_mock();
        assert_sealed(d);
    }
    static void free_fails(int err, bool lost_reply) {
        T = Trace{}; T.fail_errno = err;
        if (lost_reply) T.free_eintr_call = 1; else T.free_fail_call = 1;
        Device d; setup(d);
        KfdBuffer b, h;
        assert(d.alloc_vram(0, 4096, 0, b, true));
        assert(d.alloc_userptr_pinned(4096, h, false));
        void* host = h.host_ptr;
        bool ok = true;
        const std::string log = capture_stderr([&] { ok = do_release(d, h); });
        assert(!ok && h.handle != 0 && h.host_ptr == host);   // kernel verdict is not inferred, even if it freed it
        assert(count_of(log, "QUARANTINE") == 1 && log.find("op=FREE") != std::string::npos);
        assert(log.find("errno=" + std::to_string(lost_reply ? EINVAL : err) + ":") != std::string::npos);
        assert(!range_released(host, 4096));
        const unsigned io = T.ioctls;
        assert(!do_release(d, b) && b.handle != 0 && T.ioctls == io);   // the healthy neighbour is not freed after the latch
        if (kRegistry) assert(retained_count<Device>() == 2 && retained<Device>(host, 4096));
        assert_sealed(d);
    }

    // ================= Block 3 (ledger completeness): every live BO survives poison, vector clears and ~Device ============
    static void registry_survives_destruction() {
        T = Trace{}; T.free_fail_call = 2;
        void* page = mmap(nullptr, 3 * 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        assert(page != MAP_FAILED);
        {
            Device d; setup(d);
            d.code_buffers_.resize(3);
            for (size_t i = 0; i < 3; ++i) assert(d.alloc_vram(i, 4096, 0, d.code_buffers_[i], false));
            KfdBuffer ho;   // a borrowed range registered before the failure
            assert(d.register_userptr_pinned(page, 4096, ho, false));
            KfdBuffer own;
            assert(d.alloc_userptr_pinned(4096, own, false));
            void* own_host = own.host_ptr;
            const std::string log = capture_stderr([&] { d.shutdown(); });   // 2nd FREE fails: latch mid-shutdown
            assert(count_of(log, "QUARANTINE") == 1);
            assert(Device::process_poisoned());
            // ho / own are locals that never went through shutdown(): they leave scope with live kernel BOs.
            (void) own_host;
        }   // ~Device + KfdBuffer destructors: the registry must still know every live BO
        assert(T.closes == 0);
        if (kRegistry) {
            assert(retained_count<Device>() == T.live() && T.live() == 4);   // 2 code BOs + borrowed + owned userptr
            assert(retained<Device>(page, 4096));
        }
        assert_safe_mock();
        munmap(page, 3 * 4096);
    }
    static void poison_before_first_free() {   // a queue-DESTROY style latch happens before ANY BO free
        T = Trace{};
        Device d; setup(d);
        void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        assert(page != MAP_FAILED);
        KfdBuffer a, b;
        assert(d.register_userptr_pinned(page, 4096, a, false) && d.alloc_vram(0, 4096, 0, b, false));
        g_kfd_poisoned.store(true);   // Q7 queue timeout / idle-preflight failure: the latch, then every free is refused
        assert(!do_release(d, a) && !do_release(d, b) && a.handle != 0 && b.handle != 0);
        assert(T.unmap_calls == 0 && T.free_calls == 0 && T.live() == 2);
        if (kRegistry) assert(retained<Device>(page, 4096) && retained_count<Device>() == 2);
        assert_safe_mock();
        munmap(page, 4096);
    }

    // ================= Block 6: no allocation after a side-effecting ioctl, bounded tracking, ABI =================
    static void no_alloc_after_ioctl() {
        T = Trace{}; T.arm_new = true;   // operator new throws between an ioctl and the next one / the API return
        Device d; setup(d);
        auto call = [&](auto&& fn) { bool r; try { r = fn(); } catch (const std::bad_alloc&) { g_fail_new = false; std::fprintf(stderr, "bad_alloc escaped at ioctl #%u (allocs=%u maps=%u unmaps=%u frees=%u)\n", T.ioctls, T.allocs, T.map_calls, T.unmap_calls, T.free_calls); assert(!"bad_alloc after ioctl"); } g_fail_new = false; return r; };
        KfdBuffer v1, v2, u1, u2, g;
        assert(call([&] { return d.alloc_vram(0, 4096, 0, v1, false); }));
        assert(call([&] { return d.alloc_vram(1, 4096, 0, v2, true); }));
        assert(call([&] { return d.alloc_userptr_pinned(4096, u1, true); }));
        assert(call([&] { return d.alloc_userptr_pinned(4096, u2, false); }));
        assert(call([&] { return map_one(d, u2, 3u); }));
        void* page = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        KfdBuffer r;
        assert(call([&] { return d.register_userptr_pinned(page, 4096, r, true); }));
        assert(call([&] { return d.alloc_queue_gtt(0, 4096, 0, g); }));
        for (KfdBuffer* b : {&v1, &v2, &u1, &u2, &r, &g}) assert(call([&] { return do_release(d, *b); }));
        assert(T.live() == 0 && T.free_while_mapped == 0);
        // failure legs: quarantine must also not allocate
        T = Trace{}; T.arm_new = true; T.unmap_fail_call = 1;
        KfdBuffer w;
        assert(call([&] { return d.alloc_userptr_pinned(4096, w, true); }));
        assert(!call([&] { return do_release(d, w); }));
        T.arm_new = false;
        munmap(page, 4096);
    }
    static void registry_full_is_clean() {   // exhaustion refuses BEFORE the first ioctl and leaves no side effect
        T = Trace{};
        Device d; setup(d);
        std::vector<KfdBuffer> v;
        v.reserve(20000);
        for (;;) {
            KfdBuffer b;
            const unsigned io = T.ioctls;
            if (!d.alloc_vram(0, 4096, 0, b, false)) { assert(T.ioctls == io && b.handle == 0); break; }
            v.push_back(b);
            assert(v.size() < 20000);
        }
        assert(v.size() >= 1000);
        for (auto& b : v) assert(do_release(d, b));
        assert(T.live() == 0 && !Device::process_poisoned());
        KfdBuffer again;
        assert(d.alloc_vram(0, 4096, 0, again, false) && do_release(d, again));
    }
    static void alloc_ioctl_fails_clean() {
        T = Trace{}; T.alloc_fail_call = 1;
        Device d; setup(d);
        KfdBuffer b;
        assert(!d.alloc_userptr_pinned(4096, b, true) && b.handle == 0 && !Device::process_poisoned() && T.live() == 0);
        assert(retained_count<Device>() == 0);
    }

    // ================= Blocks 2/5: queue-GTT mmap failure, shutdown stops, partial MAP =================
    static void gtt_mmap_fails(bool free_fails) {
        T = Trace{}; T.fail_gtt_mmap = true; T.free_fail_call = free_fails ? 1 : 0;
        Device d; setup(d);
        const uint64_t va = d.va_cursor_;
        KfdBuffer b;
        capture_stderr([&] { assert(!d.alloc_queue_gtt(0, 4096, 0, b)); });
        assert(mapped_page(reinterpret_cast<void*>(va)) == free_fails);   // VA guard goes only once the BO is really gone
        assert(T.live() == (free_fails ? 1u : 0u));
        if (free_fails) assert_sealed(d);
    }
    static void shutdown_stops(bool arena) {
        T = Trace{}; T.free_fail_call = 2;
        {
            Device d; setup(d);
            auto& list = arena ? (d.vram_arenas_.resize(1), d.vram_arenas_[0].chunks) : d.code_buffers_;
            list.resize(3);
            for (size_t i = 0; i < 3; ++i) assert(d.alloc_vram(i, 4096, 0, list[i], false));
            const std::string log = capture_stderr([&] { d.shutdown(); });
            assert(count_of(log, "QUARANTINE") == 1 && log.find("op=FREE") != std::string::npos);
            assert(list.size() == 3 && list[0].handle == 0 && list[1].handle != 0 && list[2].handle != 0);
            assert(T.frees == 1 && T.free_calls == 2 && T.closes == 0 && T.live() == 2);
            assert(d.devices_.size() == 3 && d.kfd_fd_ == fake_fd && d.open_);
            assert_sealed(d);
        }
        assert(T.closes == 0 && T.free_calls == 2);
        if (kRegistry) assert(retained_count<Device>() == 2);
    }
    // destroy_*_queue's free failures propagate (queue records and aliases survive)
    static void rollback_p2p_retains() {   // local rollback vector: records live only in a local, registry still has them
        T = Trace{}; T.map_fail_call = 2; T.map_fail_after = 0;   // second BO's MAP fails
        Device d; setup(d);
        KfdBuffer a, b;
        assert(d.alloc_vram(0, 4096, 0, a, false));
        const bool ok = d.alloc_vram(1, 4096, 0, b, false);
        assert(!ok);
        assert(T.live() == 2 && T.free_calls == 0);
        if (kRegistry) assert(retained_count<Device>() == 2);
        assert_safe_mock();
    }

    // ================= Block 1: the Q7 all-queue drain proof is intact =================
    static void drain(int kind) {   // submit_batch under a stop signal: may _Exit(130) only when EVERY queue is provably idle
        T = Trace{};
        Device d; setup(d, 2);
        d.queues_.resize(2);
        uint64_t wp[2] = {0, 0}, rp[2] = {0, 0};
        AmdSignal sig[2] = {};
        for (int i = 0; i < 2; ++i) {
            auto& q = d.queues_[i];
            q.queue_active = true; q.queue_id = i;
            q.write_ptr = &wp[i]; q.read_ptr = &rp[i]; q.completion_sig = &sig[i];
            q.kernarg_fence_end = 0;
        }
        d.sdma_.resize(2);
        uint64_t sw = 0, sr = 0;
        switch (kind) {
            case 0: break;                                            // healthy control: idle everywhere -> exit 130
            case 1: sig[1].value = 1; break;                          // peer batch still in flight
            case 2: wp[0] = 3; break;                                 // AQL published beyond its last completion barrier
            case 3: d.queues_[1].completion_sig = nullptr; break;     // null state: must not be dereferenced
            case 4: d.sdma_[0].queue_active = true; d.sdma_[0].write_ptr = &sw; d.sdma_[0].read_ptr = &sr;
                    d.sdma_[0].write_cursor = 64; break;              // SDMA still busy (cursor ahead of rptr)
            case 5: d.sdma_[1].queue_active = true; break;            // SDMA state unprovable (null pointers)
        }
        d.active_compute_ranks_ = 0;                                  // a non-exiting call returns false before touching rings
        vj_install_quiesce_signals();
        assert(std::raise(kind % 3 == 0 ? SIGUSR1 : kind % 3 == 1 ? SIGINT : SIGTERM) == 0);
        assert(Device::drain_requested());
        const bool r = d.submit_batch(0);                             // kind 0: _Exit(130) here
        assert(kind != 0 && !r);                                      // reached only if the drain refused to exit
        assert(Device::drain_requested() && !Device::process_poisoned() && T.ioctls == 0);
        d.queues_.clear(); d.sdma_.clear();                           // stack-backed pointers must not outlive this frame
    }
};
}


// ================= Block 2: the two actual owners of borrowed pages =================
// The bench's arena owner (KfdArena) is driven through the SAME hook lambdas the bench installs on the real ring backend.
namespace {
using vegajet::offload::CpuRingBackend;
using TT_ = vegajet::kfd::QueueStartupTest;
struct OwnerRig {
    KfdArena arena{2};
    void* arena_ptr = nullptr;
    size_t arena_len = 0;
    OwnerRig() { TT_::setup(arena.rt_, 1); arena.opened_ = true; }
    CpuRingBackend::Hooks hooks() {   // verbatim from run() in tools/vj208_offload_bench.cpp, plus an observer of the pages
        CpuRingBackend::Hooks h;
        h.register_arena = [this](void* p, size_t n) {
            arena_ptr = p; arena_len = n;
            if (arena.register_arena(p, n)) return true;
            throw std::runtime_error(arena.error().empty() ? std::string("arena registration failed") : arena.error());
        };
        h.unregister_arena = [this](void*, size_t n) { arena.unregister_arena(n); };
        return h;
    }
};
void owner_backend_registration_fails(bool uncertain) {
    T = Trace{};
    if (uncertain) { T.map_fail_call = 1; T.map_fail_after = 0; } else T.alloc_fail_call = 1;   // MAP error vs clean ALLOC error
    OwnerRig rig;
    bool uncertain_thrown = false, other_thrown = false;
    try { CpuRingBackend b({2, kSlotBytes, 64}, vegajet::offload::cold::Isa::Scalar, rig.hooks()); }
    catch (const vegajet::offload::ArenaOwnershipUncertain&) { uncertain_thrown = true; }
    catch (const std::exception&) { other_thrown = true; }
    assert(rig.arena_ptr && rig.arena_len);
    assert(rig.arena.registrations() == 0 && rig.arena.unregistrations() == 0);   // no false success, no false count
    if (uncertain) {
        assert(uncertain_thrown && !other_thrown);
        assert(T.live() == 1 && T.free_calls == 0 && T.unmap_calls == 0);          // BO still held by the kernel
        assert(!range_released(rig.arena_ptr, rig.arena_len));                      // whole mapping + lock retained
        assert(mapped_page(rig.arena_ptr));
        assert(retained<vegajet::kfd::Device>(rig.arena_ptr, rig.arena_len) == true);
        assert(vegajet::kfd::Device::process_poisoned());
        TT_::assert_safe_mock();
    } else {   // clean failure control: the backend cleans up as before
        assert(!uncertain_thrown && other_thrown && T.live() == 0 && ! vegajet::kfd::Device::process_poisoned());
        assert(range_released(rig.arena_ptr, rig.arena_len));
        assert(!retained<vegajet::kfd::Device>(rig.arena_ptr, rig.arena_len) || !kRegistry);
    }
    rig.arena.opened_ = false;   // the rig's fake device is not shut down through the bench path
}
void owner_backend_success() {
    T = Trace{};
    OwnerRig rig;
    void* p; size_t n;
    {
        CpuRingBackend b({2, kSlotBytes, 64}, vegajet::offload::cold::Isa::Scalar, rig.hooks());
        p = rig.arena_ptr; n = rig.arena_len;
        assert(rig.arena.registrations() == 1 && T.live() == 1 && retained<vegajet::kfd::Device>(p, n));
    }   // drain, unregister (verified release), munlock, munmap
    assert(rig.arena.unregistrations() == 1 && T.live() == 0 && T.free_while_mapped == 0);
    assert(range_released(p, n) && !retained<vegajet::kfd::Device>(p, n) == (kRegistry));
    rig.arena.opened_ = false;
}
void owner_backend_unregister_refused() {   // child: terminate() is the fail-closed end; the pages must still be intact then
    T = Trace{}; T.free_fail_call = 1;
    OwnerRig rig;
    static void* p; static size_t n;
    signal(SIGABRT, [](int) { _exit(range_released(p, n) ? 3 : 0); });   // 0 only if nothing was unmapped/unlocked first
    {
        CpuRingBackend b({2, kSlotBytes, 64}, vegajet::offload::cold::Isa::Scalar, rig.hooks());
        p = rig.arena_ptr; n = rig.arena_len;
    }   // ~Impl -> cleanup -> unregister throws -> std::terminate
    _exit(4);   // reaching here means a refused unregister was swallowed
}
void bench_bulk(int mode) {   // 0 reg uncertain, 1 clean reg failure, 2 release refused after the body, 3 clean release
    T = Trace{};
    if (mode == 0) { T.map_fail_call = 1; T.map_fail_after = 0; }
    if (mode == 1) T.alloc_fail_call = 1;
    if (mode == 2) T.free_fail_call = 1;
    OwnerRig rig;
    rig.arena.sdma_ok_ = false;   // the transfer body then fails on a missing kernel, without any device work
    unsigned before = 0; (void) before;
    KfdArena::BulkResult r;
    std::string log = capture_stderr([&] { r = rig.arena.bulk_bandwidth(kChunkCap, 1); });
    assert(!r.ok);
    if (mode == 0) {
        assert(r.error.find("ownership uncertain") != std::string::npos);
        assert(T.live() == 1 && T.free_calls == 0);
        // the bulk host mapping is the only 4 MiB released-nowhere range: nothing was handed back to the OS
        for (const auto& bo : T.bos) assert(!range_released(reinterpret_cast<void*>(bo.second.host), bo.second.len));
        assert( vegajet::kfd::Device::process_poisoned());
    } else if (mode == 1) {
        assert(r.error == "bulk host buffer registration failed" && T.live() == 0 && ! vegajet::kfd::Device::process_poisoned());
        bool munmapped = false; for (const auto& x : T.released) munmapped |= x.second == kChunkCap; assert(munmapped);
    } else if (mode == 2) {
        assert(r.error.find("release refused") != std::string::npos && T.live() == 1);
        for (const auto& bo : T.bos) assert(!range_released(reinterpret_cast<void*>(bo.second.host), bo.second.len));
        assert(retained_count<vegajet::kfd::Device>() == (kRegistry ? 1u : 0u));
    } else {
        assert(T.live() == 0 && ! vegajet::kfd::Device::process_poisoned());
        bool munmapped = false; for (const auto& x : T.released) munmapped |= x.second == kChunkCap; assert(munmapped);
    }
    rig.arena.opened_ = false;
}
}

static unsigned failures = 0;
static void isolated(const char* name, const std::function<void()>& fn, int expect_exit = 0) {
    std::fflush(nullptr);
    const pid_t pid = fork();
    assert(pid >= 0);
    if (pid == 0) { fn(); _exit(0); }
    int st = 0;
    assert(waitpid(pid, &st, 0) == pid);
    const bool ok = WIFEXITED(st) && WEXITSTATUS(st) == expect_exit;
    std::fprintf(stdout, "%s %s\n", ok ? "ok  " : "FAIL", name);
    if (!ok) std::fprintf(stdout, "     status: %s %d\n", WIFSIGNALED(st) ? "signal" : "exit", WIFSIGNALED(st) ? WTERMSIG(st) : WEXITSTATUS(st));
    failures += !ok;
}

int main() {
    using TT = vegajet::kfd::QueueStartupTest;
    // Static ABI facts: KfdBuffer layout and the const/void signatures consumers compiled against Q7 rely on.
    static_assert(std::is_standard_layout_v<vegajet::kfd::KfdBuffer> && std::is_trivially_copyable_v<vegajet::kfd::KfdBuffer>);
    static_assert(std::is_same_v<decltype(&vegajet::kfd::Device::map_to_gpus),
                                 bool (vegajet::kfd::Device::*)(const vegajet::kfd::KfdBuffer&, const std::vector<uint32_t>&)>);
    static_assert(std::is_same_v<decltype(&vegajet::kfd::Device::free_buffer), void (vegajet::kfd::Device::*)(vegajet::kfd::KfdBuffer&)>);
    std::printf("layout KfdBuffer size=%zu align=%zu Device size=%zu registry=%d\n", sizeof(vegajet::kfd::KfdBuffer),
                alignof(vegajet::kfd::KfdBuffer), sizeof(vegajet::kfd::Device), int(kRegistry));
    // Each case forks: the process-wide latch is sticky by design and failures abort the child only.
    isolated("owner-only vs all-rank release, strict kernel", [] { TT::owner_only_and_all_rank(false); });
    isolated("owner-only vs all-rank release, lenient kernel", [] { TT::owner_only_and_all_rank(true); });
    isolated("borrowed host, one GPU", [] { TT::borrowed_ok(false); });
    isolated("borrowed host, all GPUs", [] { TT::borrowed_ok(true); });
    isolated("empty / double release / empty map", [] { TT::empty_double_and_noop(); });
    isolated("clean shutdown (control)", [] { TT::shutdown_clean(); });
    isolated("unknown handle invalidates result", [] { TT::unregistered_release(); });
    // Block 4
    for (bool borrowed : {false, true}) for (bool perm : {false, true}) {
        isolated("MAP error after 0 devices", [=] { TT::map_uncertain(0, false, false, perm, borrowed); });
        isolated("MAP error after partial progress (1 of 3)", [=] { TT::map_uncertain(1, false, false, perm, borrowed); });
        isolated("MAP rc 0 with short n_success (2 of 3)", [=] { TT::map_uncertain(2, true, false, perm, borrowed); });
        isolated("MAP reply lost (kernel mapped all)", [=] { TT::map_uncertain(0, false, true, perm, borrowed); });
    }
    for (bool perm : {false, true}) {
        isolated("UNMAP rc 0 with short n_success", [=] { TT::unmap_not_proven(true, perm); });
        isolated("UNMAP error after partial progress", [=] { TT::unmap_not_proven(false, perm); });
    }
    for (int e : {EIO, ETIME, EINVAL, ENOENT}) isolated("UNMAP fails", [e] { TT::unmap_fails(e); });
    for (int e : {EIO, EBUSY, ETIME}) isolated("FREE fails", [e] { TT::free_fails(e, false); });
    isolated("FREE reply lost (EINTR then EINVAL)", [] { TT::free_fails(EINTR, true); });
    // Block 3
    isolated("registry survives poison, shutdown stop and ~Device", [] { TT::registry_survives_destruction(); });
    isolated("poison before the first free: all live BOs still known", [] { TT::poison_before_first_free(); });
    // Block 6
    isolated("no operator new between an ioctl and its commit (healthy + quarantine legs)", [] { TT::no_alloc_after_ioctl(); });
    isolated("registry exhaustion refuses before any ioctl", [] { TT::registry_full_is_clean(); });
    isolated("ALLOC ioctl failure is a clean failure", [] { TT::alloc_ioctl_fails_clean(); });
    // Blocks 2/5 support
    isolated("queue GTT mmap fails, FREE ok", [] { TT::gtt_mmap_fails(false); });
    isolated("queue GTT mmap fails, FREE refused", [] { TT::gtt_mmap_fails(true); });
    isolated("shutdown stops at failed free (code buffers)", [] { TT::shutdown_stops(false); });
    isolated("shutdown stops at failed free (arena chunks)", [] { TT::shutdown_stops(true); });
    isolated("local rollback keeps records after partial MAP", [] { TT::rollback_p2p_retains(); });
    // B2: identity, duplicate handles, Releasing state, no lock across ioctl, exceptions
    for (int kind : {0, 1, 2}) isolated("B2 stale copy after handle reuse: release/map refused, new BO untouched", [=] { TT::stale_copy_after_handle_reuse(kind); });
    isolated("B2 handle reuse healthy cycles (control)", [] { TT::handle_reuse_healthy_cycles(); });
    // J1: identity across Device lifetimes
    for (int kind : {0, 1, 2}) for (int via : {0, 1, 2}) isolated("J1 stale copy across Device lifetimes: refused, no ioctl, no poison, new BO untouched", [=] { TT::j1_stale_across_lifetimes(kind, via); });
    for (int kind : {0, 1, 2}) isolated("J1 concurrent Devices: owner mismatch refused, own BOs work", [=] { TT::j1_concurrent_and_owner(kind); });
#ifndef J1_RED_BASELINE
    isolated("J1 forged/zero lifetime nonce refused; nonces differ per lifetime", [] { TT::j1_forged_descriptor(); });
    {   // ABI: the nonce lives in former padding; every pre-existing offset and the size are unchanged
        using B = vegajet::kfd::KfdBuffer;
        static_assert(sizeof(B) == 48 && offsetof(B, va) == 0 && offsetof(B, size) == 8 && offsetof(B, handle) == 16 &&
                      offsetof(B, host_ptr) == 24 && offsetof(B, borrowed_host) == 32 && offsetof(B, owner_gpu_id) == 36 &&
                      offsetof(B, flags) == 40 && offsetof(B, is_userptr) == 44 && offsetof(B, is_hugetlb) == 45);
    }
#endif
    for (bool up : {false, true}) isolated("B2 duplicate handle at commit: both quarantined, latched", [=] { TT::duplicate_handle_commit(up); });
    isolated("B2 releasing state during UNMAP: aliased release/map refused, lock free", [] { TT::releasing_state(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU); });
    isolated("B2 releasing state during FREE: aliased release/map refused, lock free", [] { TT::releasing_state(AMDKFD_IOC_FREE_MEMORY_OF_GPU); });
    isolated("B2 map in flight: aliased release/map refused, lock free", [] { TT::mapping_state(); });
    for (unsigned long op : {(unsigned long) AMDKFD_IOC_MAP_MEMORY_TO_GPU, (unsigned long) AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, (unsigned long) AMDKFD_IOC_FREE_MEMORY_OF_GPU})
        isolated("B2 ioctl exception: fail closed, quarantined, host pages kept", [=] { TT::ioctl_throws(op); });
    // J2/J3/J4
    for (int kind : {0, 1}) isolated("J2 FREE-window handle recycle: record and pages kept, quarantined, refused", [=] { TT::j2_free_window_recycle(kind); });
    isolated("J2 UNMAP->FREE handle ambiguity: no FREE issued", [] { TT::j2_unmap_free_ambiguity(); });
    isolated("J2 MAP success on a record quarantined meanwhile: refused", [] { TT::j2_map_on_quarantined(); });
    isolated("J3 trusted va-only drift healed visibly (control)", [] { TT::j3_heal_trusted_va(); });
    for (int kind : {0, 1, 2, 3, 4, 5}) isolated("J3 untrusted/stale descriptor: not healed, caller BO untouched", [=] { TT::j3_untrusted_not_healed(kind); });
    isolated("J4 refused release in shutdown: no clear, no close", [] { TT::j4_no_clear_after_unlatched_refusal(); });
    isolated("J5 half-shut Device refuses new work, phase 0 (SDMA)", [] { TT::j5_half_shut_matrix(0); });
    isolated("J5 half-shut Device refuses new work, phase 1 (AQL)", [] { TT::j5_half_shut_matrix(1); });
    isolated("J5 half-shut Device refuses new work, phase 2 (loaded_modules)", [] { TT::j5_half_shut_matrix(2); });
    isolated("J5 half-shut Device refuses new work, phase 3 (code_buffers)", [] { TT::j5_half_shut_matrix(3); });
    isolated("J5 half-shut Device refuses new work, phase 4 (p2p)", [] { TT::j5_half_shut_matrix(4); });
    isolated("J5 half-shut Device refuses new work, phase 5 (host arena)", [] { TT::j5_half_shut_matrix(5); });
    isolated("J5 half-shut Device refuses new work, phase 6 (VRAM chunk)", [] { TT::j5_half_shut_matrix(6); });
    isolated("J5 half-shut Device refuses new work, phase 7 (VRAM slab)", [] { TT::j5_half_shut_matrix(7); });
    isolated("J5 latched early return leaves the Device pending", [] { TT::j5_latched_pending(); });
    // Block 1
    isolated("Q7 drain: healthy control exits 130", [] { TT::drain(0); }, 130);
    isolated("Q7 drain: peer batch in flight", [] { TT::drain(1); });
    isolated("Q7 drain: AQL published beyond last completion barrier", [] { TT::drain(2); });
    isolated("Q7 drain: null signal state", [] { TT::drain(3); });
    isolated("Q7 drain: SDMA busy", [] { TT::drain(4); });
    isolated("Q7 drain: SDMA state unprovable", [] { TT::drain(5); });
    isolated("ring backend + bench hooks: MAP error -> ownership uncertain, arena retained", [] { owner_backend_registration_fails(true); });
    isolated("ring backend + bench hooks: clean ALLOC failure cleans up (control)", [] { owner_backend_registration_fails(false); });
    isolated("ring backend + bench hooks: success, drain, verified unregister, unmap", [] { owner_backend_success(); });
    isolated("ring backend + bench hooks: refused unregister terminates with pages intact", [] { owner_backend_unregister_refused(); });
    isolated("bench bulk leg: MAP error keeps the host buffer", [] { bench_bulk(0); });
    isolated("bench bulk leg: clean registration failure unmaps (control)", [] { bench_bulk(1); });
    isolated("bench bulk leg: refused release keeps the host buffer and fails the result", [] { bench_bulk(2); });
    isolated("bench bulk leg: clean release unmaps (control)", [] { bench_bulk(3); });
    if (failures) { std::printf("FAILED: %u case(s)\n", failures); return 1; }
    std::puts("PASS: buffer ownership, uncertain MAP/UNMAP quarantine, registry, no post-ioctl allocation, Q7 drain");
}
