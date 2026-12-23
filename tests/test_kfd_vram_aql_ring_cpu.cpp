// SPDX-License-Identifier: AGPL-3.0-only
// No hardware. The real core/kfd_runtime.cpp (linked into this executable) runs with wrapped KFD syscalls and
// anonymous memory. Covers VJ_VRAM_AQL_RING fallback paths, VRAM ring/kernarg allocation flags, deferred header
// ordering, HDP flush sequencing, and VJ_VRAM_KERNARG=2 packet-0 SYSTEM acquire enforcement.
#include "core/kfd_aql.hpp"
#include "core/kfd_device.hpp"
#include "core/gpu_select.hpp"
#include "core/host_preflight.hpp"
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/wait.h>
#include <cassert>
#include <cerrno>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <signal.h>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
constexpr int fake_fd = 77777;
constexpr uint32_t kCwsr = 65536, kStack = 4096;

struct AllocRec { uint32_t flags = 0; uint64_t size = 0; };
struct Trace {
    bool reject_mmio = false;
    bool reject_ring = false;
    unsigned allocs = 0, frees = 0, maps = 0, closes = 0;
    std::vector<AllocRec> recs;
} trace;
}

// Not linked into this target; references are unreachable because no real device open is attempted.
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
    if (fd == fake_fd) { ++trace.closes; return 0; }
    return __real_close(fd);
}
extern "C" int __wrap_ioctl(int fd, unsigned long op, ...) {
    assert(fd == fake_fd);
    va_list args;
    va_start(args, op);
    void* p = va_arg(args, void*);
    va_end(args);
    if (op == AMDKFD_IOC_ALLOC_MEMORY_OF_GPU) {
        auto& a = *static_cast<kfd_ioctl_alloc_memory_of_gpu_args*>(p);
        if ((a.flags & KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP) && trace.reject_mmio) { errno = EINVAL; return -1; }
        if (trace.reject_ring && (a.flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM) &&
            (a.flags & KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE) && a.size == 2048ULL * 64ULL) {
            errno = EINVAL;
            return -1;
        }
        a.handle = ++trace.allocs;
        a.mmap_offset = 0x10000000ULL + static_cast<uint64_t>(a.handle) * 0x100000ULL;
        trace.recs.push_back({a.flags, a.size});
        return 0;
    }
    if (op == AMDKFD_IOC_MAP_MEMORY_TO_GPU) {
        auto& a = *static_cast<kfd_ioctl_map_memory_to_gpu_args*>(p);
        ++trace.maps;
        a.n_success = a.n_devices;
        return 0;
    }
    if (op == AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU) {
        auto& a = *static_cast<kfd_ioctl_unmap_memory_from_gpu_args*>(p);
        a.n_success = a.n_devices;
        return 0;
    }
    if (op == AMDKFD_IOC_FREE_MEMORY_OF_GPU) {
        ++trace.frees;
        return 0;
    }
    std::abort();
}
extern "C" void* __real_mmap(void*, size_t, int, int, int, off_t);
extern "C" void* __wrap_mmap(void* a, size_t n, int prot, int flags, int fd, off_t off) {
    if (fd == -1) return __real_mmap(a, n, prot, flags, fd, off);
    assert(fd == fake_fd);
    return __real_mmap(a, n, prot, MAP_PRIVATE | MAP_ANONYMOUS | (a ? MAP_FIXED : 0), -1, 0);
}

namespace {
// Optional read-back trap: proves the HDP flush/probe sequence runs after the deferred headers are written and
// before write_ptr/doorbell advance.
alignas(4096) static uint8_t g_probe_page[4096];
static volatile sig_atomic_t g_trap_hits = 0;
static vegajet::kfd::AqlDispatchPacket* g_trap_ring = nullptr;
static volatile uint32_t* g_trap_hdp = nullptr;
static uint64_t* g_trap_write = nullptr;
static uint64_t* g_trap_bell = nullptr;
static uint16_t g_trap_hdr0 = 0, g_trap_hdr1 = 0;
static uint32_t g_trap_hdp_val = 1;
static uint64_t g_trap_write_val = 1, g_trap_bell_val = 0;
static bool g_trap_dirty = false;

extern "C" void trap_handler(int sig, siginfo_t*, void*) {
    if (sig != SIGSEGV || !g_trap_hdp) _exit(99);
    g_trap_hdr0 = g_trap_ring[0].header;
    g_trap_hdr1 = g_trap_ring[1].header;
    g_trap_hdp_val = *g_trap_hdp;
    g_trap_write_val = *g_trap_write;
    g_trap_bell_val = *g_trap_bell;
    g_trap_dirty = false;
    ++g_trap_hits;
    if (mprotect(g_probe_page, sizeof(g_probe_page), PROT_READ | PROT_WRITE) != 0) _exit(98);
}

std::string capture_stderr(const std::function<void()>& fn) {
    int fds[2];
    assert(pipe(fds) == 0);
    const int saved = dup(2);
    assert(saved >= 0);
    assert(dup2(fds[1], 2) >= 0);
    fn();
    std::fflush(stderr);
    dup2(saved, 2);
    __real_close(fds[1]);
    __real_close(saved);
    std::string out;
    char buf[1024];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof buf)) > 0) out.append(buf, static_cast<size_t>(n));
    __real_close(fds[0]);
    return out;
}
}  // namespace

namespace vegajet::kfd {
struct QueueStartupTest {
    static void init(Device& d) {
        assert(d.begin_lifetime());
        d.devices_.resize(1);
        d.queues_.resize(1);
        auto& g = d.devices_[0];
        g.gpu_id = 1;
        g.drm_fd = fake_fd;
        g.cwsr_size = kCwsr;
        g.ctl_stack_size = kStack;
        d.all_gpu_ids_.push_back(1);
        d.kfd_fd_ = fake_fd;
        d.open_ = true;
        d.va_cursor_ = 1ull << 45;
        d.va_limit_ = d.va_cursor_ + (1ull << 39) - (1ull << 36);
    }
    static void cleanup(Device& d) {
        if (!d.queues_.empty()) {
            assert(d.destroy_aql_queue(0));
            d.queues_.clear();
        }
        d.devices_.clear();
        d.all_gpu_ids_.clear();
        d.kfd_fd_ = -1;
        d.open_ = false;
    }
    static void clear_env() {
        unsetenv("VJ_VRAM_KERNARG");
        unsetenv("VJ_VRAM_KERNARG_FLUSH");
        unsetenv("VJ_VRAM_AQL_RING");
        unsetenv("VEGAJET_QUEUE_USERPTR");
    }

    static void fallback_ring_rejected() {
        clear_env();
        trace = Trace{};
        trace.reject_ring = true;
        setenv("VJ_VRAM_AQL_RING", "1", 1);
        Device d;
        init(d);
        bool ok = false;
        const std::string log = capture_stderr([&] { ok = d.prepare_aql_queue(0); });
        assert(ok);
        auto& q = d.queues_[0];
        assert(q.ring_vram == 0 && q.ring_buf.host_ptr != nullptr);
        assert((q.ring_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_GTT) != 0);
        assert((q.ring_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM) == 0);
        assert(log.find("VJ_VRAM_AQL_RING=1") != std::string::npos);
        assert(log.find("GTT AQL ring kept") != std::string::npos);
        // HDP page was allocated only for the rejected ring and must be released cleanly.
        assert(q.hdp_flush == nullptr && q.hdp_buf.handle == 0);
        cleanup(d);
    }

    static void fallback_no_hdp() {
        clear_env();
        trace = Trace{};
        trace.reject_mmio = true;
        setenv("VJ_VRAM_AQL_RING", "1", 1);
        setenv("VJ_VRAM_KERNARG", "2", 1);
        Device d;
        init(d);
        bool ok = false;
        const std::string log = capture_stderr([&] { ok = d.prepare_aql_queue(0); });
        assert(ok);
        auto& q = d.queues_[0];
        assert(q.ring_vram == 0 && q.kernarg_vram == 0 && q.hdp_flush == nullptr);
        assert((q.ring_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_GTT) != 0);
        assert((q.kernarg_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_GTT) != 0);
        assert(log.find("VJ_VRAM_AQL_RING=1: no HDP flush page") != std::string::npos);
        assert(log.find("VJ_VRAM_KERNARG: no HDP flush page") != std::string::npos);
        cleanup(d);

        // Readback-only override preserves the VRAM NC kernarg ring when the HDP page is unavailable.
        clear_env();
        trace = Trace{};
        trace.reject_mmio = true;
        setenv("VJ_VRAM_KERNARG", "2", 1);
        setenv("VJ_VRAM_KERNARG_FLUSH", "readback", 1);
        Device d2;
        init(d2);
        assert(d2.prepare_aql_queue(0));
        auto& q2 = d2.queues_[0];
        assert(q2.ring_vram == 0 && q2.kernarg_vram == 2 && q2.hdp_flush == nullptr);
        assert((q2.kernarg_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM) != 0);
        assert((q2.kernarg_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC) != 0);
        assert((q2.kernarg_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_COHERENT) == 0);
        cleanup(d2);
    }

    static void vram_ring_and_nc_alloc() {
        clear_env();
        trace = Trace{};
        setenv("VJ_VRAM_AQL_RING", "1", 1);
        setenv("VJ_VRAM_KERNARG", "2", 1);
        Device d;
        init(d);
        assert(d.prepare_aql_queue(0));
        auto& q = d.queues_[0];
        assert(q.ring_vram == 1 && q.kernarg_vram == 2);
        assert(q.hdp_flush != nullptr && q.hdp_buf.handle != 0);
        assert((q.ring_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM) != 0);
        assert((q.ring_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC) != 0);
        assert((q.ring_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_COHERENT) != 0);
        assert((q.ring_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE) != 0);
        assert((q.ring_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE) != 0);
        assert((q.kernarg_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_VRAM) != 0);
        assert((q.kernarg_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC) != 0);
        assert((q.kernarg_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE) != 0);
        assert((q.kernarg_buf.flags & KFD_IOC_ALLOC_MEM_FLAGS_COHERENT) == 0);
        assert(q.deferred_hdr.size() == q.ring_packets);
        assert(q.ring_dirty && q.kernarg_dirty && q.ring_probe && q.kernarg_probe);
        assert(q.ring_buf.size == 2048ULL * 64ULL);
        auto* pkts = reinterpret_cast<AqlDispatchPacket*>(q.ring_buf.host_ptr);
        for (uint32_t i = 0; i < q.ring_packets; ++i) assert(pkts[i].header == kPacketTypeInvalid);
        cleanup(d);

        // Ring rejection while kernarg VRAM succeeds keeps the shared HDP page for the kernarg ring.
        clear_env();
        trace = Trace{};
        trace.reject_ring = true;
        setenv("VJ_VRAM_AQL_RING", "1", 1);
        setenv("VJ_VRAM_KERNARG", "2", 1);
        Device d2;
        init(d2);
        bool ok = false;
        const std::string log = capture_stderr([&] { ok = d2.prepare_aql_queue(0); });
        assert(ok);
        auto& q2 = d2.queues_[0];
        assert(q2.ring_vram == 0 && q2.kernarg_vram == 2 && q2.hdp_flush != nullptr);
        assert(log.find("GTT AQL ring kept") != std::string::npos);
        cleanup(d2);
    }

    static void host_queue(Device& d, std::vector<AqlDispatchPacket>& ring, std::vector<uint8_t>& kernargs,
                           std::vector<uint16_t>& deferred, uint64_t& read, uint64_t& write, uint64_t& bell,
                           AmdSignal& sig) {
        d.queues_.resize(1);
        auto& q = d.queues_[0];
        q.queue_active = false;
        q.ring_packets = static_cast<uint32_t>(ring.size());
        q.ring_buf.host_ptr = ring.data();
        q.ring_buf.size = ring.size() * sizeof(AqlDispatchPacket);
        q.ring_buf.va = 0x200000;
        q.kernarg_host = kernargs.data();
        q.kernarg_va = 0x100000;
        q.kernarg_capacity = 1024;
        q.read_ptr = &read;
        q.write_ptr = &write;
        q.doorbell = &bell;
        q.completion_sig = &sig;
        sig.kind = 1;
        sig.value = 0;
        q.deferred_hdr = deferred;
        q.deferred_begin = 0;
        q.kernarg_keys.assign(2048u, KfdAqlQueue::KernargSlotKey{});
        q.ring_guard.retune(q.ring_packets);
        q.rw_ptr_buf.va = 0x300000;
        d.open_ = true;
        d.active_compute_ranks_ = 1;
    }

    static void header_and_hdp_ordering() {
        clear_env();
        trace = Trace{};
        Device d;
        d.open_ = true;
        std::vector<AqlDispatchPacket> ring(2048);
        for (auto& p : ring) p.header = kPacketTypeInvalid;
        std::vector<uint8_t> kernargs(2048 * 1024);
        std::vector<uint16_t> deferred(ring.size(), 0);
        uint64_t read = 0, write = 0, bell = UINT64_MAX;
        AmdSignal sig{};
        host_queue(d, ring, kernargs, deferred, read, write, bell, sig);
        auto& q = d.queues_[0];
        volatile uint32_t hdp_reg = 0xdeadbeef;
        uint8_t kprobe = 0, rprobe = 0;
        q.kernarg_vram = 1;
        q.ring_vram = 1;
        q.kernarg_dirty = false;
        q.ring_dirty = false;
        q.hdp_flush = &hdp_reg;
        q.kernarg_probe = &kprobe;
        q.ring_probe = &rprobe;
        LoadedKernel kernel{};
        kernel.kd_gpu_va = 0x6000;
        uint32_t arg = 7;
        assert(d.enqueue_kernel(0, kernel, 64, 1, 1, 64, 1, 1, &arg, sizeof arg, true));
        assert(ring[0].header == kPacketTypeInvalid);
        assert(q.ring_dirty && q.kernarg_dirty);
        assert(write == 0 && bell == UINT64_MAX && hdp_reg == 0xdeadbeef);
        assert(d.enqueue_kernel(0, kernel, 64, 1, 1, 64, 1, 1, &arg, sizeof arg, true));
        assert(ring[1].header == kPacketTypeInvalid);
        assert(d.prepare_batch(0));
        assert(ring[2].header == kPacketTypeInvalid);
        assert(write == 0 && bell == UINT64_MAX && hdp_reg == 0xdeadbeef);
        assert(aql_publish_packets(q));
        assert(ring[0].header == make_aql_header(kPacketTypeKernelDispatch, true, kFenceScopeAgent, kFenceScopeAgent));
        assert(ring[1].header == make_aql_header(kPacketTypeKernelDispatch, true, kFenceScopeAgent, kFenceScopeAgent));
        assert(ring[2].header == make_aql_header(kPacketTypeBarrierAnd, true, kFenceScopeSystem, kFenceScopeSystem));
        assert(write == 3 && bell == 2);
        assert(hdp_reg == 0);
        assert(!q.kernarg_dirty && !q.ring_dirty);
        assert(q.kernarg_flushes == 1 && q.ring_flushes == 1);
        assert(aql_publish_packets(q));
        assert(q.kernarg_flushes == 1 && q.ring_flushes == 1);
        q.ring_buf.host_ptr = nullptr;
        q.ring_buf.size = q.ring_buf.va = 0;
        q.kernarg_host = nullptr;
        d.queues_.clear();
        d.devices_.clear();
        d.open_ = false;
    }

    static void hdp_flush_sequence_trap() {
#if !defined(__SANITIZE_ADDRESS__) && !defined(__SANITIZE_THREAD__) && defined(__linux__) && defined(__x86_64__)
        clear_env();
        trace = Trace{};
        Device d;
        d.open_ = true;
        std::vector<AqlDispatchPacket> ring(2048);
        for (auto& p : ring) p.header = kPacketTypeInvalid;
        std::vector<uint8_t> kernargs(2048 * 1024);
        std::vector<uint16_t> deferred(ring.size(), 0);
        uint64_t read = 0, write = 0, bell = UINT64_MAX;
        AmdSignal sig{};
        host_queue(d, ring, kernargs, deferred, read, write, bell, sig);
        auto& q = d.queues_[0];
        volatile uint32_t hdp_reg = 0xdeadbeef;
        uint8_t kprobe = 0;
        q.kernarg_vram = 1;
        q.ring_vram = 1;
        q.hdp_flush = &hdp_reg;
        q.kernarg_probe = &kprobe;
        LoadedKernel kernel{};
        kernel.kd_gpu_va = 0x6000;
        uint32_t arg = 7;
        assert(d.enqueue_kernel(0, kernel, 64, 1, 1, 64, 1, 1, &arg, sizeof arg, true));
        // enqueue_kernel updates ring_probe to the packet byte; point it at the guarded page for the flush trap.
        q.ring_probe = g_probe_page;
        g_probe_page[0] = 0;
        g_trap_ring = ring.data();
        (void)g_trap_dirty;
        g_trap_hdp = &hdp_reg;
        g_trap_write = &write;
        g_trap_bell = &bell;
        g_trap_hits = 0;
        struct sigaction sa{}, old{};
        sa.sa_sigaction = trap_handler;
        sa.sa_flags = SA_SIGINFO;
        sigemptyset(&sa.sa_mask);
        assert(sigaction(SIGSEGV, &sa, &old) == 0);
        assert(mprotect(g_probe_page, sizeof(g_probe_page), PROT_NONE) == 0);
        assert(aql_publish_packets(q));
        assert(sigaction(SIGSEGV, &old, nullptr) == 0);
        assert(g_trap_hits == 1);
        // At the read-back probe: headers already published into the ring, HDP flush already written,
        // write_ptr/doorbell still untouched.
        assert(g_trap_hdr0 == make_aql_header(kPacketTypeKernelDispatch, true, kFenceScopeAgent, kFenceScopeAgent));
        assert(g_trap_hdr1 == kPacketTypeInvalid);
        assert(g_trap_hdp_val == 0);
        assert(g_trap_write_val == 0 && g_trap_bell_val == UINT64_MAX);
        // After the probe: dirty cleared and write_ptr/doorbell advanced.
        assert(write == 1 && bell == 0);
        assert(!q.ring_dirty && !q.kernarg_dirty);
        q.ring_buf.host_ptr = nullptr;
        q.ring_buf.size = q.ring_buf.va = 0;
        q.kernarg_host = nullptr;
        d.queues_.clear();
        d.devices_.clear();
        d.open_ = false;
#endif
    }

    static void packet0_system_under_nc() {
        clear_env();
        trace = Trace{};
        Device d;
        d.open_ = true;
        std::vector<AqlDispatchPacket> ring(2048);
        for (auto& p : ring) p.header = kPacketTypeInvalid;
        std::vector<uint8_t> kernargs(2048 * 1024);
        std::vector<uint16_t> deferred(ring.size(), 0);
        uint64_t read = 0, write = 0, bell = UINT64_MAX;
        AmdSignal sig{};
        host_queue(d, ring, kernargs, deferred, read, write, bell, sig);
        auto& q = d.queues_[0];
        uint8_t kprobe = 0;
        q.kernarg_vram = 2;   // MTYPE_NC
        q.ring_vram = 0;
        q.kernarg_probe = &kprobe;
        d.set_dispatch_fences(kFenceScopeAgent, kFenceScopeAgent);
        LoadedKernel kernel{};
        kernel.kd_gpu_va = 0x6000;
        uint32_t arg = 7;
        for (int i = 0; i < 3; ++i)
            assert(d.enqueue_kernel(0, kernel, 64, 1, 1, 64, 1, 1, &arg, sizeof arg, true));
        for (int i = 0; i < 3; ++i) assert(ring[i].header == kPacketTypeInvalid);
        assert(aql_publish_packets(q));
        auto acq = [](uint16_t h) { return static_cast<uint16_t>((h >> 9) & 3u); };
        assert(acq(ring[0].header) == kFenceScopeSystem);
        assert(acq(ring[1].header) == kFenceScopeAgent);
        assert(acq(ring[2].header) == kFenceScopeAgent);
        // Next publish window (next token after the BARRIER_AND): packet 0 is SYSTEM again.
        assert(d.enqueue_kernel(0, kernel, 64, 1, 1, 64, 1, 1, &arg, sizeof arg, true));
        assert(d.enqueue_kernel(0, kernel, 64, 1, 1, 64, 1, 1, &arg, sizeof arg, true));
        assert(aql_publish_packets(q));
        assert(acq(ring[3].header) == kFenceScopeSystem);
        assert(acq(ring[4].header) == kFenceScopeAgent);

        // Pre-baked header policy: force_packet0_system upgrades only packet 0 (even under strict verify fences).
        std::vector<AqlPrebakedDispatch> specs(4);
        for (auto& s : specs) { s.kernel = &kernel; s.grid_x = s.block_x = 1; s.barrier = 1; s.rank_local = 1; }
        const auto h_plain = prebaked_dispatch_headers(specs.data(), specs.size(), true, false, nullptr, false);
        const auto h_nc = prebaked_dispatch_headers(specs.data(), specs.size(), true, false, nullptr, true);
        assert(acq(h_plain[0]) == kFenceScopeAgent);
        assert(acq(h_nc[0]) == kFenceScopeSystem);
        for (size_t i = 1; i < specs.size(); ++i) assert(acq(h_nc[i]) == acq(h_plain[i]));

        // Full prebaked replay path under nc: first dispatch packet and the completion barrier carry SYSTEM.
        q.read_ptr = q.write_ptr = q.doorbell = nullptr;
        q.kernarg_host = nullptr;
        d.queues_.clear();
        d.devices_.clear();
        d.open_ = false;

        Device d2;
        d2.open_ = true;
        std::vector<AqlDispatchPacket> ring2(2048);
        for (auto& p : ring2) p.header = kPacketTypeInvalid;
        std::vector<uint8_t> ka2(2048 * 1024);
        std::vector<uint16_t> def2(ring2.size(), 0);
        uint64_t rd2 = 0, wr2 = 0, db2 = UINT64_MAX;
        AmdSignal sig2{};
        host_queue(d2, ring2, ka2, def2, rd2, wr2, db2, sig2);
        auto& qr = d2.queues_[0];
        qr.kernarg_vram = 2;
        uint8_t kp2 = 0;
        qr.kernarg_probe = &kp2;
        setenv("VJ_AQL_PREBAKED", "1", 1);
        uint32_t val = 9;
        for (auto& s : specs) { s.kernargs = &val; s.kernarg_bytes = sizeof val; }
        std::string why;
        assert(d2.submit_prebaked(0, specs, &why, false) == PrebakedStatus::Submitted);
        assert(d2.publish_prebaked(0));
        assert(acq(ring2[0].header) == kFenceScopeSystem);
        assert(acq(ring2[1].header) == kFenceScopeAgent);
        assert(ring2[specs.size()].header == prebaked_completion_header());
        qr.ring_buf.host_ptr = nullptr;
        qr.kernarg_host = nullptr;
        d2.queues_.clear();
        d2.devices_.clear();
        d2.open_ = false;
        unsetenv("VJ_AQL_PREBAKED");
    }

    static void verify_chunk_kernarg_ownership() {
        clear_env();
        setenv("VJ_AQL_PREBAKED", "1", 1);
        unsetenv("VJ_VERIFY_FAST_AQL");
        Device d;
        std::vector<AqlDispatchPacket> ring(2048);
        std::vector<uint8_t> slots(2048 * 1024);
        std::vector<uint16_t> deferred(ring.size());
        uint64_t read = 0, write = 0, bell = UINT64_MAX;
        AmdSignal sig{};
        host_queue(d, ring, slots, deferred, read, write, bell, sig);
        auto& q = d.queues_[0];
        const auto retire = [&] { sig.value = 0; read = write; q.kernarg_slot = 0; };
        LoadedKernel kernel{};
        kernel.kd_gpu_va = 0x123400;
        struct Args { uint64_t engram; uint32_t pos, epoch; } a{0x55667700, 44, 101};
        AqlPrebakedDispatch launch{};
        launch.kernel = &kernel;
        launch.grid_x = launch.block_x = 256;
        launch.grid_y = 6;
        launch.kernargs = &a;
        launch.kernarg_bytes = sizeof a;
        std::string why;
        bool reused = true;
        constexpr size_t counts[]{20, 298, 644, 801};
        for (size_t i = 0; i < 4; ++i) {
            assert(d.submit_verify_prebaked(0, std::vector<AqlPrebakedDispatch>(counts[i], launch),
                                            &why, &reused, i + 1) == PrebakedStatus::Submitted && !reused);
            retire();
        }
        const auto base = q.verify_prebaked_chunks[3].state.base_slot;
        assert(base == 2048 - (20 + 298 + 644 + 801));
        const size_t address = size_t(base) * 1024;
        assert(std::memcmp(slots.data() + address, &a, sizeof a) == 0);
        // A normal prebaked window (e.g. draft) is not constrained to the low
        // slots below the resident verify chunks. It really overwrites slot 285.
        Args other{0x11223300, 0, 0};
        AqlPrebakedDispatch draft = launch;
        draft.kernargs = &other;
        draft.grid_y = 1;
        assert(d.submit_prebaked(0, std::vector<AqlPrebakedDispatch>(300, draft), &why) == PrebakedStatus::Submitted);
        retire();
        assert(std::memcmp(slots.data() + address, &other, sizeof other) == 0);
        a.pos = 50;
        a.epoch = 107;
        const std::vector<AqlPrebakedDispatch> verify(counts[3], launch);
        const auto verify_window = [&](bool expect_reuse) {
            const size_t packet = q.next_write_idx % ring.size();
            assert(d.submit_verify_prebaked(0, verify, &why, &reused, 4) == PrebakedStatus::Submitted);
            const size_t off = ring[packet].kernarg_address - q.kernarg_va;
            // Old code patched position and epoch, but left draft's pointer and implicit grid_y untouched.
            assert(std::memcmp(slots.data() + off, &a, sizeof a) == 0);
            uint32_t grid_y = 0;
            std::memcpy(&grid_y, slots.data() + off + sizeof a + sizeof(uint32_t), sizeof grid_y);
            assert(grid_y == 6 && reused == expect_reuse);
            retire();
        };
        verify_window(false);
        a.pos = 56;
        ++a.epoch;
        verify_window(true);
        q.ring_buf.host_ptr = nullptr;
        q.kernarg_host = nullptr;
        d.queues_.clear();
        d.open_ = false;
        unsetenv("VJ_AQL_PREBAKED");
    }
};
}  // namespace vegajet::kfd

int main() {
    using T = vegajet::kfd::QueueStartupTest;
    T::fallback_ring_rejected();
    std::puts("ok   VJ_VRAM_AQL_RING fallback when KFD rejects the ring BO");
    T::fallback_no_hdp();
    std::puts("ok   HDP flush page fallback + VJ_VRAM_KERNARG_FLUSH=readback");
    T::vram_ring_and_nc_alloc();
    std::puts("ok   VRAM ring/kernarg allocation flags and shared HDP page");
    T::header_and_hdp_ordering();
    std::puts("ok   deferred header ordering and HDP flush sequencing");
    T::hdp_flush_sequence_trap();
    std::puts("ok   read-back probe trap: headers/HDP before probe, doorbell after");
    T::packet0_system_under_nc();
    std::puts("ok   packet-0 SYSTEM acquire under VJ_VRAM_KERNARG=2 (enqueue + prebaked)");
    T::verify_chunk_kernarg_ownership();
    std::puts("ok   ordinary prebake invalidates only overlapping verify kernargs");
    std::puts("PASS: test_kfd_vram_aql_ring_cpu");
    return 0;
}
