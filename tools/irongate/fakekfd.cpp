// Stand-in for the amdgpu compute driver (LD_PRELOAD). A program built on core/kfd_runtime.cpp runs unchanged on the CPU: device files,
// ioctls, queues and copies are imitated, no card is touched. Every launch goes to the parent (record.py) over FAKEKFD_FD and waits
// for the answer: the forecast time in microseconds, used as the time stamps of the launch.
// Build: g++ -O2 -shared -fPIC -o fakekfd.so fakekfd.cpp -ldl -lpthread
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <atomic>
#include <cerrno>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <linux/kfd_ioctl.h>
#include <mutex>
#include <pthread.h>
#include <string>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>
#include <vector>

namespace {
struct Bo { uint64_t va, size; int fd; uint8_t* host; uint32_t gpu, flags; bool live; uint64_t asked = 0; std::vector<std::pair<uint64_t, uint64_t>> used = {}; };   // used: parts the program asked for (vj_sim_range)
struct Queue { uint32_t type, gpu; uint64_t ring, bytes; volatile uint64_t *w, *r; uint64_t at; bool live; double clock_us; };
auto& bos = *new std::vector<Bo>;          // never destroyed: the server thread still runs while the program ends
auto& queues = *new std::vector<Queue>;
auto& mu = *new std::recursive_mutex;
auto& gpu_ids = *new std::vector<uint32_t>;
int door_fd = -1, talk = -1;
bool started = false;
bool is_dev[4096];
// Simulated time in ns: launches advance it by their forecast, a look at the clock by 30 ns, and it stands still while a launch is computed.
std::atomic<uint64_t> vt{0};
std::atomic<bool> busy{false};
uint64_t base_ns() { static const uint64_t b = [] { timespec t; syscall(SYS_clock_gettime, CLOCK_MONOTONIC_RAW, &t); return uint64_t(t.tv_sec) * 1000000000ull + t.tv_nsec; }(); return b; }
uint64_t vnow() { const uint64_t v = busy.load(std::memory_order_acquire) ? vt.load() : vt.fetch_add(30); return base_ns() + v; }
using open_t = int (*)(const char*, int, ...);
using ioctl_t = int (*)(int, unsigned long, ...);
using mmap_t = void* (*)(void*, size_t, int, int, int, off_t);
template <class T> T real(const char* n) { return reinterpret_cast<T>(dlsym(RTLD_NEXT, n)); }
[[noreturn]] void die(const char* w, uint64_t a = 0) { fprintf(stderr, "FAKEKFD stop: %s 0x%llx\n", w, (unsigned long long)a); _exit(97); }

uint8_t* host(uint64_t va, uint64_t n) {
    for (auto it = bos.rbegin(); it != bos.rend(); ++it)
        if (it->live && it->host && va >= it->va && va + n <= it->va + it->size) return it->host + (va - it->va);
    return nullptr;
}
// copies may cross neighbouring allocations
void move(uint64_t dst, uint64_t src, uint64_t n) {
    while (n) {
        uint64_t k = n; uint8_t *d, *s;
        while (!(d = host(dst, k)) || !(s = host(src, k))) { k /= 2; if (!k) die("copy outside memory", host(dst, 1) ? src : dst); }
        memmove(d, s, k); dst += k; src += k; n -= k;
    }
}
void say(const void* p, size_t n);
// Copies that leave the buffer the program asked for, but stay in live memory: a warning. Outside of live memory they stop the program (above).
void fits(uint64_t va, uint64_t n, bool write) {
    for (auto it = bos.rbegin(); it != bos.rend(); ++it) if (it->live && va >= it->va && va < it->va + it->size) {
        uint64_t at = va, end = std::min(va + n, it->va + it->size);
        if (it->used.empty()) { if (it->asked && end > it->va + it->asked) at = std::max(at, it->va + it->asked); else return; }
        else for (bool go = true; go && at < end;) { go = false; for (auto& u : it->used) if (at >= u.first && at < u.second) { at = u.second; go = true; } }
        if (at < end) { char m[80] = {'W'}; uint64_t v[3] = {at, end - at, write}; memcpy(m + 16, v, 24); say(m, 80); } return; }
}
// before memory is read or changed by anything but a kernel: the parent finishes the launches it has put off
void settle() { char m[80] = {'S'}; double x; say(m, 80); if (read(talk, &x, 8) != 8) die("listener gone"); }
void say(const void* p, size_t n) { if (write(talk, p, n) != (ssize_t)n) die("no listener"); }
void sdma(Queue& q) {
    uint64_t end = __atomic_load_n(q.w, __ATOMIC_ACQUIRE);
    auto* ring = (uint32_t*)host(q.ring, q.bytes);
    auto dw = [&](uint64_t k) { return ring[(q.at / 4 + k) % (q.bytes / 4)]; };
    auto u64 = [&](uint64_t k) { return uint64_t(dw(k)) | uint64_t(dw(k + 1)) << 32; };
    while (q.at < end) {
        const uint32_t h = dw(0), op = h & 255, sub = h >> 8 & 255; uint64_t n = 1;
        if (op == 0) n = 1 + (h >> 16 & 0x3fff);
        else if (op == 1 && sub == 0) { settle(); const uint64_t c = uint64_t(dw(1) & 0x3fffff) + 1; fits(u64(3), c, false); fits(u64(5), c, true); move(u64(5), u64(3), c); n = 7; }
        else if (op == 2 && sub == 0) { settle(); const uint32_t c = (dw(3) & 0xfffff) + 1; fits(u64(1), 4ull * c, true); for (uint32_t i = 0; i < c; ++i) { auto* p = host(u64(1) + 4 * i, 4); if (!p) die("write", u64(1)); *(uint32_t*)p = dw(4 + i); } n = 4 + c; }
        else if (op == 5) { auto* p = host(u64(1), 4); if (!p) die("fence", u64(1)); __atomic_store_n((uint32_t*)p, dw(3), __ATOMIC_RELEASE); n = 4; }
        else if (op == 6) n = 2;
        else if (op == 8) n = 6;
        else if (op == 10) n = 8;
        else if (op == 11) { settle(); const uint64_t b = (dw(4) & 0x3fffff) + 1; fits(u64(1), b, true); for (uint64_t i = 0; i + 3 < b + 3; i += 4) { auto* p = host(u64(1) + i, 4); if (!p) die("fill", u64(1)); *(uint32_t*)p = dw(3); } n = 5; }
        else if (op == 13) { auto* p = host(u64(1), 8); if (p) *(uint64_t*)p = 0; n = 3; }
        else if (op == 14) n = 3;
        else die("copy engine packet", h);
        q.at += 4 * n;
    }
    __atomic_store_n(q.r, q.at, __ATOMIC_RELEASE);
}
void aql(Queue& q, uint32_t id) {
    const uint64_t slots = q.bytes / 64;
    auto* ring = host(q.ring, q.bytes);
    if (!ring) die("queue ring", q.ring);
    while (q.at < __atomic_load_n(q.w, __ATOMIC_ACQUIRE)) {
        uint8_t* p = ring + (q.at % slots) * 64;
        const uint16_t head = __atomic_load_n((uint16_t*)p, __ATOMIC_ACQUIRE);
        const uint32_t type = head & 255;
        if (type == 1) return;                             // not written yet
        uint64_t sig; memcpy(&sig, p + 56, 8);
        double us = 0;
        if (type == 2) {
            struct { char k; uint8_t pad[3]; uint32_t gpu, queue, pad2; uint8_t pkt[64]; } m{};
            m.k = 'D'; m.gpu = q.gpu; m.queue = id; memcpy(m.pkt, p, 64);
            say(&m, sizeof m);
            // While the parent looks at the memory it may change it: small kernels are really executed there.
            if (read(talk, &us, 8) != 8) die("listener gone");
        } else if (type == 3 || type == 5) {               // barrier: wait for its signals
            for (int i = 0; i < 5; ++i) { uint64_t s; memcpy(&s, p + 8 + 8 * i, 8); if (!s) continue; auto* v = host(s + 8, 8); if (!v) die("signal", s); if (__atomic_load_n((int64_t*)v, __ATOMIC_ACQUIRE) != 0) return; }
        } else die("queue packet", head);
        const double a = std::max(q.clock_us, vt.load() / 1000.); q.clock_us = a + us;
        { uint64_t v = vt.load(); const uint64_t e = uint64_t(q.clock_us * 1000); while (v < e && !vt.compare_exchange_weak(v, e)) {} }
        if (sig) {
            auto* s = host(sig, 64); if (!s) die("signal", sig);
            const uint64_t t0 = base_ns() / 40 + uint64_t(a * 25), t1 = base_ns() / 40 + uint64_t(q.clock_us * 25);
            memcpy(s + 32, &t0, 8); memcpy(s + 40, &t1, 8);
            __atomic_fetch_sub((int64_t*)(s + 8), 1, __ATOMIC_ACQ_REL);
        }
        __atomic_store_n((uint16_t*)p, (uint16_t)1, __ATOMIC_RELEASE);
        ++q.at;
        __atomic_store_n(q.r, q.at, __ATOMIC_RELEASE);
    }
}
void* serve(void*) {
    for (;;) {
        { std::lock_guard<std::recursive_mutex> l(mu);
          for (uint32_t i = 0; i < queues.size(); ++i) { auto& q = queues[i]; if (q.live && *q.w > q.at) { busy = true; q.type == KFD_IOC_QUEUE_TYPE_COMPUTE_AQL ? aql(q, i) : sdma(q); busy = false; } } }
        { timespec t{0, 20000}; syscall(SYS_nanosleep, &t, nullptr); }
    }
}
void start() {
    if (started) return;
    started = true;
    const char* e = getenv("FAKEKFD_FD"); if (!e) die("FAKEKFD_FD not set");
    talk = atoi(e);
    door_fd = (int)syscall(SYS_memfd_create, "doorbell", 0); if (ftruncate(door_fd, 1 << 20)) die("doorbell");
    const char* base = "/sys/class/kfd/kfd/topology/nodes";
    if (DIR* d = opendir(base)) {
        std::vector<int> n; while (dirent* x = readdir(d)) if (x->d_name[0] != '.') n.push_back(atoi(x->d_name));
        closedir(d);
        for (int k : n) { std::string f = std::string(base) + "/" + std::to_string(k) + "/gpu_id"; if (FILE* p = fopen(f.c_str(), "r")) { unsigned v = 0; if (fscanf(p, "%u", &v) == 1 && v) gpu_ids.push_back(v); fclose(p); } }
    }
    queues.reserve(256); bos.reserve(1 << 16);
    pthread_t t; pthread_create(&t, nullptr, serve, nullptr); pthread_detach(t);
}
bool dev(const char* p) { return p && (!strcmp(p, "/dev/kfd") || !strncmp(p, "/dev/dri/renderD", 16)); }
int open_dev() {
    std::lock_guard<std::recursive_mutex> l(mu);
    start();
    const int fd = (int)syscall(SYS_memfd_create, "fakedev", 0);
    if (fd < 0 || fd >= 4096) die("open");
    is_dev[fd] = true; return fd;
}
int call(unsigned long req, void* arg) {
    std::lock_guard<std::recursive_mutex> l(mu);
    switch (_IOC_NR(req)) {
    case _IOC_NR(AMDKFD_IOC_GET_VERSION): { auto* a = (kfd_ioctl_get_version_args*)arg; a->major_version = 1; a->minor_version = 17; return 0; }
    case _IOC_NR(AMDKFD_IOC_GET_PROCESS_APERTURES_NEW): {
        auto* a = (kfd_ioctl_get_process_apertures_new_args*)arg;
        if (a->num_of_nodes == 0) { a->num_of_nodes = gpu_ids.size(); return 0; }
        auto* p = (kfd_process_device_apertures*)a->kfd_process_device_apertures_ptr;
        const uint32_t n = std::min<uint32_t>(a->num_of_nodes, gpu_ids.size());
        for (uint32_t i = 0; i < n; ++i) { p[i] = {}; p[i].lds_base = 1ull << 60; p[i].lds_limit = (1ull << 60) + 0xffffffff; p[i].scratch_base = 2ull << 60; p[i].scratch_limit = (2ull << 60) + 0xffffffff; p[i].gpuvm_base = 0x200000; p[i].gpuvm_limit = 0x7fffffffffffull; p[i].gpu_id = gpu_ids[i]; }
        a->num_of_nodes = n; return 0; }
    case _IOC_NR(AMDKFD_IOC_ALLOC_MEMORY_OF_GPU): {
        auto* a = (kfd_ioctl_alloc_memory_of_gpu_args*)arg;
        Bo b{a->va_addr, a->size, -1, nullptr, a->gpu_id, a->flags, true};
        if (a->flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) b.host = (uint8_t*)a->mmap_offset;
        else {
            b.fd = (int)syscall(SYS_memfd_create, "vram", 0);
            if (b.fd < 0 || ftruncate(b.fd, a->size)) { errno = ENOMEM; return -1; }
            b.host = (uint8_t*)real<mmap_t>("mmap")(nullptr, a->size, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_NORESERVE, b.fd, 0);
            if (b.host == MAP_FAILED) { errno = ENOMEM; return -1; }
            a->mmap_offset = uint64_t(bos.size() + 1) << 40;
        }
        a->handle = bos.size() + 1; bos.push_back(b);
        char m[160]; memset(m, 0, 80); m[0] = 'A';
        uint32_t v32[3] = {a->gpu_id, (uint32_t)b.fd, a->flags}; memcpy(m + 4, v32, 12);
        uint64_t v64[4] = {b.va, b.size, (uint64_t)b.host, a->handle}; memcpy(m + 16, v64, 32);
        say(m, 80); return 0; }
    case _IOC_NR(AMDKFD_IOC_FREE_MEMORY_OF_GPU): {
        auto* a = (kfd_ioctl_free_memory_of_gpu_args*)arg; const uint64_t k = a->handle - 1;
        if (k >= bos.size() || !bos[k].live) { errno = EINVAL; return -1; }
        auto& b = bos[k]; b.live = false; if (b.fd >= 0) { munmap(b.host, b.size); close(b.fd); }
        char m[80] = {'F'}; memcpy(m + 40, &a->handle, 8); say(m, 80); return 0; }
    case _IOC_NR(AMDKFD_IOC_MAP_MEMORY_TO_GPU): { auto* a = (kfd_ioctl_map_memory_to_gpu_args*)arg; a->n_success = a->n_devices; return 0; }
    case _IOC_NR(AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU): { auto* a = (kfd_ioctl_unmap_memory_from_gpu_args*)arg; a->n_success = a->n_devices; return 0; }
    case _IOC_NR(AMDKFD_IOC_CREATE_QUEUE): {
        auto* a = (kfd_ioctl_create_queue_args*)arg;
        auto* w = (volatile uint64_t*)host(a->write_pointer_address, 8); auto* r = (volatile uint64_t*)host(a->read_pointer_address, 8);
        if (!w) w = (volatile uint64_t*)a->write_pointer_address;
        if (!r) r = (volatile uint64_t*)a->read_pointer_address;
        queues.push_back({a->queue_type, a->gpu_id, a->ring_base_address, a->ring_size, w, r, *w, true, 0.});
        a->queue_id = queues.size(); a->doorbell_offset = (0x7full << 40) + 8 * queues.size(); return 0; }
    case _IOC_NR(AMDKFD_IOC_DESTROY_QUEUE): { auto* a = (kfd_ioctl_destroy_queue_args*)arg; if (a->queue_id && a->queue_id <= queues.size()) queues[a->queue_id - 1].live = false; return 0; }
    case _IOC_NR(AMDKFD_IOC_GET_CLOCK_COUNTERS): { auto* a = (kfd_ioctl_get_clock_counters_args*)arg; a->cpu_clock_counter = vnow(); a->gpu_clock_counter = a->cpu_clock_counter / 40; a->system_clock_counter = a->cpu_clock_counter; a->system_clock_freq = 1000000000; return 0; }
    case _IOC_NR(AMDKFD_IOC_AVAILABLE_MEMORY): { ((kfd_ioctl_get_available_memory_args*)arg)->available = 33ull << 30; return 0; }
    case _IOC_NR(AMDKFD_IOC_SMI_EVENTS): { ((kfd_ioctl_smi_events_args*)arg)->anon_fd = (int)syscall(SYS_memfd_create, "events", 0); return 0; }
    case _IOC_NR(AMDKFD_IOC_ACQUIRE_VM): case _IOC_NR(AMDKFD_IOC_SET_MEMORY_POLICY): case _IOC_NR(AMDKFD_IOC_UPDATE_QUEUE): return 0;
    default: fprintf(stderr, "FAKEKFD: ioctl %u not supported\n", (unsigned)_IOC_NR(req)); errno = ENOTTY; return -1;
    }
}
} // namespace

extern "C" {
// kfd_runtime.cpp calls this (found with dlsym) for every buffer it hands out, with the size before rounding up
void vj_sim_range(uint64_t va, uint64_t bytes) {
    std::lock_guard<std::recursive_mutex> l(mu); if (!started || !bytes) return;
    while (bytes) {                                                        // a buffer may span several allocations (arenas of 512 MB pieces)
        Bo* b = nullptr; for (auto it = bos.rbegin(); it != bos.rend() && !b; ++it) if (it->live && va >= it->va && va < it->va + it->size) b = &*it;
        if (!b) return; const uint64_t n = std::min(bytes, b->va + b->size - va);
        b->used.push_back({va, va + n}); char m[80] = {'N'}; uint64_t v[2] = {va, n}; memcpy(m + 16, v, 16); say(m, 80); va += n; bytes -= n; }
}
int open(const char* p, int fl, ...) { va_list v; va_start(v, fl); const int m = va_arg(v, int); va_end(v); return dev(p) ? open_dev() : real<open_t>("open")(p, fl, m); }
int open64(const char* p, int fl, ...) { va_list v; va_start(v, fl); const int m = va_arg(v, int); va_end(v); return dev(p) ? open_dev() : real<open_t>("open64")(p, fl, m); }
// The cards look empty: the program must not see what other jobs hold on the real ones.
static const char* zero_file() { const char* z = getenv("FAKEKFD_ZERO"); return z ? z : "/dev/null"; }
static bool used(const char* p) { return p && strstr(p, "mem_info_vram_used"); }
FILE* fopen(const char* p, const char* m) { static auto r = real<FILE* (*)(const char*, const char*)>("fopen"); return r(used(p) ? zero_file() : p, m); }
FILE* fopen64(const char* p, const char* m) { static auto r = real<FILE* (*)(const char*, const char*)>("fopen64"); return r(used(p) ? zero_file() : p, m); }
int access(const char* p, int m) { return dev(p) ? 0 : real<int (*)(const char*, int)>("access")(p, m); }
int ioctl(int fd, unsigned long req, ...) { va_list v; va_start(v, req); void* a = va_arg(v, void*); va_end(v); return fd >= 0 && fd < 4096 && is_dev[fd] ? call(req, a) : real<ioctl_t>("ioctl")(fd, req, a); }
void* mmap(void* at, size_t n, int prot, int fl, int fd, off_t off) {
    static auto r = real<mmap_t>("mmap");
    if (fd < 0 || fd >= 4096 || !is_dev[fd]) return r(at, n, prot, fl, fd, off);
    std::lock_guard<std::recursive_mutex> l(mu);
    const uint64_t tag = uint64_t(off) >> 40, in = uint64_t(off) & ((1ull << 40) - 1);
    if (tag == 0x7f && in < (1 << 20)) return r(at, n, prot, fl, door_fd, in);
    if (tag == 0 || tag > bos.size() || bos[tag - 1].fd < 0) { errno = EINVAL; return MAP_FAILED; }
    { char m[80] = {'V'}; memcpy(m + 40, &tag, 8); say(m, 80); }          // the program itself can read and write this memory from now on
    return r(at, n, prot, fl, bos[tag - 1].fd, in);
}
void* mmap64(void* at, size_t n, int prot, int fl, int fd, off_t off) { return mmap(at, n, prot, fl, fd, off); }
int clock_gettime(clockid_t c, timespec* t) {
    if (!started || (c != CLOCK_MONOTONIC && c != CLOCK_MONOTONIC_RAW && c != CLOCK_REALTIME && c != CLOCK_BOOTTIME)) return (int)syscall(SYS_clock_gettime, c, t);
    const uint64_t v = vnow(); t->tv_sec = v / 1000000000ull; t->tv_nsec = v % 1000000000ull; return 0;
}
static int nap(uint64_t ns) { vt += ns; timespec t{0, 1000}; syscall(SYS_nanosleep, &t, nullptr); return 0; }
int nanosleep(const timespec* t, timespec*) { return nap(uint64_t(t->tv_sec) * 1000000000ull + t->tv_nsec); }
int clock_nanosleep(clockid_t, int fl, const timespec* t, timespec*) { const uint64_t ns = uint64_t(t->tv_sec) * 1000000000ull + t->tv_nsec, n = base_ns() + vt; return nap(fl & TIMER_ABSTIME ? (ns > n ? ns - n : 0) : ns); }
int usleep(useconds_t us) { return nap(uint64_t(us) * 1000); }
int close(int fd) { if (fd >= 0 && fd < 4096) is_dev[fd] = false; return (int)syscall(SYS_close, fd); }
}
#include "fakehip.inc"
