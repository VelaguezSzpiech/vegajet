// SPDX-License-Identifier: AGPL-3.0-only
// Minimal HSA device layer for the Mistral 5 Nano engine: VRAM visible to every GPU (peer writes over BAR0),
// one AQL queue per rank that receives a whole token (or more) and one doorbell, and optional per-kernel timing.
#pragma once
#include <hsa/hsa.h>
#include <hsa/hsa_ext_amd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <chrono>
#include <map>
#include <string>
#include <thread>
#include <vector>

#include <immintrin.h>
#ifdef M5N_TAGS
#include "core/ds41_tag_mri.hpp"
#endif

// Common HSA run layer of the Qwen4 and Nano engines (merge of both copies of tools/m5n/m5n_hsa.hpp).
// M5N_TAGS and M5N_COW work as before (Nano only).
namespace vjhsa {

// later - earlier, in ticks. As doubles: a launch can end before the one in front of it, and unsigned that would wrap to a huge time.
inline double tick_diff(uint64_t later, uint64_t earlier) { return double(later) - double(earlier); }

// Gives the cards back before the process ends (System::release). Without it their memory goes when the kernel cleans up after
// the process, which can be seconds later. Only the thread that owns the cards may call it: another one could free memory
// that the owner is still copying to.
inline void (*release_cards)() = nullptr;
inline std::thread::id cards_owner;
[[noreturn]] inline void quit(int code) {
    if (auto* f = release_cards; f && std::this_thread::get_id() == cards_owner) release_cards = nullptr, f();
    std::exit(code);
}
[[noreturn]] inline void die(const std::string& m) {
    std::fprintf(stderr, "vegajet: %s\n", m.c_str());
    quit(1);
}
inline void check(hsa_status_t s, const char* what) {
    if (s == HSA_STATUS_SUCCESS || s == HSA_STATUS_INFO_BREAK) return;
    const char* m = "?";
    hsa_status_string(s, &m);
    die(std::string(what) + ": " + m);
}

struct Queue;
struct System {
    std::vector<Queue*> queues;
    std::vector<void*> blocks;  // every pool allocation, for release()
#ifdef M5N_COW
    std::vector<std::pair<void*,size_t>> reservations, mappings;
    std::vector<hsa_amd_vmem_alloc_handle_t> handles;
#endif
    bool live = false;
    bool release(double seconds = 2);
    std::vector<hsa_agent_t> gpus, all;
    hsa_agent_t cpu{};
    hsa_amd_memory_pool_t host{};
    std::vector<hsa_amd_memory_pool_t> vram;
    void* staging = nullptr;
    static constexpr size_t kStaging = 64u << 20;
    double tick_ns = 1.0;

    // Host memory the GPUs use must be driver-owned (GTT), not ordinary process pages: when the kernel moves or reclaims
    // process pages it preempts our queues, and a queue whose waves wait for another card cannot be preempted
    // ("Queue preemption failed", GPU hang; seen twice while large files filled the page cache).
    static void require_pinned(const void* p, const char* what) {
        std::ifstream maps("/proc/self/maps");
        for (std::string l; std::getline(maps, l);) {
            unsigned long long a = 0, b = 0;
            if (std::sscanf(l.c_str(), "%llx-%llx", &a, &b) != 2) continue;
            const auto v = reinterpret_cast<unsigned long long>(p);
            if (v < a || v >= b) continue;
            if (l.find("/dev/dri/") != std::string::npos || l.find("/dev/kfd") != std::string::npos) return;
            die(std::string(what) + " is pageable host memory (" + l + ")");
        }
        die(std::string(what) + ": mapping not found");
    }

    void init() {
        setenv("HSA_USERPTR_FOR_PAGED_MEM", "0", 1);
        check(hsa_init(), "hsa_init");
        live = true;
        check(hsa_iterate_agents(
                  [](hsa_agent_t a, void* d) {
                      auto* s = static_cast<System*>(d);
                      hsa_device_type_t t;
                      hsa_agent_get_info(a, HSA_AGENT_INFO_DEVICE, &t);
                      if (t == HSA_DEVICE_TYPE_GPU) s->gpus.push_back(a);
                      else if (t == HSA_DEVICE_TYPE_CPU && !s->cpu.handle) s->cpu = a;
                      return HSA_STATUS_SUCCESS;
                  },
                  this),
              "agents");
        if (gpus.empty()) die("no GPU agent (run under gpuq)");
        all = gpus;
        all.push_back(cpu);
        host = pool(cpu, HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_KERNARG_INIT);
        for (auto g : gpus) vram.push_back(pool(g, HSA_AMD_MEMORY_POOL_GLOBAL_FLAG_COARSE_GRAINED));
        staging = host_alloc(kStaging);
        require_pinned(staging, "host pool");
        uint64_t hz = 0;
        hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &hz);
        tick_ns = 1e9 / double(hz);
    }
    // Generic PCIe upstream min link width discovery via HSA BDFID + sysfs (no hardcoded addresses).
    uint32_t pcie_min_width(uint32_t dev) const {
        uint32_t bdf = 0;
        if (dev >= gpus.size()) return 16u;
        if (hsa_agent_get_info(gpus[dev], static_cast<hsa_agent_info_t>(HSA_AMD_AGENT_INFO_BDFID), &bdf) != HSA_STATUS_SUCCESS)
            return 16u;
        char path[128];
        std::snprintf(path, sizeof path, "/sys/bus/pci/devices/0000:%02x:%02x.%u", (bdf >> 8) & 0xffu, (bdf >> 3) & 0x1fu,
                      bdf & 0x7u);
        std::error_code ec;
        auto cur = std::filesystem::canonical(path, ec);
        if (ec) return 16u;
        uint32_t best = 16u;
        while (!cur.empty() && cur.string().rfind("/sys/devices/pci", 0) == 0) {
            std::ifstream f(cur / "current_link_width");
            uint32_t w = 0;
            if (f >> w && w > 0 && w < best) best = w;
            auto parent = cur.parent_path();
            if (parent == cur) break;
            cur = parent;
        }
        return best;
    }
    static hsa_amd_memory_pool_t pool(hsa_agent_t a, uint32_t want) {
        struct Q { uint32_t want; hsa_amd_memory_pool_t out; bool found; } q{want, {}, false};
        hsa_amd_agent_iterate_memory_pools(
            a,
            [](hsa_amd_memory_pool_t p, void* d) {
                auto* q = static_cast<Q*>(d);
                hsa_amd_segment_t seg;
                hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_SEGMENT, &seg);
                if (seg != HSA_AMD_SEGMENT_GLOBAL) return HSA_STATUS_SUCCESS;
                uint32_t flags = 0;
                hsa_amd_memory_pool_get_info(p, HSA_AMD_MEMORY_POOL_INFO_GLOBAL_FLAGS, &flags);
                if ((flags & q->want) && !q->found) { q->out = p; q->found = true; }
                return HSA_STATUS_SUCCESS;
            },
            &q);
        if (!q.found) die("memory pool not found");
        return q.out;
    }
    void* alloc_in(hsa_amd_memory_pool_t p, size_t n, uint32_t flags = 0) {
        void* out = nullptr;
        check(hsa_amd_memory_pool_allocate(p, (std::max<size_t>(n, 4) + 3) & ~size_t(3), flags, &out), "allocate");
        blocks.push_back(out);
        check(hsa_amd_agents_allow_access(uint32_t(all.size()), all.data(), nullptr, out), "allow_access");
        return out;
    }
    void* host_alloc(size_t n) {
        void* p = alloc_in(host, n);
        std::memset(p, 0, n);
        return p;
    }
    void copy(void* dst, const void* src, size_t n) { check(hsa_memory_copy(dst, src, n), "copy"); }
    void to_device(void* dst, const void* src, size_t n) {
        for (size_t at = 0; at < n; at += kStaging) {
            const size_t k = std::min(kStaging, n - at);
            std::memcpy(staging, static_cast<const char*>(src) + at, k);
            copy(static_cast<char*>(dst) + at, staging, k);
        }
    }
    void from_device(void* dst, const void* src, size_t n) {
        for (size_t at = 0; at < n; at += kStaging) {
            const size_t k = std::min(kStaging, n - at);
            copy(staging, static_cast<const char*>(src) + at, k);
            std::memcpy(static_cast<char*>(dst) + at, staging, k);
        }
    }
};

struct Kernel {
    uint64_t object = 0;
    uint32_t kernarg = 0, group = 0, priv = 0;
    std::string name;
};

struct Queue {
    System* sys = nullptr;
    uint32_t dev = 0;
    hsa_queue_t* q = nullptr;
    // Two kernarg banks: one token can be recorded while the previous one runs. Bank = VRAM mapped uncached (command
    // processor and shaders never read arguments over PCIe) or host memory (--host-kernarg).
    uint8_t *kernarg[2] = {}, *host_ka[2] = {};
    uint32_t bank = 0;
    bool vram_kernarg = true;
    volatile uint32_t* hdp_flush = nullptr;
    bool code_checked = false;
    size_t ka_used = 0, host_used = 0, bytes = 0;
    static constexpr size_t kKernarg = 8u << 20;
    static constexpr size_t kHostKa = 64u << 10;
    static constexpr uint32_t kRing = 16384;
    uint64_t next = 0, published = 0;
    hsa_signal_t done{};
#ifdef M5N_TAGS
    Kernel stamp;
    uint64_t* ticks=nullptr;
    bool tag=false;
    uint64_t weights=0;
    std::vector<std::string> labels;
    std::map<std::string,uint64_t> totals;
    void mark(){
        struct KA {uint64_t* dst; uint32_t idx;};
        if(labels.size()>=2048)die("MRI overflow");
        dispatch(stamp,KA{ticks,uint32_t(labels.size())},true,1,1,1,1);
    }
    void read_tags(){
        tag=false;
        uint64_t buf[2048];
        sys->from_device(buf,ticks,8*(labels.size()+1));
        auto agg=vegajet::ds41tagmri::aggregate_stamps(buf,labels.data(),labels.size());
        if(agg.total_ticks!=agg.sum_delta_ticks)die("nonmonotone MRI");
        for(auto& g:agg.groups)totals[g.name]+=g.ticks;
        labels.clear();
    }
#endif
    bool profile = false;
    struct Timed { const Kernel* k; hsa_signal_t s; bool barrier; uint32_t wgs; int layer; const char* stage; };
    // Where the recorder is (only read with --profile): every launch adds its busy time, without overlap, to its layer, stage and kernel.
    int at_layer = -1;
    const char* at_stage = "";
    void at(int layer, const char* stage) { at_layer = layer, at_stage = stage; }
    struct Detail { uint64_t n = 0; double us = 0; uint32_t order = 0; };
    bool detail_on = false;
    std::map<std::string, Detail> detail;  // "layer stage kernel/groups"
    std::vector<Timed> timed;
    bool fence_all = false;  // --fence-all: agent fences on every packet (serialises the kernels of a stage)
    // Critical path (--profile): a stage is a barrier packet and the packets that run beside it. Its time counts for the
    // kernel that finished last; idle is the time from that end to the first start of the next stage.
    std::map<std::string, std::pair<uint32_t, double>> path;
    double idle_us = 0, span_us = 0;
    uint32_t stages = 0;
    std::vector<hsa_signal_t> free_signals;
    std::map<std::string, std::pair<uint64_t, double>> times;  // name -> (launches, microseconds)

    void create(System& s, uint32_t device) {
        sys = &s;
        if (device >= s.gpus.size()) die("--devices: no such GPU");
        dev = device;
        check(hsa_queue_create(s.gpus[dev], kRing, HSA_QUEUE_TYPE_SINGLE, nullptr, nullptr, UINT32_MAX, UINT32_MAX, &q),
              "queue_create");
        s.queues.push_back(this);
        next=published=hsa_queue_load_write_index_relaxed(q);
        System::require_pinned(q->base_address, "AQL ring");
        check(hsa_amd_profiling_set_profiler_enabled(q, 1), "profiling");
        check(hsa_signal_create(1, 0, nullptr, &done), "signal");
        hsa_amd_hdp_flush_t hdp{};
        hsa_agent_get_info(s.gpus[dev], hsa_agent_info_t(HSA_AMD_AGENT_INFO_HDP_FLUSH), &hdp);
        hdp_flush = hdp.HDP_MEM_FLUSH_CNTL;
        if (!hdp_flush) vram_kernarg = false;  // without it CPU writes to VRAM have no ordering guarantee
        for (int b = 0; b < 2; ++b) {
            kernarg[b] = static_cast<uint8_t*>(vram_kernarg ? alloc_uncached(kKernarg) : s.host_alloc(kKernarg));
            host_ka[b] = static_cast<uint8_t*>(s.host_alloc(kHostKa));
        }
    }
    // VRAM that the CPU or another card writes while this card reads it: must bypass the local L2 (MTYPE_UC).
    void* alloc_uncached(size_t n) {
        void* p = sys->alloc_in(sys->vram[dev], n, HSA_AMD_MEMORY_POOL_UNCACHED_FLAG);
        check(hsa_amd_memory_fill(p, 0, (std::max<size_t>(n, 4) + 3) / 4), "fill");
        bytes += n;
        return p;
    }
#ifdef M5N_COW
    // Each lane sees contiguous rows. Map the archive once per rank, with
    // an independent writable page range after its last 1024-token page.
    uint8_t* archive(size_t row, size_t count) {
        const size_t page=249856*row, stride=250880*row;
        void* va=nullptr;
        check(hsa_amd_vmem_address_reserve(&va,count*stride,0,0),"reserve archive");
        sys->reservations.emplace_back(va,count*stride);
        const auto make=[&](size_t n) {
            hsa_amd_vmem_alloc_handle_t h{};
            check(hsa_amd_vmem_handle_create(sys->vram[dev],n,MEMORY_TYPE_NONE,0,&h),"archive allocation");
            sys->handles.push_back(h);
            bytes+=n;
            return h;
        };
        auto root=make(page);
        const hsa_amd_memory_access_desc_t access{HSA_ACCESS_PERMISSION_RW,sys->gpus[dev]};
        const auto map=[&](void* addr,size_t n,hsa_amd_vmem_alloc_handle_t h){
            check(hsa_amd_vmem_map(addr,n,0,h,0),"archive map");
            sys->mappings.emplace_back(addr,n);
            check(hsa_amd_vmem_set_access(addr,n,&access,1),"archive access");
        };
        for(size_t l=0;l<count;++l) {
            auto* p=static_cast<uint8_t*>(va)+l*stride;
            map(p,page,root);
            map(p+page,stride-page,make(stride-page));
        }
        return static_cast<uint8_t*>(va);
    }
#endif
    void* alloc(size_t n) {
        void* p = sys->alloc_in(sys->vram[dev], n);
        check(hsa_amd_memory_fill(p, 0, (std::max<size_t>(n, 4) + 3) / 4), "fill");
        bytes += n;
        return p;
    }
    Kernel load(const std::string& path, const std::string& name, std::map<std::string, hsa_executable_t>& cache) {
        if (!cache.count(path)) {
            std::ifstream f(path, std::ios::binary);
            static std::vector<std::vector<char>> images;  // must outlive the executables
            images.emplace_back((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
            if (images.back().empty()) die("cannot read " + path);
            hsa_code_object_reader_t r;
            hsa_executable_t e;
            check(hsa_code_object_reader_create_from_memory(images.back().data(), images.back().size(), &r), "reader");
            check(hsa_executable_create_alt(HSA_PROFILE_FULL, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT, nullptr, &e), "exe");
            check(hsa_executable_load_agent_code_object(e, sys->gpus[dev], r, nullptr, nullptr), path.c_str());
            check(hsa_executable_freeze(e, nullptr), "freeze");
            cache[path] = e;
        }
        hsa_executable_symbol_t sym;
        check(hsa_executable_get_symbol_by_name(cache[path], (name + ".kd").c_str(), &sys->gpus[dev], &sym), name.c_str());
        Kernel k;
        k.name = name;
        hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &k.object);
        // Kernel code must sit in this card's memory: from host memory every instruction-cache miss crosses PCIe.
        if (!code_checked) {
            code_checked = true;
            hsa_amd_pointer_info_t pi{};
            pi.size = sizeof(pi);
            const hsa_status_t st = hsa_amd_pointer_info(reinterpret_cast<void*>(k.object), &pi, nullptr, nullptr, nullptr);
            const bool known = st == HSA_STATUS_SUCCESS && pi.type != HSA_EXT_POINTER_TYPE_UNKNOWN;
            std::fprintf(stderr, "device %d kernel code: %s\n", int(dev),
                         !known ? "location unknown" : pi.agentOwner.handle == sys->gpus[dev].handle ? "this card's memory" : "NOT in this card's memory");
        }
        hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_KERNARG_SEGMENT_SIZE, &k.kernarg);
        hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_GROUP_SEGMENT_SIZE, &k.group);
        hsa_executable_symbol_get_info(sym, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_PRIVATE_SEGMENT_SIZE, &k.priv);
        if (k.priv) die(name + " needs scratch memory");
        return k;
    }

    uint8_t* slot(uint64_t index) { return static_cast<uint8_t*>(q->base_address) + (index % kRing) * 64; }
    void reserve() {
        if (next - hsa_queue_load_read_index_relaxed(q) >= kRing - 2) die("AQL ring full");
    }
    static void publish(void* packet, uint16_t type, bool barrier, int acquire, int release, uint16_t setup) {
        const uint16_t h = uint16_t((type << HSA_PACKET_HEADER_TYPE) | (uint16_t(barrier) << HSA_PACKET_HEADER_BARRIER) |
                                    (acquire << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                                    (release << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE));
        __atomic_store_n(static_cast<uint32_t*>(packet), uint32_t(h) | (uint32_t(setup) << 16), __ATOMIC_RELEASE);
    }
    // gx/gy/gz are workgroups; barrier = wait for every earlier packet of this queue.
    // host_args keeps the arguments in host memory and returns them, so the caller can patch them until submit().
    template <class A>
    A* dispatch(const Kernel& k, const A& args, bool barrier, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1,
                  uint32_t block = 256, uint32_t lds = 0, bool system_scope = false, bool host_args = false) {
#ifdef M5N_TAGS
        if(tag && &k!=&stamp && (barrier || labels.empty())){mark();labels.push_back(k.name);}
#endif
        reserve();
        const size_t size = (std::max<size_t>(k.kernarg, sizeof(A)) + 63) & ~size_t(63);
        size_t& used = host_args ? host_used : ka_used;
        if (used + size > (host_args ? kHostKa : kKernarg)) die("kernarg arena full");
        uint8_t* dst = (host_args ? host_ka : kernarg)[bank] + used;
        used += size;
        alignas(64) uint8_t ka[1024];  // composed here: write-combined VRAM gets one sequential copy, never a read
        if (size > sizeof ka) die("kernarg segment too large");
        std::memset(ka, 0, size);
        std::memcpy(ka, &args, sizeof(A));
        const size_t h = (sizeof(A) + 7) & ~size_t(7);  // code object v5 implicit arguments
        if (h + 66 <= k.kernarg) {
            const uint32_t count[3] = {gx, gy, gz};
            const uint16_t group[3] = {uint16_t(block), 1, 1}, dims = 3;
            std::memcpy(ka + h, count, 12);
            std::memcpy(ka + h + 12, group, 6);
            std::memcpy(ka + h + 64, &dims, 2);
        }
        std::memcpy(dst, ka, size);
        auto* p = reinterpret_cast<hsa_kernel_dispatch_packet_t*>(slot(next));
        p->workgroup_size_x = uint16_t(block);
        p->workgroup_size_y = p->workgroup_size_z = 1;
        p->reserved0 = 0;
        p->grid_size_x = gx * block;
        p->grid_size_y = gy;
        p->grid_size_z = gz;
        p->private_segment_size = 0;
        p->group_segment_size = k.group + lds;
        p->kernel_object = k.object;
        p->kernarg_address = dst;
        p->reserved2 = 0;
        p->completion_signal.handle = 0;
        if (profile) {
            hsa_signal_t s;
            if (free_signals.empty()) check(hsa_signal_create(1, 0, nullptr, &s), "signal");
            else { s = free_signals.back(); free_signals.pop_back(); hsa_signal_store_relaxed(s, 1); }
            p->completion_signal = s;
            timed.push_back({&k, s, barrier, gx * gy * gz, at_layer, at_stage});
        }
        const int scope = system_scope ? HSA_FENCE_SCOPE_SYSTEM : HSA_FENCE_SCOPE_AGENT;
        // A fence on every packet makes the command processor run packets one after another even without the barrier
        // bit. Only the first packet of a stage needs an acquire (it follows the barrier, so it covers its siblings);
        // stores already reach the local L2, so nothing needs a release before the closing barrier packet.
        const int acquire = published == next ? HSA_FENCE_SCOPE_SYSTEM : (barrier || fence_all) ? scope : HSA_FENCE_SCOPE_NONE;
        const int release = system_scope || fence_all ? scope : HSA_FENCE_SCOPE_NONE;
        publish(p, HSA_PACKET_TYPE_KERNEL_DISPATCH, barrier, acquire, release, 3);
        ++next;
        return reinterpret_cast<A*>(dst);
    }
    // Makes the CPU's kernarg writes visible in VRAM: drain write combining, flush the HDP, read back.
    void sync_kernargs() {
        if (!vram_kernarg || !ka_used) return;
        _mm_sfence();
        *hdp_flush = 1;
        _mm_mfence();
        (void)*reinterpret_cast<volatile uint32_t*>(kernarg[bank] + ka_used - 4);
    }
    // Drops everything recorded since the last submit().
    void discard() {
        if (!timed.empty()) die("discard: not with --profile");
        next = published;
        ka_used = host_used = 0;
    }
    // Ends the submission with a barrier packet and rings the doorbell once.
    void submit() {
#ifdef M5N_TAGS
        if(tag)mark();
#endif
        reserve();
        sync_kernargs();
        hsa_signal_store_relaxed(done, 1);
        auto* p = reinterpret_cast<hsa_barrier_and_packet_t*>(slot(next));
        std::memset(reinterpret_cast<uint8_t*>(p) + 4, 0, 60);
        p->completion_signal = done;
        publish(p, HSA_PACKET_TYPE_BARRIER_AND, true, HSA_FENCE_SCOPE_SYSTEM, HSA_FENCE_SCOPE_SYSTEM, 0);
        ++next;
        published = next;
        hsa_queue_store_write_index_screlease(q, next);
        hsa_signal_store_screlease(q->doorbell_signal, hsa_signal_value_t(next - 1));
        bank ^= 1;
        ka_used = host_used = 0;
    }
    void set_profile(bool on) {  // while idle; starts new totals
        if (on != profile) check(hsa_amd_profiling_set_profiler_enabled(q, on), "profiling");
        profile = on;
        times.clear(), path.clear();
        span_us = idle_us = 0;
        stages = 0;
    }
    bool finished(double seconds) {  // the timeout is only a hint to HSA, so measure it here
        const auto until = std::chrono::steady_clock::now() + std::chrono::duration<double>(seconds);
        do {
            if (hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 1000000000ull, HSA_WAIT_STATE_ACTIVE) < 1) return true;
        } while (std::chrono::steady_clock::now() < until);
        return false;
    }
    void wait() {
        if (!finished(10)) die("queue timed out");
        uint64_t s0 = 0, e0 = 0, prev_end = 0;
        const Kernel* last = nullptr;
        uint32_t last_wgs = 0;
        const double us = sys->tick_ns * 1e-3;
        const auto close = [&] {
            if (!last) return;
            auto& e = path[last->name + "/" + std::to_string(last_wgs)];
            ++e.first, ++stages;
            e.second += tick_diff(e0, s0) * us;
            if (prev_end) idle_us += (double(s0) - double(prev_end)) * us, span_us += tick_diff(e0, prev_end) * us;
            else span_us += tick_diff(e0, s0) * us;
            prev_end = e0;
        };
        uint64_t busy = 0;
        uint32_t order = 0;
        for (auto& [k, s, barrier, wgs, layer, stage] : timed) {
            hsa_amd_profiling_dispatch_time_t t{};
            check(hsa_amd_profiling_get_dispatch_time(sys->gpus[dev], s, &t), "dispatch time");
            if (barrier || !last) close(), s0 = t.start, e0 = t.end, last = k, last_wgs = wgs;
            s0 = std::min(s0, t.start);
            if (t.end > e0) e0 = t.end, last = k, last_wgs = wgs;
            auto& e = times[k->name + "/" + std::to_string(wgs)];
            ++e.first;
            e.second += tick_diff(t.end, t.start) * sys->tick_ns * 1e-3;
            if (detail_on) {
                auto& d = detail[std::to_string(layer) + " " + stage + " " + k->name + "/" + std::to_string(wgs)];
                if (!d.n++) d.order = order;
                const uint64_t from = std::max(busy, uint64_t(t.start));
                if (t.end > from) d.us += double(t.end - from) * us;
                busy = std::max(busy, uint64_t(t.end)), ++order;
            }
            free_signals.push_back(s);
        }
        close();
        timed.clear();
    }
};

// Queues first, then memory. If a queue does not run empty in time nothing is freed: a kernel could still use the memory, so
// the driver has to clean up after the process. No check() here, since die() comes this way.
inline bool System::release(double seconds) {
    if (!live) return true;
    live = false;
    const auto t0 = std::chrono::steady_clock::now();
    const auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    for (Queue* q : queues)
        while (q->published && hsa_signal_load_scacquire(q->done) >= 1) {
            if (since() > seconds) {
                std::fprintf(stderr, "cards not released: device %u still has work\n", q->dev);
                return false;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(200));
        }
    size_t bad = 0;
    for (Queue* q : queues) bad += hsa_queue_destroy(q->q) != HSA_STATUS_SUCCESS;
    if (bad) {
        std::fprintf(stderr, "cards not released: %zu queues were not destroyed\n", bad);
        return false;
    }
#ifdef M5N_COW
    for(auto [va,n]:mappings) bad+=hsa_amd_vmem_unmap(va,n)!=HSA_STATUS_SUCCESS;
    for(auto h:handles) bad+=hsa_amd_vmem_handle_release(h)!=HSA_STATUS_SUCCESS;
    for(auto [va,n]:reservations) bad+=hsa_amd_vmem_address_free(va,n)!=HSA_STATUS_SUCCESS;
#endif
    for (void* p : blocks) bad += hsa_amd_memory_pool_free(p) != HSA_STATUS_SUCCESS;
    bad += hsa_shut_down() != HSA_STATUS_SUCCESS;
    std::fprintf(stderr, "cards released in %.0f ms: %zu queues, %zu blocks, %zu errors\n", since() * 1e3, queues.size(), blocks.size(), bad);
    return !bad;
}

}  // namespace vjhsa
