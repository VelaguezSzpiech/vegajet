// SPDX-License-Identifier: AGPL-3.0-only
#include "core/kfd_device.hpp"
#include "core/kfd_swap_guard.hpp"
#include "core/kfd_aql.hpp"
#include "core/kfd_queue_memory.hpp"
#include "core/gpu_select.hpp"
#include "core/hsaco_gate.hpp"
#include "core/prefill_toggles.hpp"
#include "core/sdma_packets.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>

#include "core/host_preflight.hpp"

#ifndef VEGAJET_CPU_ONLY
#include <dirent.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <linux/kfd_ioctl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <csignal>

namespace {
// SIGINT drain: a supervisor's soft stop must not kill the process while waves are resident, because KFD then
// preempts the live queues (CWSR save through the trap handler). The handler only sets a flag; the next batch
// submit with every queue idle exits with 130. serve installs its own SIGINT handler after init, so this covers bench.
volatile std::sig_atomic_t g_vj_drain_requested = 0;
void vj_drain_on_sigint(int) { g_vj_drain_requested = 1; }
} // namespace
#endif

namespace vegajet::kfd {

namespace {

uint64_t align_up(uint64_t v, uint64_t a) {
    return (v + a - 1ULL) & ~(a - 1ULL);
}

bool read_u64_file(const std::string& path, uint64_t& out) {
    std::ifstream ifs(path);
    if (!ifs.is_open()) return false;
    ifs >> out;
    return !ifs.fail();
}

} // namespace

namespace {

// First aligned start >= cursor whose [start, start + bytes) avoids every quarantined range, if it ends <= limit.
bool arena_fit(const KfdArena& a, uint64_t cursor, uint64_t limit, uint64_t bytes, uint64_t align, uint64_t& start) {
    if (bytes > limit) return false;
    start = align_up(cursor, align);
    for (bool moved = true; moved;) {
        moved = false;
        for (const auto& q : a.quarantine)
            if (start < q.second && start + bytes > q.first) { start = align_up(q.second, align); moved = true; }
    }
    return start <= limit - bytes;
}

} // namespace

std::vector<uint64_t> arena_chunk_sizes(uint64_t arena_bytes, uint64_t chunk_bytes) {
    std::vector<uint64_t> out;
    if (chunk_bytes == 0) return out;
    for (uint64_t off = 0; off < arena_bytes; off += chunk_bytes) out.push_back(std::min(chunk_bytes, arena_bytes - off));
    return out;
}

uint64_t va_cluster_hot_bytes(const char* cluster_env, const char* hot_mib_env) {
    if (!cluster_env || std::strcmp(cluster_env, "1") != 0) return 0;
    uint64_t mib = kDefaultHotChunks * (kArenaChunkBytes >> 20);
    if (hot_mib_env && hot_mib_env[0]) {
        char* end = nullptr;
        const unsigned long long v = std::strtoull(hot_mib_env, &end, 10);
        if (end && *end == '\0' && v > 0 && v <= (1ull << 20)) mib = v;  // bounded: <= 1 TiB, cannot wrap
    }
    return mib << 20;
}

uint64_t KfdArena::alloc(uint64_t bytes, uint64_t align) { return alloc(bytes, align, default_tier); }

uint64_t KfdArena::alloc(uint64_t bytes, uint64_t align, Tier tier) {
    uint64_t start = 0;
    if (hot_limit == 0) {  // untiered: the original single bump allocator
        if (!arena_fit(*this, offset, slab.size, bytes, align, start)) return 0;
        offset = start + bytes;
        return slab.va + start;
    }
    const auto try_hot = [&]() {
        if (!arena_fit(*this, hot_offset, hot_limit, bytes, align, start)) return false;
        hot_offset = start + bytes;
        return true;
    };
    const auto try_cold = [&]() {
        if (!arena_fit(*this, offset, slab.size, bytes, align, start)) return false;
        offset = start + bytes;
        return true;
    };
    if (tier == Tier::HOT) {
        if (try_hot()) return slab.va + start;
        if (try_cold()) { hot_spill_bytes += bytes; return slab.va + start; }
    } else {
        if (try_cold()) return slab.va + start;
        if (try_hot()) { cold_spill_bytes += bytes; return slab.va + start; }
    }
    return 0;
}

bool KfdArena::enable_tiers(uint64_t hot_bytes, uint64_t chunk_bytes) {
    if (hot_limit != 0 || offset != 0 || hot_offset != 0 || hot_bytes == 0 || chunk_bytes == 0) return false;
    if (hot_bytes > slab.size) return false;
    const uint64_t hot = ((hot_bytes + chunk_bytes - 1) / chunk_bytes) * chunk_bytes;
    if (hot >= slab.size) return false;  // keep at least part of a chunk for the COLD tier
    hot_limit = hot;
    offset = hot;
    default_tier = Tier::HOT;
    return true;
}

std::string resolve_hsaco_dir(const std::string& cli_override) {
    if (!cli_override.empty()) return cli_override;
    if (const char* env = std::getenv("VEGAJET_HSACO_DIR"); env && env[0]) return env;
#ifdef VEGAJET_DEFAULT_HSACO_DIR
    {
        std::error_code ec;
        if (std::filesystem::is_directory(VEGAJET_DEFAULT_HSACO_DIR, ec)) {
            return VEGAJET_DEFAULT_HSACO_DIR;
        }
    }
#endif
    {   // The build and install trees put the code objects next to the binary (build/gpu-gfx906/hsaco,
        // <prefix>/bin/hsaco), so a tool started from any directory finds them without VEGAJET_HSACO_DIR.
        // Rig 2026-12-02: vj400_upload_bench and `vegajet bench` run from the repo root failed on ./hsaco.
        std::error_code ec;
        const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
        if (!ec) {
            const auto dir = exe.parent_path() / "hsaco";
            if (std::filesystem::is_directory(dir, ec)) return dir.string();
        }
    }
    return "./hsaco";
}

std::vector<DeviceInfo> Device::scan_gfx906_topology() {
    std::vector<DeviceInfo> out;
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path base("/sys/class/kfd/kfd/topology/nodes");
    if (!fs::exists(base, ec)) return out;

    std::vector<uint32_t> node_ids;
    for (const auto& ent : fs::directory_iterator(base, ec)) {
        const std::string nm = ent.path().filename().string();
        if (nm.empty() || nm[0] < '0' || nm[0] > '9') continue;
        node_ids.push_back(static_cast<uint32_t>(std::stoul(nm)));
    }
    std::sort(node_ids.begin(), node_ids.end());

    for (uint32_t nid : node_ids) {
        const fs::path ndir = base / std::to_string(nid);
        std::ifstream pfile(ndir / "properties");
        if (!pfile.is_open()) continue;

        DeviceInfo info{};
        info.node_id = nid;
        std::string key;
        uint64_t val = 0;
        while (pfile >> key >> val) {
            if (key == "gfx_target_version") info.gfx_target_version = static_cast<uint32_t>(val);
            else if (key == "simd_count") info.simd_count = static_cast<uint32_t>(val);
            else if (key == "drm_render_minor") info.drm_render_minor = static_cast<uint32_t>(val);
            else if (key == "domain") info.domain = static_cast<uint32_t>(val);
            else if (key == "location_id") info.location_id = static_cast<uint32_t>(val);
            else if (key == "p2p_links_count") info.p2p_links_count = static_cast<uint32_t>(val);
            else if (key == "cwsr_size") info.cwsr_size = static_cast<uint32_t>(val);
            else if (key == "ctl_stack_size") info.ctl_stack_size = static_cast<uint32_t>(val);
            else if (key == "unique_id") info.unique_id = val;
            else if (key == "sdma_fw_version") info.sdma_fw_version = static_cast<uint32_t>((val >> 8) & 0xFFFFu);
        }
        if (info.gfx_target_version != 90006u) continue;
        info.n_cu = info.simd_count / 4u;
        {
            char bdf_buf[32];
            std::snprintf(bdf_buf, sizeof(bdf_buf), "%04x:%02x:%02x.%u",
                          info.domain, (info.location_id >> 8) & 0xFFu,
                          (info.location_id >> 3) & 0x1Fu, info.location_id & 7u);
            info.bdf = bdf_buf;
            if (info.unique_id != 0ULL) {
                char uid_buf[32];
                std::snprintf(uid_buf, sizeof(uid_buf), "%016llx", static_cast<unsigned long long>(info.unique_id));
                info.unique_id_hex = uid_buf;
            } else {
                std::ifstream uf("/sys/bus/pci/devices/" + info.bdf + "/unique_id");
                std::string s;
                if (uf >> s && !s.empty()) {
                    for (char& c : s) if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
                    info.unique_id_hex = s;
                    info.unique_id = std::strtoull(s.c_str(), nullptr, 16);
                }
            }
            std::ifstream mf("/sys/bus/pci/devices/" + info.bdf + "/pp_dpm_mclk");
            std::string line;
            double mx = 0.0;
            while (mf.is_open() && std::getline(mf, line)) {
                auto colon = line.find(':');
                if (colon == std::string::npos) continue;
                double v = std::atof(line.c_str() + colon + 1);
                if (v > mx) mx = v;
            }
            info.mclk_mhz = mx;
        }

        uint64_t gid = 0;
        if (read_u64_file((ndir / "gpu_id").string(), gid)) info.gpu_id = static_cast<uint32_t>(gid);

        std::ifstream mfile(ndir / "mem_banks/0/properties");
        if (mfile.is_open()) {
            while (mfile >> key >> val) {
                if (key == "size_in_bytes") {
                    info.vram_bytes = val;
                    break;
                }
            }
        }
        out.push_back(info);
    }

    std::sort(out.begin(), out.end(), [](const DeviceInfo& a, const DeviceInfo& b) {
        return a.location_id < b.location_id;
    });
    return out;
}

Device::~Device() {
    shutdown();
}

bool aql_wait_space(KfdAqlQueue& q, uint32_t keep_free, uint64_t timeout_us) {
    if (!q.read_ptr || !q.write_ptr || !q.doorbell || keep_free >= q.ring_packets) return false;
    const uint64_t limit = static_cast<uint64_t>(q.ring_packets - keep_free);
    auto outstanding = [&] { return q.next_write_idx - __atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE); };
    if (outstanding() > q.ring_packets) return false;
    auto has_space = [&] { return outstanding() < limit; };
    if (has_space()) return true;
    if (__atomic_load_n(q.write_ptr, __ATOMIC_ACQUIRE) != q.next_write_idx) {
        if (!aql_publish_packets(q)) return false;
        ++q.forced_flushes;
    }
    const auto t0 = std::chrono::steady_clock::now();
    while (!has_space()) {
        if (static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count()) >=
            timeout_us)
            return false;
        std::this_thread::yield();
    }
    return true;
}

#ifdef VEGAJET_CPU_ONLY

bool Device::compiled_with_gpu() { return false; }
bool Device::open(std::string* err) {
    if (err) *err = "VegaJet was built with VEGAJET_CPU_ONLY=ON; the KFD runtime is disabled";
    return false;
}
bool Device::init(double, size_t, std::string* err) { return open(err); }
bool Device::prepare_compute(double, size_t, std::string* err) { return open(err); }
bool Device::activate_compute_ranks(size_t, std::string* err) { return open(err); }
void Device::shutdown() { open_ = false; }
bool Device::load_code_object(const std::string&, std::string* err) {
    if (err) *err = "code objects cannot be loaded in a CPU-only build";
    return false;
}
bool Device::load_hsaco(size_t, const std::string&, std::string* err) { return load_code_object("", err); }
bool Device::load_hsaco_dir(const std::string&, std::string* err) { return load_code_object("", err); }
bool Device::reload_hsaco(const std::string& module_name, std::string* err) {
    if (err) *err = "cannot reload '" + module_name + "' in a CPU-only build (runtime not open)";
    return false;
}
bool Device::reload_all_hsacos(std::string* err) {
    if (err) *err = "cannot reload code objects in a CPU-only build (runtime not open)";
    return false;
}
bool Device::swap_code_dir(const std::string&, std::vector<std::string>*, std::string* err) {
    if (err) *err = "cannot swap code objects in a CPU-only build (runtime not open)";
    return false;
}
void Device::mark_dispatch_epoch() {}
void Device::close_dispatch_epoch() {}
std::vector<std::string> Device::loaded_module_names() const { return {}; }
const LoadedKernel* Device::get_kernel(size_t, const std::string&) const { return nullptr; }
void Device::reset_allreduce_mailboxes() {}
bool Device::alloc_userptr_pinned(uint64_t, KfdBuffer&, bool) { return false; }
bool Device::alloc_queue_gtt(size_t, uint64_t, uint32_t, KfdBuffer&) { return false; }
bool Device::queue_userptr_mode() { return false; }
bool Device::register_userptr_pinned(void*, uint64_t, KfdBuffer&, bool) { return false; }
bool Device::alloc_vram(size_t, uint64_t, uint32_t, KfdBuffer&, bool) { return false; }
bool Device::map_to_gpus(const KfdBuffer&, const std::vector<uint32_t>&) { return false; }
void Device::free_buffer(KfdBuffer&) {}
bool Device::enqueue_kernel(size_t, const LoadedKernel&, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, uint32_t, const void*, size_t, bool, uint32_t) { return false; }
bool Device::submit_batch(size_t) { return false; }
void Device::ring_doorbell(size_t) {}
bool Device::wait_idle(size_t, uint64_t) { return false; }
bool Device::dispatch_async(size_t, const LoadedKernel&, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, uint32_t, const void*, size_t, uint32_t) { return false; }
bool Device::dispatch_sync(size_t, const LoadedKernel&, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, const void*, size_t, uint32_t) { return false; }
bool Device::upload_to_vram(size_t, uint64_t, const void*, size_t) { return false; }
bool Device::download_from_vram(size_t, void*, uint64_t, size_t) { return false; }
// SDMA is device-only: the pure packet/ring code is host-side, but a queue needs /dev/kfd.
const std::string& Device::sdma_unavailable_reason() const {
    static const std::string why = "no SDMA queue: VegaJet was built with VEGAJET_CPU_ONLY=ON";
    return why;
}
bool Device::sdma_copy(size_t, uint64_t, uint64_t, uint64_t, const void*, void*, std::string* err) {
    if (err) *err = sdma_unavailable_reason();
    return false;
}
bool Device::sdma_upload(size_t, uint64_t, const void*, uint64_t, std::string* err) {
    if (err) *err = sdma_unavailable_reason();
    return false;
}
bool Device::sdma_download(size_t, void*, uint64_t, uint64_t, std::string* err) {
    if (err) *err = sdma_unavailable_reason();
    return false;
}
Device::SdmaInfo Device::sdma_info(size_t) const {
    SdmaInfo info;
    info.error = sdma_unavailable_reason();
    return info;
}

#else  // !VEGAJET_CPU_ONLY

namespace {
int kfd_ioctl(int fd, unsigned long req, void* arg) {
    int r;
    do {
        r = ioctl(fd, req, arg);
    } while (r == -1 && (errno == EINTR || errno == EAGAIN));
    return r;
}
} // namespace

bool Device::compiled_with_gpu() { return true; }

uint64_t Device::reserve_va(uint64_t size, uint64_t align) {
    const uint64_t addr = align_up(va_cursor_, align);
    if (addr + size > va_limit_) return 0;
    va_cursor_ = addr + size;
    return addr;
}

bool Device::open(std::string* err) {
    return init(30.5, 64, err);
}

bool Device::init(double vram_arena_gib, size_t host_pinned_mb, std::string* err) {
    if (open_ && active_compute_ranks_ == devices_.size()) return true;
    if (!prepare_compute(vram_arena_gib, host_pinned_mb, err)) return false;
    if (activate_compute_ranks(devices_.size(), err)) return true;
    shutdown();
    return false;
}

bool Device::prepare_compute(double vram_arena_gib, size_t host_pinned_mb, std::string* err) {
    if (open_ || kfd_fd_ >= 0) {
        if (err) *err = "compute device already prepared";
        return false;
    }
    if (const char* dl = std::getenv("VEGAJET_DISPATCH_LOG"); dl && dl[0] && dlog_fd_ < 0)
        dlog_fd_ = ::open(dl, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    {
        // bench/run/doctor own no handler: SIGINT and SIGTERM both drain. serve installs its own after init.
        for (int sig : {SIGINT, SIGTERM}) {
            struct sigaction cur{};
            if (sigaction(sig, nullptr, &cur) == 0 && cur.sa_handler == SIG_DFL) std::signal(sig, vj_drain_on_sigint);
        }
    }

    devices_ = scan_gfx906_topology();
    if (!gpusel::filter_from_env(devices_, err)) return false;  // per-process selection (--gpu / VJ_GPU_DEVICES)
    if (devices_.empty()) {
        if (err) *err = "No gfx906 (90006) GPUs found in /sys/class/kfd/kfd/topology/nodes";
        return false;
    }
    {   // Refuse an arena the cards cannot hold before any device is opened (16 GB cards used to fail late).
        std::vector<uint64_t> vram;
        for (const auto& g : devices_) vram.push_back(g.vram_bytes);
        const auto budget = preflight::check_arena(vram, vram_arena_gib, 1, "the KFD runtime");
        if (!budget.ok) {
            if (err) *err = budget.message;
            devices_.clear();
            return false;
        }
    }

    kfd_fd_ = ::open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (kfd_fd_ < 0) {
        const int e = errno;
        if (err) *err = std::string("open(/dev/kfd) failed: ") + std::strerror(e) + preflight::device_open_hint(e);
        return false;
    }

    all_gpu_ids_.clear();
    for (auto& g : devices_) {
        const std::string rpath = "/dev/dri/renderD" + std::to_string(g.drm_render_minor);
        g.drm_fd = ::open(rpath.c_str(), O_RDWR | O_CLOEXEC);
        if (g.drm_fd < 0) {
            const int e = errno;
            if (err) *err = "open(" + rpath + ") failed: " + std::strerror(e) + preflight::device_open_hint(e);
            shutdown();
            return false;
        }
        kfd_ioctl_acquire_vm_args vm_args{};
        vm_args.drm_fd = static_cast<uint32_t>(g.drm_fd);
        vm_args.gpu_id = g.gpu_id;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ACQUIRE_VM, &vm_args) != 0) {
            if (err) *err = std::string("AMDKFD_IOC_ACQUIRE_VM failed: ") + std::strerror(errno);
            shutdown();
            return false;
        }
        kfd_ioctl_set_memory_policy_args mp_args{};
        mp_args.gpu_id                  = g.gpu_id;
        mp_args.default_policy          = KFD_IOC_CACHE_POLICY_NONCOHERENT;
        mp_args.alternate_policy        = KFD_IOC_CACHE_POLICY_COHERENT;
        mp_args.alternate_aperture_base = 0x200000ULL;
        mp_args.alternate_aperture_size = 0x7fffffe00000ULL;
        (void) kfd_ioctl(kfd_fd_, AMDKFD_IOC_SET_MEMORY_POLICY, &mp_args);
        all_gpu_ids_.push_back(g.gpu_id);
    }

    kfd_ioctl_get_process_apertures_new_args ap_args{};
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_args) != 0) {
        if (err) *err = "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW (count) failed";
        shutdown();
        return false;
    }
    std::vector<kfd_process_device_apertures> aps(ap_args.num_of_nodes);
    ap_args.kfd_process_device_apertures_ptr = reinterpret_cast<uint64_t>(aps.data());
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_args) != 0) {
        if (err) *err = "AMDKFD_IOC_GET_PROCESS_APERTURES_NEW (fill) failed";
        shutdown();
        return false;
    }

    uint64_t common_base  = 0;
    uint64_t common_limit = UINT64_MAX;
    for (const auto& g : devices_) {
        for (const auto& a : aps) {
            if (a.gpu_id == g.gpu_id) {
                if (a.gpuvm_base > common_base) common_base = a.gpuvm_base;
                if (a.gpuvm_limit < common_limit) common_limit = a.gpuvm_limit;
            }
        }
    }
    va_cursor_ = align_up(std::max<uint64_t>(common_base, 0x0000001000000000ULL), 0x200000ULL);
    va_limit_  = common_limit;

    if (vram_arena_gib > 31.0) vram_arena_gib = 31.0;
    const uint64_t arena_bytes = align_up(static_cast<uint64_t>(vram_arena_gib * 1024.0 * 1024.0 * 1024.0), 0x200000ULL);

    vram_arenas_.resize(devices_.size());
    kernels_.resize(devices_.size());
    queues_.resize(devices_.size());

    // 512 MiB 2 MiB-aligned BO chunking (Linux 7.0 vm_fragment_size=9 invariant)
    constexpr uint64_t kMaxChunkBytes = 512ULL * 1024ULL * 1024ULL;
    for (size_t i = 0; i < devices_.size(); ++i) {
        const uint64_t base_va = reserve_va(arena_bytes, 0x200000ULL);
        if (!base_va) {
            if (err) *err = "GPUVM VA space exhausted for VRAM arena";
            shutdown();
            return false;
        }
        vram_arenas_[i].slab = KfdBuffer{};
        vram_arenas_[i].slab.va           = base_va;
        vram_arenas_[i].slab.size         = arena_bytes;
        vram_arenas_[i].slab.owner_gpu_id = devices_[i].gpu_id;
        vram_arenas_[i].chunks.clear();
        uint64_t off = 0;
        for (const uint64_t csz : arena_chunk_sizes(arena_bytes, kMaxChunkBytes)) {
            kfd_ioctl_alloc_memory_of_gpu_args args{};
            args.va_addr = base_va + off;
            args.size    = csz;
            args.gpu_id  = devices_[i].gpu_id;
            args.flags   = KFD_IOC_ALLOC_MEM_FLAGS_VRAM |
                           KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                           KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
            if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
                if (err) *err = std::string("VRAM 512 MiB BO alloc failed: ") + std::strerror(errno);
                shutdown();
                return false;
            }
            KfdBuffer cb{};
            cb.va           = args.va_addr;
            cb.size         = args.size;
            cb.handle       = args.handle;
            cb.owner_gpu_id = args.gpu_id;
            cb.flags        = args.flags;
            if (!map_to_gpus(cb, {devices_[i].gpu_id})) {
                free_buffer(cb);
                if (err) *err = "VRAM chunk MAP_MEMORY_TO_GPU failed";
                shutdown();
                return false;
            }
            vram_arenas_[i].chunks.push_back(cb);
            off += csz;
        }
        vram_arenas_[i].offset = 0;
        vram_arenas_[i].quarantine.clear();
        if (const char* q = std::getenv("VEGAJET_VRAM_QUARANTINE"); q && q[0]) {
            // "<gpu>:<offset_mib>+<len_mib>[,...]"; malformed entries are reported and ignored.
            for (const char* c = q; *c;) {
                unsigned long long g = 0, off = 0, len = 0;
                int used = 0;
                if (*c >= '0' && *c <= '9' && std::sscanf(c, "%llu:%llu+%llu%n", &g, &off, &len, &used) == 3 && len > 0 &&
                    off <= (1ull << 20) && len <= (1ull << 20)) {  // MiB values; bounded so the byte range cannot wrap
                    if (g == i) {
                        vram_arenas_[i].quarantine.emplace_back(off << 20, (off + len) << 20);
                        std::printf("[vegajet::kfd] GPU %zu: arena quarantine +%llu MiB .. +%llu MiB\n", static_cast<size_t>(i), off, off + len);
                    }
                    c += used;
                } else {
                    std::fprintf(stderr, "[vegajet::kfd] VEGAJET_VRAM_QUARANTINE: ignoring malformed entry at '%s'\n", c);
                    while (*c && *c != ',') ++c;
                }
                while (*c == ',') ++c;
            }
        }
        if (const uint64_t hot = va_cluster_hot_bytes(std::getenv("VEGAJET_VA_CLUSTER"), std::getenv("VEGAJET_VA_HOT_MIB")); hot > 0) {
            if (vram_arenas_[i].enable_tiers(hot)) {
                std::printf("[vegajet::kfd] GPU %zu: hot-tensor VA clustering, HOT tier = first %llu x 512 MiB chunks (%llu MiB)\n",
                            static_cast<size_t>(i), static_cast<unsigned long long>(vram_arenas_[i].hot_limit / kMaxChunkBytes),
                            static_cast<unsigned long long>(vram_arenas_[i].hot_limit >> 20));
            } else {
                std::fprintf(stderr, "[vegajet::kfd] GPU %zu: VEGAJET_VA_CLUSTER ignored (HOT %llu MiB does not fit the arena)\n",
                             static_cast<size_t>(i), static_cast<unsigned long long>(hot >> 20));
            }
        }
    }

    if (host_pinned_mb > 0) {
        if (!alloc_userptr_pinned(host_pinned_mb * 1024ULL * 1024ULL, host_pinned_arena_, true)) {
            if (err) *err = "Failed to allocate pinned USERPTR staging arena";
            shutdown();
            return false;
        }
    }

    if (!setup_allreduce_mailbox()) {
        if (err) *err = "Failed to initialize AllReduce mailbox";
        shutdown();
        return false;
    }

    for (size_t i = 0; i < devices_.size(); ++i) {
        if (!prepare_aql_queue(i)) {
            if (err) *err = "Failed to prepare AQL queue on GPU " + std::to_string(i);
            shutdown();
            return false;
        }
    }
    // No SDMA queue here: Device::sdma_copy() creates it on first use, so every existing engine path is unchanged.
    sdma_.assign(devices_.size(), KfdSdmaQueue{});
    sdma_errors_.assign(devices_.size(), std::string());

    open_ = true;
    return true;
}

void Device::reset_allreduce_mailboxes() {
    if (!p2p_flag_slices_.empty()) {
        for (auto& b : p2p_flag_slices_) if (b.host_ptr) std::memset(b.host_ptr, 0, b.size);
    } else if (mailbox_flag_buf_.host_ptr) {
        std::memset(mailbox_flag_buf_.host_ptr, 0, sizeof(AllReduceFlags));
    }
    if (!p2p_payload_slices_.empty()) {
        for (auto& b : p2p_payload_slices_) if (b.host_ptr) std::memset(b.host_ptr, 0, b.size);
    } else if (mailbox_payload_buf_.host_ptr) {
        std::memset(mailbox_payload_buf_.host_ptr, 0, sizeof(AllReducePayload));
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

bool Device::setup_allreduce_mailbox() {
    if (devices_.size() <= 1) {
        transport_ = AllReduceTransport::None;
        return true;
    }

    bool all_have_p2p = true;
    for (const auto& g : devices_) {
        if (g.p2p_links_count == 0u) all_have_p2p = false;
    }

    if (all_have_p2p && devices_.size() > 1 && devices_.size() <= kMaxGpus) {
        const uint32_t uc_flags = KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                                  KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                                  KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        // Vega 20 (gfx906): PUBLIC|COHERENT maps P2P BAR0 payload to write-combining (verified 6.31 GB/s,
        // 99% of PCIe Gen3 x8 peak, verify_errs=0); dropping COHERENT caches TX in local L2 (MTYPE_NC).
        const uint32_t cc_flags = KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                                  KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        const uint64_t p_slice = kArGpuBytes;
        const uint64_t f_slice = kArFlagGpuBytes;
        const uint64_t p_base  = reserve_va(kMaxGpus * p_slice, 0x200000ULL);
        const uint64_t f_base  = reserve_va(kMaxGpus * f_slice, 4096ULL);

        auto alloc_vram_at = [&](size_t gidx, uint64_t va, uint64_t sz, uint32_t eflags, KfdBuffer& out) -> bool {
            kfd_ioctl_alloc_memory_of_gpu_args args{};
            args.va_addr = va;
            args.size    = sz;
            args.gpu_id  = devices_[gidx].gpu_id;
            args.flags   = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | eflags;
            if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) return false;
            out = KfdBuffer{};
            out.va           = args.va_addr;
            out.size         = args.size;
            out.handle       = args.handle;
            out.owner_gpu_id = args.gpu_id;
            out.flags        = args.flags;
            if (args.mmap_offset != 0) {
                void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, devices_[gidx].drm_fd,
                               static_cast<off_t>(args.mmap_offset));
                if (p != MAP_FAILED) out.host_ptr = p;
            }
            if (!map_to_gpus(out, all_gpu_ids_)) {
                free_buffer(out);
                return false;
            }
            return true;
        };

        bool ok = (p_base != 0 && f_base != 0);
        p2p_payload_slices_.resize(devices_.size());
        p2p_flag_slices_.resize(devices_.size());
        for (size_t g = 0; ok && g < devices_.size(); ++g) {
            ok = ok && alloc_vram_at(g, p_base + g * p_slice, p_slice, cc_flags, p2p_payload_slices_[g]);
            ok = ok && alloc_vram_at(g, f_base + g * f_slice, f_slice, uc_flags, p2p_flag_slices_[g]);
        }
        if (ok) {
            mailbox_payload_buf_.va       = p_base;
            mailbox_payload_buf_.host_ptr = p2p_payload_slices_[0].host_ptr;
            mailbox_flag_buf_.va          = f_base;
            mailbox_flag_buf_.host_ptr    = p2p_flag_slices_[0].host_ptr;
            transport_ = AllReduceTransport::PeerBarP2P;
            reset_allreduce_mailboxes();
            std::printf("[vegajet::kfd] AllReduce: PEER_BAR_P2P PUSH-ONLY DUAL-BAR (payload @ 0x%llx [COH-WC], flags @ 0x%llx [UC])\n",
                        static_cast<unsigned long long>(p_base),
                        static_cast<unsigned long long>(f_base));
            return true;
        }
        for (auto& b : p2p_payload_slices_) free_buffer(b);
        for (auto& b : p2p_flag_slices_) free_buffer(b);
        p2p_payload_slices_.clear();
        p2p_flag_slices_.clear();
    }

    const uint64_t payload_bytes = align_up(sizeof(AllReducePayload), 0x200000ULL);
    const uint64_t flag_bytes    = align_up(sizeof(AllReduceFlags), 4096ULL);
    if (!alloc_userptr_pinned(payload_bytes, mailbox_payload_buf_, true)) return false;
    if (!alloc_userptr_pinned(flag_bytes, mailbox_flag_buf_, true)) return false;
    transport_ = AllReduceTransport::HostPinnedUserptr;
    reset_allreduce_mailboxes();
    return true;
}

bool Device::alloc_vram(size_t gpu_idx, uint64_t size, uint32_t extra_flags, KfdBuffer& out, bool map_all_gpus) {
    size = align_up(size, 4096ULL);
    const uint64_t va = reserve_va(size, (size >= 0x200000ULL) ? 0x200000ULL : 4096ULL);
    if (!va) return false;
    kfd_ioctl_alloc_memory_of_gpu_args args{};
    args.va_addr = va;
    args.size    = size;
    args.gpu_id  = devices_[gpu_idx].gpu_id;
    args.flags   = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | extra_flags;
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) return false;
    out = KfdBuffer{};
    out.va           = args.va_addr;
    out.size         = args.size;
    out.handle       = args.handle;
    out.owner_gpu_id = args.gpu_id;
    out.flags        = args.flags;
    const std::vector<uint32_t> targets = map_all_gpus ? all_gpu_ids_ : std::vector<uint32_t>{devices_[gpu_idx].gpu_id};
    if (!map_to_gpus(out, targets)) { free_buffer(out); return false; }
    return true;
}

bool Device::alloc_userptr_pinned(uint64_t size, KfdBuffer& out, bool map_all_gpus) {
    size = align_up(size, 4096ULL);
    void* host_mem = nullptr;
    if (posix_memalign(&host_mem, 4096, size) != 0 || !host_mem) return false;
    std::memset(host_mem, 0, size);
    (void) mlock(host_mem, size);

    const uint64_t va = reserve_va(size, 4096ULL);
    if (!va) { munlock(host_mem, size); std::free(host_mem); return false; }

    kfd_ioctl_alloc_memory_of_gpu_args args{};
    args.va_addr     = va;
    args.size        = size;
    args.mmap_offset = reinterpret_cast<uint64_t>(host_mem);
    args.gpu_id      = devices_[0].gpu_id;
    args.flags       = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR |
                       KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                       KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                       KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
        munlock(host_mem, size);
        std::free(host_mem);
        return false;
    }
    out = KfdBuffer{};
    out.va           = args.va_addr;
    out.size         = args.size;
    out.handle       = args.handle;
    out.host_ptr     = host_mem;
    out.owner_gpu_id = args.gpu_id;
    out.flags        = args.flags;
    out.is_userptr   = true;
    const std::vector<uint32_t> targets = map_all_gpus ? all_gpu_ids_ : std::vector<uint32_t>{devices_[0].gpu_id};
    if (!map_to_gpus(out, targets)) { free_buffer(out); return false; }
    return true;
}

bool Device::register_userptr_pinned(void* address, uint64_t size, KfdBuffer& out, bool map_all_gpus) {
    const long page = ::sysconf(_SC_PAGESIZE);
    if (!address || size == 0 || page <= 0 || reinterpret_cast<uintptr_t>(address) % uint64_t(page) != 0) return false;
    size = align_up(size, uint64_t(page));
    const uint64_t va = reserve_va(size, 4096ULL);
    if (!va) return false;
    kfd_ioctl_alloc_memory_of_gpu_args args{};
    args.va_addr     = va;
    args.size        = size;
    args.mmap_offset = reinterpret_cast<uint64_t>(address);
    args.gpu_id      = devices_[0].gpu_id;
    args.flags       = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR |
                       KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                       KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                       KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) return false;
    out = KfdBuffer{};
    out.va            = args.va_addr;
    out.size          = args.size;
    out.handle        = args.handle;
    out.host_ptr      = address;
    out.borrowed_host = true;
    out.owner_gpu_id  = args.gpu_id;
    out.flags         = args.flags;
    out.is_userptr    = true;
    const std::vector<uint32_t> targets = map_all_gpus ? all_gpu_ids_ : std::vector<uint32_t>{devices_[0].gpu_id};
    if (!map_to_gpus(out, targets)) { free_buffer(out); return false; }
    return true;
}

bool Device::map_to_gpus(const KfdBuffer& buf, const std::vector<uint32_t>& gpu_ids) {
    if (gpu_ids.empty()) return true;
    kfd_ioctl_map_memory_to_gpu_args margs{};
    margs.handle               = buf.handle;
    margs.device_ids_array_ptr = reinterpret_cast<uint64_t>(gpu_ids.data());
    margs.n_devices            = static_cast<uint32_t>(gpu_ids.size());
    return kfd_ioctl(kfd_fd_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &margs) == 0 && margs.n_success == margs.n_devices;
}

void Device::free_buffer(KfdBuffer& buf) {
    if (buf.handle != 0 && kfd_fd_ >= 0) {
        kfd_ioctl_unmap_memory_from_gpu_args uargs{};
        uargs.handle               = buf.handle;
        uargs.device_ids_array_ptr = reinterpret_cast<uint64_t>(all_gpu_ids_.data());
        uargs.n_devices            = static_cast<uint32_t>(all_gpu_ids_.size());
        (void) kfd_ioctl(kfd_fd_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &uargs);
        kfd_ioctl_free_memory_of_gpu_args fargs{};
        fargs.handle = buf.handle;
        (void) kfd_ioctl(kfd_fd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fargs);
    }
    if (buf.host_ptr && !buf.borrowed_host) {  // borrowed pages (register_userptr_pinned) stay with their owner
        if (buf.is_hugetlb) munmap(buf.host_ptr, buf.size);
        else if (buf.is_userptr) { munlock(buf.host_ptr, buf.size); std::free(buf.host_ptr); }
        else munmap(buf.host_ptr, buf.size);
    }
    buf = KfdBuffer{};
}

// Queue memory (AQL / SDMA ring, rptr/wptr/signal page, kernarg ring, SDMA fence page) as KFD GTT BOs: kernel-owned
// TTM pages mmapped at a 2 MiB-isolated reserved VA (CPU VA == GPU VA, like CWSR and ROCr's queue memory). Their GPU
// PTEs never depend on Linux MM / MMU-notifier revalidation. Every CPF page fault seen at process start (no-retry,
// PTE not valid, VMID 8, 2026-12-04/05) hit the former anonymous-userptr rptr/wptr page of the compute queue.
bool Device::queue_userptr_mode() {
    static const bool on = queue_userptr_requested();
    return on;
}

bool Device::alloc_queue_gtt(size_t gpu_idx, uint64_t bytes, uint32_t extra, KfdBuffer& out) {
    bytes = align_up(bytes, 4096ULL);
    const uint64_t va = reserve_va(bytes, 0x200000ULL);
    if (!va) return false;
    void* res = mmap(reinterpret_cast<void*>(va), bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
                     -1, 0);
    if (res == MAP_FAILED) return false;
    kfd_ioctl_alloc_memory_of_gpu_args args{};
    args.va_addr = va;
    args.size    = bytes;
    args.gpu_id  = devices_[gpu_idx].gpu_id;
    args.flags   = queue_bo_flags(extra);
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
        munmap(res, bytes);
        return false;
    }
    void* m = mmap(res, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, devices_[gpu_idx].drm_fd,
                   static_cast<off_t>(args.mmap_offset));
    if (m == MAP_FAILED) {
        kfd_ioctl_free_memory_of_gpu_args fargs{};
        fargs.handle = args.handle;
        (void) kfd_ioctl(kfd_fd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fargs);
        munmap(res, bytes);
        return false;
    }
    std::memset(m, 0, bytes);
    out              = KfdBuffer{};
    out.va           = args.va_addr;
    out.size         = bytes;
    out.handle       = args.handle;
    out.host_ptr     = m;
    out.owner_gpu_id = args.gpu_id;
    out.flags        = args.flags;
    out.is_userptr   = false;
    if (!map_to_gpus(out, {devices_[gpu_idx].gpu_id})) {
        free_buffer(out);
        return false;
    }
    return true;
}

bool Device::prepare_aql_queue(size_t gpu_idx) {
    auto& q = queues_[gpu_idx];
    q.gpu_idx      = static_cast<uint32_t>(gpu_idx);
    q.ring_packets = 2048u;
    const uint64_t ring_bytes = static_cast<uint64_t>(q.ring_packets) * sizeof(AqlDispatchPacket);

    // Queue memory the command processor touches before any kernel runs: see alloc_queue_gtt.
    // VEGAJET_QUEUE_USERPTR=1 restores the anonymous userptr path (debug A/B only).
    const bool queue_userptr = queue_userptr_mode();
    auto alloc_iso_gtt = [&](uint64_t bytes, uint32_t extra, KfdBuffer& out) -> bool {
        return alloc_queue_gtt(gpu_idx, bytes, extra, out);
    };
    auto alloc_iso_userptr = [&](uint64_t bytes, uint32_t extra, KfdBuffer& out) -> bool {
        if (!queue_userptr) return alloc_iso_gtt(bytes, extra, out);
        const uint64_t va = reserve_va(bytes, 0x200000ULL);
        if (!va) return false;
        void* p = mmap(reinterpret_cast<void*>(va), bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (p == MAP_FAILED) return false;
        std::memset(p, 0, bytes);
        (void) mlock(p, bytes);
        kfd_ioctl_alloc_memory_of_gpu_args args{};
        args.va_addr     = va;
        args.size        = bytes;
        args.mmap_offset = va;
        args.gpu_id      = devices_[gpu_idx].gpu_id;
        args.flags       = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR |
                           KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                           KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                           KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                           KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED | extra;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
            munmap(p, bytes);
            return false;
        }
        out = KfdBuffer{};
        out.va           = args.va_addr;
        out.size         = bytes;
        out.handle       = args.handle;
        out.host_ptr     = p;
        out.owner_gpu_id = args.gpu_id;
        out.flags        = args.flags;
        out.is_userptr   = false;
        if (!map_to_gpus(out, {devices_[gpu_idx].gpu_id})) { free_buffer(out); return false; }
        return true;
    };

    // 1. 2 MiB-isolated AQL ring pre-initialized to Format 1 (HSA_PACKET_TYPE_INVALID)
    if (!alloc_iso_userptr(ring_bytes, KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE, q.ring_buf)) return false;
    auto* pkts = reinterpret_cast<AqlDispatchPacket*>(q.ring_buf.host_ptr);
    for (uint32_t i = 0; i < q.ring_packets; ++i) pkts[i].header = kPacketTypeInvalid;

    // 2. 4 KiB EOP buffer in VRAM
    if (!alloc_vram(gpu_idx, 4096ULL,
                    KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE,
                    q.eop_buf, false)) return false;

    // 3. CWSR buffer (GTT, 2 MiB-aligned VA)
    q.ctl_stack_request = devices_[gpu_idx].ctl_stack_size;
    if (devices_[gpu_idx].cwsr_size > UINT32_MAX - q.ctl_stack_request) return false;
    q.cwsr_request = devices_[gpu_idx].cwsr_size + q.ctl_stack_request;
    const uint32_t cwsr_req_size = q.cwsr_request;
    if (cwsr_req_size > 0) {
        const uint64_t cwsr_total = align_up(static_cast<uint64_t>(cwsr_req_size) + 65536ULL, 4096ULL);
        const uint64_t cwsr_va = reserve_va(cwsr_total, 0x200000ULL);
        if (!cwsr_va) return false;
        void* cwsr_res = mmap(reinterpret_cast<void*>(cwsr_va), cwsr_total, PROT_NONE,
                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (cwsr_res == MAP_FAILED) return false;
        kfd_ioctl_alloc_memory_of_gpu_args cargs{};
        cargs.va_addr = cwsr_va;
        cargs.size    = cwsr_total;
        cargs.gpu_id  = devices_[gpu_idx].gpu_id;
        cargs.flags   = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &cargs) != 0) { munmap(cwsr_res, cwsr_total); return false; }
        void* cm = mmap(cwsr_res, cwsr_total, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                        devices_[gpu_idx].drm_fd, static_cast<off_t>(cargs.mmap_offset));
        if (cm == MAP_FAILED) { munmap(cwsr_res, cwsr_total); return false; }
        q.cwsr_buf = KfdBuffer{};
        q.cwsr_buf.va           = cargs.va_addr;
        q.cwsr_buf.size         = cwsr_total;
        q.cwsr_buf.handle       = cargs.handle;
        q.cwsr_buf.host_ptr     = cwsr_res;
        q.cwsr_buf.owner_gpu_id = cargs.gpu_id;
        q.cwsr_buf.flags        = cargs.flags;
        if (!map_to_gpus(q.cwsr_buf, {devices_[gpu_idx].gpu_id})) { free_buffer(q.cwsr_buf); return false; }
    }

    // 4. 2 MiB-isolated 4 KiB ctrl page + 1 MiB kernarg ring (2048 x 512 B)
    if (!alloc_iso_userptr(4096ULL, 0u, q.rw_ptr_buf)) return false;
    auto* base_host = reinterpret_cast<uint8_t*>(q.rw_ptr_buf.host_ptr);
    q.write_ptr      = reinterpret_cast<volatile uint64_t*>(base_host + 0x38);
    q.read_ptr       = reinterpret_cast<volatile uint64_t*>(base_host + 0x80);
    q.completion_sig = reinterpret_cast<AmdSignal*>(base_host + 0x200);
    q.completion_sig->kind  = 1;
    q.completion_sig->value = 0;

    if (!alloc_iso_userptr(2048ULL * 512ULL, 0u, q.kernarg_buf)) return false;
    q.kernarg_host     = q.kernarg_buf.host_ptr;
    q.kernarg_va       = q.kernarg_buf.va;
    q.kernarg_capacity = 512;
    q.kernarg_slot     = 0;
    return true;
}

// Single-threaded startup only. No rank can publish until all participants
// are ready. Roll back partially created queues before returning failure.
bool Device::activate_compute_ranks(size_t count, std::string* err) {
    if (!open_ || !count || count > queues_.size() || active_compute_ranks_) {
        if (err) *err = "invalid compute queue activation";
        return false;
    }
    for (size_t i = 0; i < count; ++i) {
        if (!activate_aql_queue(i)) {
            if (err) *err = "failed to activate AQL queue on rank " + std::to_string(i);
            shutdown();
            return false;
        }
    }
    active_compute_ranks_ = count;
    return true;
}

bool Device::activate_aql_queue(size_t gpu_idx) {
    if (!open_ || gpu_idx >= queues_.size() || gpu_idx >= devices_.size()) return false;
    auto& q = queues_[gpu_idx];
    if (q.activation_failed) return false;
    if (q.queue_active) return q.doorbell != nullptr;
    // Never retry a partially created queue. shutdown owns the queue as soon
    // as CREATE succeeds, including when the doorbell cannot be mapped.
    q.activation_failed = true;
    const auto& ctrl = q.rw_ptr_buf;
    if (!ctrl.host_ptr || ctrl.size < 4096 || ctrl.va != reinterpret_cast<uint64_t>(ctrl.host_ptr) ||
        ctrl.owner_gpu_id != devices_[gpu_idx].gpu_id || !q.ring_buf.host_ptr || !q.kernarg_host ||
        !q.ring_packets || q.ring_buf.size > UINT32_MAX ||
        q.ring_buf.size != uint64_t(q.ring_packets) * sizeof(AqlDispatchPacket) ||
        q.cwsr_request > q.cwsr_buf.size || q.ctl_stack_request > q.cwsr_request ||
        (q.cwsr_request && !q.cwsr_buf.va) ||
        reinterpret_cast<uint64_t>(q.write_ptr) != ctrl.va + 0x38 ||
        reinterpret_cast<uint64_t>(q.read_ptr) != ctrl.va + 0x80 ||
        reinterpret_cast<uint64_t>(q.completion_sig) != ctrl.va + 0x200) {
        std::fprintf(stderr, "[vegajet::kfd] invalid AQL queue mapping on rank %zu\n", gpu_idx);
        return false;
    }
    if (dlog_fd_ >= 0)
        dprintf(dlog_fd_, "Q rank=%zu phase=create ctrl=0x%llx ring=0x%llx\n", gpu_idx,
                static_cast<unsigned long long>(ctrl.va), static_cast<unsigned long long>(q.ring_buf.va));
    kfd_ioctl_create_queue_args cargs{};
    cargs.ring_base_address        = q.ring_buf.va;
    cargs.ring_size                = static_cast<uint32_t>(q.ring_buf.size);
    cargs.gpu_id                   = devices_[gpu_idx].gpu_id;
    cargs.queue_type               = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    cargs.queue_percentage         = KFD_MAX_QUEUE_PERCENTAGE;
    cargs.queue_priority           = 7;
    cargs.write_pointer_address    = reinterpret_cast<uint64_t>(q.write_ptr);
    cargs.read_pointer_address     = reinterpret_cast<uint64_t>(q.read_ptr);
    cargs.eop_buffer_address       = q.eop_buf.va;
    cargs.eop_buffer_size          = 4096ULL;
    cargs.ctx_save_restore_address = q.cwsr_buf.va;
    cargs.ctx_save_restore_size    = q.cwsr_request;
    cargs.ctl_stack_size           = q.ctl_stack_request;
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_CREATE_QUEUE, &cargs) != 0) {
        std::fprintf(stderr, "[vegajet::kfd] AQL create failed on rank %zu: %s\n", gpu_idx, std::strerror(errno));
        return false;
    }
    q.queue_id     = cargs.queue_id;
    q.queue_active = true;

    const uint64_t page_size   = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    const uint64_t db_page_off = cargs.doorbell_offset & ~(page_size - 1ULL);
    const uint64_t db_in_page  = cargs.doorbell_offset & (page_size - 1ULL);
    q.doorbell_map_size = page_size * 2ULL;
    q.doorbell_map = mmap(nullptr, q.doorbell_map_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                          kfd_fd_, static_cast<off_t>(db_page_off));
    if (q.doorbell_map == MAP_FAILED) {
        q.doorbell_map_size = page_size;
        q.doorbell_map = mmap(nullptr, q.doorbell_map_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                              kfd_fd_, static_cast<off_t>(db_page_off));
    }
    if (q.doorbell_map == MAP_FAILED) { q.doorbell_map = nullptr; return false; }
    q.doorbell = reinterpret_cast<volatile uint64_t*>(reinterpret_cast<uint8_t*>(q.doorbell_map) + db_in_page);
    q.next_write_idx = 0;
    q.activation_failed = false;
    return true;
}

void Device::destroy_aql_queue(size_t gpu_idx) {
    auto& q = queues_[gpu_idx];
    if (q.doorbell_map) {
        munmap(q.doorbell_map, q.doorbell_map_size);
        q.doorbell_map = nullptr;
        q.doorbell     = nullptr;
    }
    if (q.queue_active && kfd_fd_ >= 0) {
        kfd_ioctl_destroy_queue_args dargs{};
        dargs.queue_id = q.queue_id;
        (void) kfd_ioctl(kfd_fd_, AMDKFD_IOC_DESTROY_QUEUE, &dargs);
        q.queue_id     = 0;
        q.queue_active = false;
    }
    free_buffer(q.kernarg_buf);
    free_buffer(q.rw_ptr_buf);
    free_buffer(q.cwsr_buf);
    free_buffer(q.eop_buf);
    free_buffer(q.ring_buf);
}

// SDMA copy engine page granularity for addressing checks (4 KiB, or 64 KiB on a large-page host).
namespace {
uint64_t sdma_page_bytes() {
    const long page = ::sysconf(_SC_PAGESIZE);
    return page > 0 ? static_cast<uint64_t>(page) : 4096ULL;
}
} // namespace

bool Device::create_sdma_queue(size_t gpu_idx) {
    auto fail = [&](const char* why, const std::string& what = {}) {
        if (gpu_idx < sdma_errors_.size())
            sdma_errors_[gpu_idx] = "GPU " + std::to_string(gpu_idx) + ": " + why + (what.empty() ? "" : " (" + what + ")");
        destroy_sdma_queue(gpu_idx);
        return false;
    };
    if (gpu_idx >= devices_.size() || kfd_fd_ < 0) return fail("SDMA queue requested before the runtime opened");
    if (sdma_.size() != devices_.size()) return fail("SDMA queue table not initialized");
    auto& q = sdma_[gpu_idx];
    q = KfdSdmaQueue{};
    q.gpu_idx = static_cast<uint32_t>(gpu_idx);
    const uint64_t page = sdma_page_bytes();
    // The packets in core/sdma_packets.hpp are the gfx9 (SDMA v4.x) layouts of sdma_v4_0.c. Topology's
    // sdma_fw_version is a firmware revision (145 on the MI50s), not the IP version, so the gate is the gfx family.
    const uint32_t gfx = devices_[gpu_idx].gfx_target_version;
    if (gfx / 10000u != 9u) return fail("SDMA packets are encoded for gfx9 (SDMA v4) only", "gfx_target_version " + std::to_string(gfx));

    auto alloc_iso = [&](uint64_t bytes, KfdBuffer& out) -> bool {
        if (!queue_userptr_mode()) return alloc_queue_gtt(gpu_idx, bytes, 0u, out);  // see alloc_queue_gtt
        const uint64_t va = reserve_va(bytes, 0x200000ULL);
        if (!va) return false;
        void* p = mmap(reinterpret_cast<void*>(va), bytes, PROT_READ | PROT_WRITE,
                       MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (p == MAP_FAILED) return false;
        std::memset(p, 0, bytes);
        (void) mlock(p, bytes);
        kfd_ioctl_alloc_memory_of_gpu_args args{};
        args.va_addr     = va;
        args.size        = bytes;
        args.mmap_offset = va;
        args.gpu_id      = devices_[gpu_idx].gpu_id;
        args.flags       = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                           KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                           KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
            munmap(p, bytes);
            return false;
        }
        out = KfdBuffer{};
        out.va           = args.va_addr;
        out.size         = bytes;
        out.handle       = args.handle;
        out.host_ptr     = p;
        out.owner_gpu_id = args.gpu_id;
        out.flags        = args.flags;
        out.is_userptr   = false;
        if (!map_to_gpus(out, {devices_[gpu_idx].gpu_id})) { free_buffer(out); return false; }
        return true;
    };
    // 1. Byte ring: 64 KiB (>= KFD_MIN_QUEUE_RING_SIZE, a power of two), zero-filled: a zero dword is SDMA_OP_NOP.
    q.ring_bytes = 65536u;
    q.max_packet = static_cast<uint32_t>(sdma::kMaxCopyBytes); // COPY_LINEAR count holds bytes - 1 in 22 bits: 4 MiB
    if (!alloc_iso(q.ring_bytes, q.ring_buf)) return fail("SDMA ring allocation failed");

    // 2. wptr (0x38) and rptr (0x78) in one isolated page, both zero: the engine starts at ring byte 0.
    if (!alloc_iso(page, q.rw_ptr_buf)) return fail("SDMA write/read pointer page allocation failed");
    auto* base_host = reinterpret_cast<uint8_t*>(q.rw_ptr_buf.host_ptr);
    q.write_ptr = reinterpret_cast<volatile uint64_t*>(base_host + 0x38);
    q.read_ptr  = reinterpret_cast<volatile uint64_t*>(base_host + 0x78);
    *q.write_ptr = 0;
    *q.read_ptr  = 0;

    // 3. One host page of 32-bit fence words (GPU-visible, uncached GTT like the pointers): the engine writes
    //    it, the host polls it.
    if (!alloc_iso(page, q.fence_buf)) return fail("SDMA fence page allocation failed");

    // 4. 4 MiB pinned bounce BO for host ranges that are not GPU-visible (alloc_userptr_pinned: coherent, uncached).
    if (!alloc_userptr_pinned(4ULL * 1024ULL * 1024ULL, q.bounce_buf, false)) return fail("SDMA bounce buffer allocation failed");
    q.bounce_host = q.bounce_buf.host_ptr;
    q.bounce_page_h2d.assign(q.bounce_buf.size / page, false);

    // 5. The queue itself: a byte ring, so no AQL ring/eop/CWSR and no kernarg arena.
    kfd_ioctl_create_queue_args cargs{};
    cargs.ring_base_address     = q.ring_buf.va;
    cargs.ring_size             = q.ring_bytes;
    cargs.gpu_id                = devices_[gpu_idx].gpu_id;
    cargs.queue_type            = KFD_IOC_QUEUE_TYPE_SDMA;
    cargs.queue_percentage      = KFD_MAX_QUEUE_PERCENTAGE;
    cargs.queue_priority        = 7;
    cargs.write_pointer_address = reinterpret_cast<uint64_t>(q.write_ptr);
    cargs.read_pointer_address  = reinterpret_cast<uint64_t>(q.read_ptr);
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_CREATE_QUEUE, &cargs) != 0) return fail("AMDKFD_IOC_CREATE_QUEUE (SDMA) failed", std::strerror(errno));
    q.queue_id     = cargs.queue_id;
    q.queue_active = true;

    // KFD's doorbell mmap must cover exactly the process doorbell slice (kfd_doorbell_mmap: -EINVAL otherwise),
    // which is 2 pages on gfx9 (the AQL path maps the same), from the slice start; SDMA doorbells sit in the second
    // half of that slice, so mask the offset with the slice size, not the page size.
    const uint64_t slice = page * 2ULL;
    const uint64_t db_page_off = cargs.doorbell_offset & ~(slice - 1ULL);
    const uint64_t db_in_page  = cargs.doorbell_offset & (slice - 1ULL);
    q.doorbell_map_size = slice;
    q.doorbell_map = mmap(nullptr, q.doorbell_map_size, PROT_READ | PROT_WRITE, MAP_SHARED, kfd_fd_,
                          static_cast<off_t>(db_page_off));
    if (q.doorbell_map == MAP_FAILED) { q.doorbell_map = nullptr; return fail("doorbell mmap failed", std::strerror(errno)); }
    q.doorbell = reinterpret_cast<volatile uint64_t*>(reinterpret_cast<uint8_t*>(q.doorbell_map) + db_in_page);
    // wptr and rptr both 0: the engine sees an empty ring; the first submission publishes from byte 0.
    q.write_cursor = 0;
    q.fence_seq = 0;
    q.fence_slot = 0;
    sdma_errors_[gpu_idx].clear();
    return true;
}

void Device::destroy_sdma_queue(size_t gpu_idx) {
    if (gpu_idx >= sdma_.size()) return;
    auto& q = sdma_[gpu_idx];
    if (q.doorbell_map) {
        munmap(q.doorbell_map, q.doorbell_map_size);
        q.doorbell_map = nullptr;
        q.doorbell = nullptr;
    }
    if (q.queue_active && kfd_fd_ >= 0) {
        kfd_ioctl_destroy_queue_args dargs{};
        dargs.queue_id = q.queue_id;
        (void) kfd_ioctl(kfd_fd_, AMDKFD_IOC_DESTROY_QUEUE, &dargs);
        q.queue_id = 0;
        q.queue_active = false;
    }
    free_buffer(q.bounce_buf);
    q.bounce_host = nullptr;
    q.bounce_page_h2d.clear();
    free_buffer(q.fence_buf);
    free_buffer(q.rw_ptr_buf);
    free_buffer(q.ring_buf);
    q.write_ptr = nullptr;
    q.read_ptr = nullptr;
}

void Device::shutdown() {
    active_compute_ranks_ = 0;
    for (size_t i = 0; i < sdma_.size(); ++i) destroy_sdma_queue(i);
    sdma_.clear();
    sdma_errors_.clear();
    for (size_t i = 0; i < queues_.size(); ++i) destroy_aql_queue(i);
    queues_.clear();
    for (auto& m : loaded_modules_) {
        for (auto& cb : m.code_buffers) free_buffer(cb);
    }
    loaded_modules_.clear();
    for (auto& cb : code_buffers_) free_buffer(cb);
    code_buffers_.clear();
    kernels_.clear();
    last_hsaco_dir_.clear();
    reload_generation_ = 0;
    for (auto& b : p2p_flag_slices_) free_buffer(b);
    for (auto& b : p2p_payload_slices_) free_buffer(b);
    p2p_flag_slices_.clear();
    p2p_payload_slices_.clear();
    if (mailbox_flag_buf_.handle) free_buffer(mailbox_flag_buf_);
    if (mailbox_payload_buf_.handle) free_buffer(mailbox_payload_buf_);
    free_buffer(host_pinned_arena_);
    for (auto& a : vram_arenas_) {
        for (auto& cb : a.chunks) free_buffer(cb);
        a.chunks.clear();
        if (a.slab.handle) free_buffer(a.slab);
    }
    vram_arenas_.clear();
    for (auto& g : devices_) {
        if (g.drm_fd >= 0) { ::close(g.drm_fd); g.drm_fd = -1; }
    }
    devices_.clear();
    if (kfd_fd_ >= 0) { ::close(kfd_fd_); kfd_fd_ = -1; }
    if (dlog_fd_ >= 0) { ::close(dlog_fd_); dlog_fd_ = -1; }
    open_ = false;
}

std::vector<std::string> Device::loaded_module_names() const {
    std::vector<std::string> names;
    names.reserve(loaded_modules_.size());
    for (const auto& m : loaded_modules_) names.push_back(m.name);
    std::sort(names.begin(), names.end());
    return names;
}

bool Device::load_code_object(const std::string& path, std::string* err) {
    if (!open_) {
        if (err) *err = "Runtime is not open";
        return false;
    }
    namespace fs = std::filesystem;
    const std::string stem = fs::path(path).stem().string();
    for (const auto& m : loaded_modules_) {
        if (m.name == stem) {
            return reload_hsaco(stem, err);
        }
    }
    const size_t ng = devices_.size();
    std::vector<KfdBuffer> staged_bufs(ng);
    std::vector<std::unordered_map<std::string, LoadedKernel>> staged_k(ng);
    for (size_t g = 0; g < ng; ++g) {
        if (!load_hsaco_staged(g, path, staged_bufs[g], staged_k[g], err)) {
            for (size_t j = 0; j < g; ++j) free_buffer(staged_bufs[j]);
            return false;
        }
    }
    LoadedModule mod;
    mod.name = stem;
    mod.path = path;
    mod.code_buffers = std::move(staged_bufs);
    if (!staged_k.empty()) {
        mod.kernel_names.reserve(staged_k[0].size());
        for (const auto& [kn, _] : staged_k[0]) mod.kernel_names.push_back(kn);
    }
    for (size_t g = 0; g < ng; ++g) {
        for (const auto& [kn, lk] : staged_k[g]) kernels_[g][kn] = lk;
    }
    loaded_modules_.push_back(std::move(mod));
    return true;
}

bool Device::reload_hsaco(const std::string& module_name, std::string* err) {
    if (!open_) {
        if (err) *err = "Runtime is not open";
        return false;
    }
    if (module_name.empty() || module_name == "all") {
        return reload_all_hsacos(err);
    }
    namespace fs = std::filesystem;
    std::string stem = fs::path(module_name).stem().string();
    if (stem.empty()) {
        if (err) *err = "Empty module name for reload_hsaco";
        return false;
    }
    // Drain all active AQL queues completely before swapping executable code BOs.
    const size_t ng = devices_.size();
    for (size_t g = 0; g < ng; ++g) {
        if (!wait_idle(g)) {
            if (err) *err = "Timed out draining AQL queue on GPU " + std::to_string(g) + " before hot-reload";
            return false;
        }
    }
    LoadedModule* existing = nullptr;
    for (auto& m : loaded_modules_) {
        if (m.name == stem) { existing = &m; break; }
    }
    std::string path;
    if (existing) {
        path = existing->path;
    } else if (!last_hsaco_dir_.empty()) {
        path = (fs::path(last_hsaco_dir_) / (stem + ".hsaco")).string();
    } else {
        if (err) *err = "Unknown module '" + stem + "' and no hsaco_dir recorded";
        return false;
    }
    // Stage and validate the new .hsaco onto all GPUs BEFORE unmapping old executable BOs.
    std::vector<KfdBuffer> staged_bufs(ng);
    std::vector<std::unordered_map<std::string, LoadedKernel>> staged_k(ng);
    for (size_t g = 0; g < ng; ++g) {
        if (!load_hsaco_staged(g, path, staged_bufs[g], staged_k[g], err)) {
            for (size_t j = 0; j < g; ++j) free_buffer(staged_bufs[j]);
            return false;
        }
    }
    std::vector<std::string> new_names;
    if (!staged_k.empty()) {
        new_names.reserve(staged_k[0].size());
        for (const auto& [kn, _] : staged_k[0]) new_names.push_back(kn);
    }
    if (existing) {
        for (size_t g = 0; g < ng; ++g) {
            for (const auto& old_kn : existing->kernel_names) kernels_[g].erase(old_kn);
            // Keep the replaced code BO mapped until close(): unmapping executable memory mid-process can make KFD
            // evict/preempt this process's queues, and a CWSR context save then enters the trap handler.
            if (g < existing->code_buffers.size()) code_buffers_.push_back(existing->code_buffers[g]);
        }
        existing->code_buffers = std::move(staged_bufs);
        existing->kernel_names = std::move(new_names);
    } else {
        LoadedModule mod;
        mod.name = stem;
        mod.path = path;
        mod.code_buffers = std::move(staged_bufs);
        mod.kernel_names = std::move(new_names);
        loaded_modules_.push_back(std::move(mod));
    }
    for (size_t g = 0; g < ng; ++g) {
        for (const auto& [kn, lk] : staged_k[g]) kernels_[g][kn] = lk;
    }
    ++reload_generation_;
    return true;
}

bool Device::reload_all_hsacos(std::string* err) {
    if (!open_) {
        if (err) *err = "Runtime is not open";
        return false;
    }
    if (loaded_modules_.empty()) {
        if (err) *err = "No loaded .hsaco modules to reload";
        return false;
    }
    std::vector<std::string> names;
    names.reserve(loaded_modules_.size());
    for (const auto& m : loaded_modules_) names.push_back(m.name);
    for (const auto& nm : names) {
        if (!reload_hsaco(nm, err)) return false;
    }
    return true;
}

void Device::close_dispatch_epoch() {
    if (!load_closed_) {
        load_names_ = std::move(dispatched_names_);
        load_closed_ = true;
    } else if (!dispatched_names_.empty()) {  // gaps between runs dispatch nothing; they are not epochs
        run_epochs_.push_back(std::move(dispatched_names_));
    }
    dispatched_names_.clear();
}

void Device::mark_dispatch_epoch() {
    if (record_dispatches_) close_dispatch_epoch();
}

bool Device::swap_code_dir(const std::string& dir, std::vector<std::string>* swapped, std::string* err) {
    namespace fs = std::filesystem;
    const auto slurp = [](const std::string& p, std::string* out) {
        std::ifstream f(p, std::ios::binary);
        if (!f) return false;
        out->assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
        return true;
    };
    if (!dispatch_log_valid_ || !record_dispatches_) {
        if (err) *err = "dispatches were not recorded (call record_dispatches(true) before loading)";
        return false;
    }
    close_dispatch_epoch();
    std::vector<std::pair<std::string, std::string>> plan;  // module name, new path
    for (const auto& m : loaded_modules_) {
        const std::string next = (fs::path(dir) / fs::path(m.path).filename()).string();
        std::string a, b;
        if (!slurp(m.path, &a) || !slurp(next, &b)) {
            if (err) *err = "cannot read " + m.path + " or " + next;
            return false;
        }
        if (a == b) continue;
        if (std::string why = swap_refusal(m.name, m.kernel_names, load_names_, run_epochs_); !why.empty()) {
            if (err) *err = why;
            return false;
        }
        plan.emplace_back(m.name, next);
    }
    for (const auto& [name, next] : plan) {
        for (auto& m : loaded_modules_)
            if (m.name == name) m.path = next;
        if (!reload_hsaco(name, err)) return false;
        if (swapped) swapped->push_back(name);
    }
    run_epochs_.clear();  // the next arm is judged on its own runs
    return true;
}

bool Device::load_hsaco_dir(const std::string& hsaco_dir, std::string* err) {
    namespace fs = std::filesystem;
    const std::string dir = resolve_hsaco_dir(hsaco_dir);
    last_hsaco_dir_ = dir;
    const char* required[] = {
        "vj_kfd_base.hsaco",
        "vj_quant_ops.hsaco",
        "vj_kv_flash_ops.hsaco",
        "vj_ssm_neumann_ops.hsaco",
        "vegajet_megakernel_vm.hsaco",
    };
    for (const char* f : required) {
        const fs::path p = fs::path(dir) / f;
        if (!load_code_object(p.string(), err)) return false;
    }
    // Optional modules: loaded (and gated) when present, so builds without them keep working.
    const char* optional[] = {
        "vj_kvq.hsaco",
        "vj_ornith_gqa_kvq.hsaco",
        "vj_ornith_l4.hsaco",
        "vj_ornith_ar.hsaco",
        "vj_ornith_gemm.hsaco",
        "vj_sub4_dot8.hsaco",
        "vj_milo.hsaco",
        "vj_ornith_attn.hsaco",
        "vj_ornith_gdn_sv8.hsaco",
        "vj_ornith_moe.hsaco",
        "vj_acceptmoe_plain.hsaco",
        "vj_ornith_router_s240.hsaco",
        "vj_ornith_moe_m1.hsaco",
        "vj_ornith_vocab.hsaco",
        "vj_ornith_ops.hsaco",
        "vj_moe_dot8.hsaco",
        "vj_verify_moe.hsaco",
        "vj_prefill_fa2.hsaco",
        "vj_prefill_gemm.hsaco",
        // Combined FA2 + 128-WG GDN sequence object (seq_* kernel names, so it never shadows the per-mixer
        // objects). The standalone W4A8 GEMM is loaded below only when its lever is armed.
        "vj_prefill_seq.hsaco",
        "vj_prefill_dot8.hsaco",
        "vj_prefill_dot8_fwht.hsaco",
        "vj_prefill_moe_iq_lds.hsaco",
        "vj_prefill_gdn.hsaco",
        "vj_moe_down_grouped.hsaco",
        "vj_spec_flash.hsaco",
        "vj_spec_gdn.hsaco",
        "vj_gdn_treewy.hsaco",
        // Eq3 low-rank differential GDN tree (ops/kernels/vj_vm_spec_ops.hip): tree conv pre-pass + frozen-root
        // verify + deferred commit. Loaded only when the build produced it; the VM resolves the three kernels but
        // launches them only under VEGAJET_EQ3_GDN=1.
        "vj_vm_spec_ops.hsaco",
        "vj_gdn_wire_pack.hsaco",
        "vj_dflash2.hsaco",
        "vj_ornith_super.hsaco",
        "vj_ornith_mega.hsaco",
        // Opt-in super-kernel build with AR tile tags / DN_K4 (kernel names suffixed _x).
        "vj_ornith_super_x.hsaco",
        // Lean production twin of the _x source (kernels suffixed _l; VEGAJET_SUPER_X=1).
        "vj_ornith_super_l.hsaco",
        // Sealed Q8/Q4 Split-KV attention pair; host contract in ops/flash_decode_splitkv_launch.hpp.
        "vj_flash_decode_splitkv.hsaco",
        // Normal-engine Q/KV wire producers + epilogue for that pair (ops/wire_normal_launch.hpp).
        "vj_wire_normal.hsaco",
        // Sealed hot-expert cache refill + hit set (host contract: core/moe_lru_sealed.hpp). Loaded and
        // gated only when the build produced it; the production runner does not dispatch it.
        "vj_moe_lru_refill_dot8.hsaco",
        // Opt-in Q4 LM head (VEGAJET_HEAD_Q4=1).
        "vj_w75_vocab_q4a8.hsaco",
    };
    for (const char* f : optional) {
        const fs::path p = fs::path(dir) / f;
        std::error_code ec;
        if (fs::exists(p, ec)) {
            if (!load_code_object(p.string(), err)) return false;
        }
    }
    // VEGAJET_PREFILL_W4A8: the standalone double-buffered W4A8 GEMM is armed only on request, so a default run
    // does not pay for its code object. The dispatch site in the Ornith engine is oracle-frozen; this loader gate
    // is the runtime half that lives outside the frozen file.
    if (vegajet::toggles::prefill_w4a8()) {
        const fs::path p = fs::path(dir) / "vj_prefill_w4a8.hsaco";
        std::error_code ec;
        if (fs::exists(p, ec) && !load_code_object(p.string(), err)) return false;
    }
    return true;
}

bool Device::load_hsaco(size_t gpu_idx, const std::string& hsaco_path, std::string* err) {
    KfdBuffer cbuf{};
    std::unordered_map<std::string, LoadedKernel> staged;
    if (!load_hsaco_staged(gpu_idx, hsaco_path, cbuf, staged, err)) return false;
    for (const auto& [kn, lk] : staged) kernels_[gpu_idx][kn] = lk;
    code_buffers_.push_back(cbuf);
    return true;
}

bool Device::load_hsaco_staged(size_t gpu_idx, const std::string& hsaco_path,
                                KfdBuffer& out_buf,
                                std::unordered_map<std::string, LoadedKernel>& out_kernels,
                                std::string* err) {
    out_buf = KfdBuffer{};
    out_kernels.clear();
    std::ifstream ifs(hsaco_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        if (err) *err = "Cannot open .hsaco: " + hsaco_path;
        return false;
    }
    const size_t fsize = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> elf(fsize);
    ifs.read(reinterpret_cast<char*>(elf.data()), static_cast<std::streamsize>(fsize));

    if (fsize < sizeof(Elf64_Ehdr) || std::memcmp(elf.data(), ELFMAG, SELFMAG) != 0) {
        if (err) *err = hsaco_path + " is not a valid unbundled ELF .hsaco";
        return false;
    }
    // VJ-107: fail before GPU allocation, including initial load and staged reload.
    std::string spill_reason;
    if (!gate::validate_load_no_spill(elf.data(), elf.size(), &spill_reason)) {
        if (err) *err = "FATAL: zero-spill preflight: " + spill_reason;
        return false;
    }
    if (!spill_reason.empty())
        std::fprintf(stderr, "WARNING: VJ_ALLOW_SPILLS=1: %s\n", spill_reason.c_str());
    const auto* ehdr  = reinterpret_cast<const Elf64_Ehdr*>(elf.data());
    const auto* phdrs = reinterpret_cast<const Elf64_Phdr*>(elf.data() + ehdr->e_phoff);

    uint64_t min_vaddr = UINT64_MAX, max_vaddr = 0;
    for (uint16_t i = 0; i < ehdr->e_phnum; ++i) {
        if (phdrs[i].p_type != PT_LOAD) continue;
        if (phdrs[i].p_vaddr < min_vaddr) min_vaddr = phdrs[i].p_vaddr;
        if (phdrs[i].p_vaddr + phdrs[i].p_memsz > max_vaddr) max_vaddr = phdrs[i].p_vaddr + phdrs[i].p_memsz;
    }
    if (min_vaddr >= max_vaddr) {
        if (err) *err = hsaco_path + " has no PT_LOAD segments";
        return false;
    }

    const uint64_t image_size = align_up(max_vaddr - min_vaddr, 4096ULL);
    // 2 MiB VA alignment enforces amdgpu.vm_fragment_size=9 fragment isolation for executable code BOs.
    const uint64_t code_va = reserve_va(image_size, 0x200000ULL);
    if (!code_va) { if (err) *err = "GPUVM VA exhausted loading " + hsaco_path; return false; }

    kfd_ioctl_alloc_memory_of_gpu_args cargs{};
    cargs.va_addr = code_va;
    cargs.size    = image_size;
    cargs.gpu_id  = devices_[gpu_idx].gpu_id;
    cargs.flags   = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &cargs) != 0) {
        if (err) *err = "GTT code alloc failed for " + hsaco_path;
        return false;
    }
    KfdBuffer cbuf{};
    cbuf.va           = cargs.va_addr;
    cbuf.size         = image_size;
    cbuf.handle       = cargs.handle;
    cbuf.owner_gpu_id = cargs.gpu_id;
    cbuf.flags        = cargs.flags;
    void* mapped = mmap(nullptr, image_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                        devices_[gpu_idx].drm_fd, static_cast<off_t>(cargs.mmap_offset));
    if (mapped == MAP_FAILED) { free_buffer(cbuf); if (err) *err = "mmap(code GTT) failed"; return false; }
    cbuf.host_ptr = mapped;
    if (!map_to_gpus(cbuf, {devices_[gpu_idx].gpu_id})) { free_buffer(cbuf); if (err) *err = "map_to_gpus(code) failed"; return false; }

    std::memset(cbuf.host_ptr, 0, image_size);
    for (uint16_t i = 0; i < ehdr->e_phnum; ++i) {
        if (phdrs[i].p_type != PT_LOAD) continue;
        std::memcpy(reinterpret_cast<uint8_t*>(cbuf.host_ptr) + (phdrs[i].p_vaddr - min_vaddr),
                    elf.data() + phdrs[i].p_offset, phdrs[i].p_filesz);
    }

    // Parse .symtab/.dynsym + AMDGPU MessagePack NT_AMDGPU_METADATA (.amdhsa.kernels)
    const auto* shdrs = reinterpret_cast<const Elf64_Shdr*>(elf.data() + ehdr->e_shoff);
    std::unordered_map<std::string, uint32_t> vgprs, sgprs;
    std::unordered_map<std::string, uint64_t> kd_vaddrs;
    const auto fn_sizes = gate::elf_function_sizes(elf.data(), elf.size());

    struct MsgPackKernelMeta {
        uint32_t vgpr_count = 0, sgpr_count = 0, group_seg = 0, priv_seg = 0, wavefront = 64, max_wg = 256;
        uint32_t vgpr_spill_count = 0, sgpr_spill_count = 0;
        bool valid = false;
    };
    std::unordered_map<std::string, MsgPackKernelMeta> mp_meta;

    struct MpReader {
        const uint8_t* p;
        size_t len, pos = 0;
        bool ok() const { return pos < len; }
        uint8_t u8() { return (pos < len) ? p[pos++] : 0; }
        uint16_t be16() { uint16_t a = u8(), b = u8(); return static_cast<uint16_t>((a << 8) | b); }
        uint32_t be32() { uint32_t a = be16(), b = be16(); return (a << 16) | b; }
        uint64_t be64() { uint64_t a = be32(), b = be32(); return (a << 32) | b; }
        bool read_str(std::string& out) {
            if (!ok()) return false;
            uint8_t b = u8(); size_t n = 0;
            if ((b & 0xE0u) == 0xA0u) n = b & 0x1Fu;
            else if (b == 0xD9u) n = u8();
            else if (b == 0xDAu) n = be16();
            else if (b == 0xDBu) n = be32();
            else return false;
            if (pos + n > len) { pos = len; return false; }
            out.assign(reinterpret_cast<const char*>(p + pos), n);
            pos += n;
            return true;
        }
        bool read_uint(uint64_t& out) {
            if (!ok()) return false;
            uint8_t b = p[pos];
            if ((b & 0x80u) == 0u) { pos++; out = b; return true; }
            if (b == 0xCCu) { pos++; out = u8(); return true; }
            if (b == 0xCDu) { pos++; out = be16(); return true; }
            if (b == 0xCEu) { pos++; out = be32(); return true; }
            if (b == 0xCFu) { pos++; out = be64(); return true; }
            if (b == 0xD0u) { pos++; out = static_cast<uint64_t>(static_cast<int8_t>(u8())); return true; }
            if (b == 0xD1u) { pos++; out = static_cast<uint64_t>(static_cast<int16_t>(be16())); return true; }
            if (b == 0xD2u) { pos++; out = static_cast<uint64_t>(static_cast<int32_t>(be32())); return true; }
            if (b == 0xD3u) { pos++; out = be64(); return true; }
            return false;
        }
        bool read_map_len(size_t& n) {
            if (!ok()) return false;
            uint8_t b = u8();
            if ((b & 0xF0u) == 0x80u) { n = b & 0x0Fu; return true; }
            if (b == 0xDEu) { n = be16(); return true; }
            if (b == 0xDFu) { n = be32(); return true; }
            return false;
        }
        bool read_arr_len(size_t& n) {
            if (!ok()) return false;
            uint8_t b = u8();
            if ((b & 0xF0u) == 0x90u) { n = b & 0x0Fu; return true; }
            if (b == 0xDCu) { n = be16(); return true; }
            if (b == 0xDDu) { n = be32(); return true; }
            return false;
        }
        void skip() {
            if (!ok()) return;
            uint8_t b = u8();
            if ((b & 0x80u) == 0u || (b & 0xE0u) == 0xE0u) return;
            if ((b & 0xE0u) == 0xA0u) { pos = std::min(len, pos + (b & 0x1Fu)); return; }
            if ((b & 0xF0u) == 0x90u) { for (size_t i = 0, n = b & 0x0Fu; i < n && ok(); ++i) skip(); return; }
            if ((b & 0xF0u) == 0x80u) { for (size_t i = 0, n = b & 0x0Fu; i < n && ok(); ++i) { skip(); skip(); } return; }
            switch (b) {
                case 0xC0u: case 0xC2u: case 0xC3u: return;
                case 0xC4u: case 0xD9u: pos = std::min(len, pos + u8()); return;
                case 0xC5u: case 0xDAu: pos = std::min(len, pos + be16()); return;
                case 0xC6u: case 0xDBu: pos = std::min(len, pos + be32()); return;
                case 0xCAu: case 0xCEu: case 0xD2u: pos = std::min(len, pos + 4u); return;
                case 0xCBu: case 0xCFu: case 0xD3u: pos = std::min(len, pos + 8u); return;
                case 0xCCu: case 0xD0u: pos = std::min(len, pos + 1u); return;
                case 0xCDu: case 0xD1u: pos = std::min(len, pos + 2u); return;
                case 0xDCu: { for (size_t i = 0, n = be16(); i < n && ok(); ++i) skip(); return; }
                case 0xDDu: { for (size_t i = 0, n = be32(); i < n && ok(); ++i) skip(); return; }
                case 0xDEu: { for (size_t i = 0, n = be16(); i < n && ok(); ++i) { skip(); skip(); } return; }
                case 0xDFu: { for (size_t i = 0, n = be32(); i < n && ok(); ++i) { skip(); skip(); } return; }
                default: pos = len; return;
            }
        }
    };

    auto parse_amdhsa_note = [&](const uint8_t* ndata, size_t nlen) {
        size_t off = 0;
        while (off + 12u <= nlen) {
            uint32_t namesz = 0, descsz = 0, ntype = 0;
            std::memcpy(&namesz, ndata + off + 0u, 4);
            std::memcpy(&descsz, ndata + off + 4u, 4);
            std::memcpy(&ntype,  ndata + off + 8u, 4);
            const size_t name_off = off + 12u;
            const size_t desc_off = name_off + align_up(namesz, 4ULL);
            const size_t next_off = desc_off + align_up(descsz, 4ULL);
            if (next_off > nlen) break;
            if (ntype == 32u && namesz >= 6u && std::memcmp(ndata + name_off, "AMDGPU", 6) == 0) {
                MpReader r{ndata + desc_off, descsz, 0};
                size_t top_n = 0;
                if (r.read_map_len(top_n)) {
                    for (size_t ti = 0; ti < top_n && r.ok(); ++ti) {
                        std::string tkey;
                        if (!r.read_str(tkey)) break;
                        if (tkey == "amdhsa.kernels") {
                            size_t kn = 0;
                            if (!r.read_arr_len(kn)) break;
                            for (size_t ki = 0; ki < kn && r.ok(); ++ki) {
                                size_t fn = 0;
                                if (!r.read_map_len(fn)) break;
                                std::string kname, ksym;
                                MsgPackKernelMeta km{};
                                km.valid = true;
                                for (size_t fi = 0; fi < fn && r.ok(); ++fi) {
                                    std::string fk;
                                    if (!r.read_str(fk)) break;
                                    uint64_t uv = 0;
                                    if (fk == ".name") { (void) r.read_str(kname); }
                                    else if (fk == ".symbol") { (void) r.read_str(ksym); }
                                    else if (fk == ".vgpr_count" && r.read_uint(uv)) { km.vgpr_count = static_cast<uint32_t>(uv); }
                                    else if (fk == ".sgpr_count" && r.read_uint(uv)) { km.sgpr_count = static_cast<uint32_t>(uv); }
                                    else if (fk == ".group_segment_fixed_size" && r.read_uint(uv)) { km.group_seg = static_cast<uint32_t>(uv); }
                                    else if (fk == ".private_segment_fixed_size" && r.read_uint(uv)) { km.priv_seg = static_cast<uint32_t>(uv); }
                                    else if (fk == ".wavefront_size" && r.read_uint(uv)) { km.wavefront = static_cast<uint32_t>(uv); }
                                    else if (fk == ".max_flat_workgroup_size" && r.read_uint(uv)) { km.max_wg = static_cast<uint32_t>(uv); }
                                    else if (fk == ".vgpr_spill_count" && r.read_uint(uv)) { km.vgpr_spill_count = static_cast<uint32_t>(uv); }
                                    else if (fk == ".sgpr_spill_count" && r.read_uint(uv)) { km.sgpr_spill_count = static_cast<uint32_t>(uv); }
                                    else { r.skip(); }
                                }
                                if (kname.empty() && ksym.size() > 3 && ksym.compare(ksym.size() - 3, 3, ".kd") == 0) {
                                    kname = ksym.substr(0, ksym.size() - 3);
                                }
                                if (!kname.empty()) mp_meta[kname] = km;
                            }
                        } else {
                            r.skip();
                        }
                    }
                }
            }
            off = next_off;
        }
    };

    for (uint16_t i = 0; i < ehdr->e_shnum; ++i) {
        if (shdrs[i].sh_type == SHT_NOTE && shdrs[i].sh_offset + shdrs[i].sh_size <= fsize) {
            parse_amdhsa_note(elf.data() + shdrs[i].sh_offset, shdrs[i].sh_size);
        }
        if (shdrs[i].sh_type != SHT_SYMTAB && shdrs[i].sh_type != SHT_DYNSYM) continue;
        const auto* syms = reinterpret_cast<const Elf64_Sym*>(elf.data() + shdrs[i].sh_offset);
        const size_t nsyms = shdrs[i].sh_size / sizeof(Elf64_Sym);
        const char* strtab = reinterpret_cast<const char*>(elf.data() + shdrs[shdrs[i].sh_link].sh_offset);
        for (size_t s = 0; s < nsyms; ++s) {
            std::string sname = strtab + syms[s].st_name;
            if (sname.size() > 3 && sname.compare(sname.size() - 3, 3, ".kd") == 0) {
                kd_vaddrs[sname.substr(0, sname.size() - 3)] = syms[s].st_value;
            } else if (sname.size() > 9 && sname.compare(sname.size() - 9, 9, ".num_vgpr") == 0) {
                vgprs[sname.substr(0, sname.size() - 9)] = static_cast<uint32_t>(syms[s].st_value);
            } else if (sname.size() > 14 && sname.compare(sname.size() - 14, 14, ".numbered_sgpr") == 0) {
                sgprs[sname.substr(0, sname.size() - 14)] = static_cast<uint32_t>(syms[s].st_value);
            }
        }
    }

    for (const auto& [kname, vaddr] : kd_vaddrs) {
        const uint64_t off = vaddr - min_vaddr;
        const auto* kd = reinterpret_cast<const KernelDescriptor*>(reinterpret_cast<const uint8_t*>(cbuf.host_ptr) + off);
        LoadedKernel lk;
        lk.name = kname;
        lk.kd_gpu_va = cbuf.va + off;
        lk.group_segment_fixed_size   = kd->group_segment_fixed_size;
        lk.private_segment_fixed_size = kd->private_segment_fixed_size;
        lk.kernarg_size               = kd->kernarg_size;
        lk.vgpr_count                 = vgprs.count(kname) ? vgprs[kname] : 0;
        lk.sgpr_count                 = sgprs.count(kname) ? sgprs[kname] : 0;
        if (mp_meta.count(kname) && mp_meta[kname].valid) {
            const auto& km = mp_meta[kname];
            if (km.vgpr_count > 0u) lk.vgpr_count = km.vgpr_count;
            if (km.sgpr_count > 0u) lk.sgpr_count = km.sgpr_count;
            lk.group_segment_fixed_size   = km.group_seg;
            lk.private_segment_fixed_size = std::max(lk.private_segment_fixed_size, km.priv_seg);
            lk.vgpr_spill_count = km.vgpr_spill_count;
            lk.sgpr_spill_count = km.sgpr_spill_count;
            if (km.wavefront > 0u) lk.wavefront_size = km.wavefront;
            if (km.max_wg > 0u) lk.max_flat_workgroup_size = km.max_wg;
            lk.from_msgpack_note = true;
        }
        // HARD RUNTIME GATE (same table as the build gate): 0 B spill, 0 SGPR spills, VGPR class limit,
        // code < 24576 B. VJ_ALLOW_SPILLS waives only the scratch/VGPR-spill counts, never the SGPR one.
        {
            std::string why;
            const auto fs = fn_sizes.find(kname);
            const gate::GateResult gr = (fs == fn_sizes.end())
                ? (why = "kernel '" + kname + "': no function symbol (cannot check code size)", gate::GateResult::Fail)
                : (lk.vgpr_count == 0u)
                ? (why = "kernel '" + kname + "': no vgpr_count metadata (cannot check occupancy)", gate::GateResult::Fail)
                : gate::evaluate(gate::find_entry(kname), kname, lk.vgpr_count,
                                 gate::allow_spills() ? 0u : lk.sgpr_spill_count,
                                 gate::allow_spills() ? 0u : lk.private_segment_fixed_size, fs->second, &why);
            if (gr == gate::GateResult::Fail) {
                if (err) *err = "FATAL: code-object gate: " + why + " in " + hsaco_path;
                free_buffer(cbuf);
                return false;
            }
        }
        const uint32_t vgpr_alloc = static_cast<uint32_t>(align_up(std::max<uint32_t>(4u, lk.vgpr_count), 4ULL));
        const uint32_t sgpr_alloc = static_cast<uint32_t>(align_up(std::max<uint32_t>(16u, lk.sgpr_count + 6u), 16ULL));
        lk.resident_waves_per_simd = std::min<uint32_t>(10u, std::min<uint32_t>(256u / vgpr_alloc, 800u / sgpr_alloc));
        out_kernels[kname] = lk;
    }

    if (kd_vaddrs.empty()) {
        if (err) *err = "No .kd kernel descriptors found in " + hsaco_path;
        free_buffer(cbuf);
        return false;
    }
    out_buf = cbuf;
    return true;
}

const LoadedKernel* Device::get_kernel(size_t gpu_idx, const std::string& name) const {
    if (gpu_idx >= kernels_.size()) return nullptr;
    auto it = kernels_[gpu_idx].find(name);
    return (it == kernels_[gpu_idx].end()) ? nullptr : &it->second;
}

bool Device::enqueue_kernel(size_t gpu_idx, const LoadedKernel& kernel,
                             uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                             uint32_t block_x, uint32_t block_y, uint32_t block_z,
                             const void* kernargs, size_t kernarg_bytes,
                             bool barrier, uint32_t dynamic_lds_bytes) {
    if (gpu_idx >= active_compute_ranks_) return false;
    if (record_dispatches_) dispatched_names_.insert(kernel.name);
    if (dlog_fd_ >= 0)
        dprintf(dlog_fd_, "E rank=%zu seq=%llu kernel=%s grid=%ux%ux%u block=%ux%ux%u kernarg=%zu barrier=%d\n", gpu_idx,
                static_cast<unsigned long long>(++dlog_seq_), kernel.name.c_str(), grid_x, grid_y, grid_z, block_x, block_y, block_z,
                kernarg_bytes, barrier ? 1 : 0);
    auto& q = queues_[gpu_idx];
    const size_t hidden_off = align_up(kernarg_bytes, 8ULL);
    const size_t total_ka   = std::max<size_t>(hidden_off + 256, kernel.kernarg_size);
    if (total_ka > 512) return false;

    if (q.kernarg_slot >= 2048u) {
        std::fprintf(stderr, "[vegajet::kfd] rank %zu exhausted %u kernarg slots: read=%llu fence_end=%llu next=%llu\n",
                     gpu_idx, q.kernarg_slot, static_cast<unsigned long long>(__atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE)),
                     static_cast<unsigned long long>(q.kernarg_fence_end), static_cast<unsigned long long>(q.next_write_idx));
        return false; // never wait for a peer whose dispatch has not yet been enqueued
    }
    const uint32_t kslot = q.kernarg_slot++;
    uint8_t* ka_dst_host = reinterpret_cast<uint8_t*>(q.kernarg_host) + static_cast<size_t>(kslot) * 512ULL;
    const uint64_t ka_dst_va = q.kernarg_va + static_cast<uint64_t>(kslot) * 512ULL;

    std::memset(ka_dst_host, 0, total_ka);
    if (kernargs && kernarg_bytes > 0) std::memcpy(ka_dst_host, kernargs, kernarg_bytes);
    struct AmdhsaImplicitKernargsV5 {
        uint32_t block_count_x, block_count_y, block_count_z;
        uint16_t group_size_x, group_size_y, group_size_z;
        uint16_t remainder_x, remainder_y, remainder_z;
        uint8_t  reserved0[16];
        uint64_t global_offset_x, global_offset_y, global_offset_z;
        uint16_t grid_dims;
    };
    AmdhsaImplicitKernargsV5 imp{};
    imp.block_count_x = (block_x > 0) ? (grid_x / block_x) : 1u;
    imp.block_count_y = (block_y > 0) ? (grid_y / block_y) : 1u;
    imp.block_count_z = (block_z > 0) ? (grid_z / block_z) : 1u;
    imp.group_size_x  = static_cast<uint16_t>(block_x);
    imp.group_size_y  = static_cast<uint16_t>(block_y);
    imp.group_size_z  = static_cast<uint16_t>(block_z);
    imp.remainder_x   = (block_x > 0) ? static_cast<uint16_t>(grid_x % block_x) : 0u;
    imp.remainder_y   = (block_y > 0) ? static_cast<uint16_t>(grid_y % block_y) : 0u;
    imp.remainder_z   = (block_z > 0) ? static_cast<uint16_t>(grid_z % block_z) : 0u;
    imp.grid_dims     = 3u;
    std::memcpy(ka_dst_host + hidden_off, &imp, sizeof(imp));

    if (!aql_wait_space(q, 2u, 5000000ULL)) return false;

    const uint64_t idx  = q.next_write_idx++;
    const uint32_t slot = static_cast<uint32_t>(idx % q.ring_packets);
    auto* pkt = reinterpret_cast<AqlDispatchPacket*>(q.ring_buf.host_ptr) + slot;

    pkt->setup                = 3;
    pkt->workgroup_size_x     = static_cast<uint16_t>(block_x);
    pkt->workgroup_size_y     = static_cast<uint16_t>(block_y);
    pkt->workgroup_size_z     = static_cast<uint16_t>(block_z);
    pkt->reserved0            = 0;
    pkt->grid_size_x          = grid_x;
    pkt->grid_size_y          = grid_y;
    pkt->grid_size_z          = grid_z;
    pkt->private_segment_size = kernel.private_segment_fixed_size;
    pkt->group_segment_size   = kernel.group_segment_fixed_size + dynamic_lds_bytes;
    pkt->kernel_object        = kernel.kd_gpu_va;
    pkt->kernarg_address      = ka_dst_va;
    pkt->reserved2            = 0;
    pkt->completion_signal = 0;

    const uint16_t hdr = make_aql_header(kPacketTypeKernelDispatch, barrier, kFenceScopeAgent, kFenceScopeAgent);
    aql_publish_header(&pkt->header, hdr);
    return true;
}

bool Device::submit_batch(size_t gpu_idx) {
    if (g_vj_drain_requested) {
        // Exit only at a step boundary: with TP=2 a rank-0 batch already in flight spins on peer flags that only
        // rank 1's batch writes, so exiting mid-step would leave waves resident. Defer until every queue is idle.
        bool idle = true;
        for (const auto& oq : queues_) idle = idle && __atomic_load_n(&oq.completion_sig->value, __ATOMIC_ACQUIRE) == 0;
        if (idle) {
            std::fprintf(stderr, "[vegajet::kfd] stop signal: all queues idle, exiting\n");
            std::_Exit(130);
        }
    }
    if (gpu_idx >= active_compute_ranks_) return false;
    auto& q = queues_[gpu_idx];
    if (dlog_fd_ >= 0) dprintf(dlog_fd_, "S rank=%zu upto_seq=%llu\n", gpu_idx, static_cast<unsigned long long>(dlog_seq_));
    if (!aql_wait_space(q, 1u, 5000000ULL)) return false;
    if (__atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE) != 0) {
        std::fprintf(stderr, "[vegajet::kfd] rank %zu cannot rearm an outstanding batch signal\n", gpu_idx);
        return false;
    }
    __atomic_store_n(&q.completion_sig->value, 1LL, __ATOMIC_RELEASE);

    const uint64_t idx  = q.next_write_idx++;
    const uint32_t slot = static_cast<uint32_t>(idx % q.ring_packets);
    auto* raw   = reinterpret_cast<uint64_t*>(reinterpret_cast<AqlDispatchPacket*>(q.ring_buf.host_ptr) + slot);
    auto* raw16 = reinterpret_cast<uint16_t*>(raw);
    raw16[1] = 0; raw16[2] = 0; raw16[3] = 0;
    for (int i = 1; i < 7; ++i) raw[i] = 0;
    raw[7] = q.rw_ptr_buf.va + 0x200;

    const uint16_t hdr = make_aql_header(kPacketTypeBarrierAnd, true, kFenceScopeSystem, kFenceScopeSystem);
    aql_publish_header(&raw16[0], hdr);

    if (!aql_publish_packets(q)) return false;
    q.kernarg_fence_end = q.next_write_idx;
    return true;
}

void Device::ring_doorbell(size_t gpu_idx) {
    if (gpu_idx >= active_compute_ranks_) return;
    auto& q = queues_[gpu_idx];
    (void)aql_publish_packets(q);
}

bool Device::dispatch_async(size_t gpu_idx, const LoadedKernel& kernel,
                             uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                             uint32_t block_x, uint32_t block_y, uint32_t block_z,
                             const void* kernargs, size_t kernarg_bytes,
                             uint32_t dynamic_lds_bytes) {
    if (!enqueue_kernel(gpu_idx, kernel, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                        kernargs, kernarg_bytes, true, dynamic_lds_bytes)) return false;
    return submit_batch(gpu_idx);
}

bool Device::wait_idle(size_t gpu_idx, uint64_t timeout_us) {
    if (!open_ || gpu_idx >= queues_.size() || queues_[gpu_idx].activation_failed) return false;
    auto& q = queues_[gpu_idx];
    if (!q.queue_active) return true;
    if (!aql_wait_completion(q, timeout_us)) {
        std::fprintf(stderr, "[vegajet::kfd] completion failed GPU %zu (sig=%lld rptr=%llu wptr=%llu)\n", gpu_idx,
                     static_cast<long long>(__atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE)),
                     static_cast<unsigned long long>(__atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE)),
                     static_cast<unsigned long long>(__atomic_load_n(q.write_ptr, __ATOMIC_ACQUIRE)));
        return false;
    }
    if (dlog_fd_ >= 0) dprintf(dlog_fd_, "K rank=%zu slots=%u read=%llu fence_end=%llu next=%llu\n",
        gpu_idx, q.kernarg_slot, static_cast<unsigned long long>(__atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE)),
        static_cast<unsigned long long>(q.kernarg_fence_end), static_cast<unsigned long long>(q.next_write_idx));
    // Only one submitted barrier can own this signal. Its completion retires prior kernargs;
    // the CP read pointer can still point at the barrier itself. Never recycle a newer enqueue.
    if (q.kernarg_fence_end != 0 && q.kernarg_fence_end == q.next_write_idx &&
        __atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE) == 0)
        q.kernarg_slot = 0;
    if (dlog_fd_ >= 0) dprintf(dlog_fd_, "C rank=%zu upto_seq=%llu\n", gpu_idx, static_cast<unsigned long long>(dlog_seq_));
    return true;
}

bool Device::dispatch_sync(size_t gpu_idx, const LoadedKernel& kernel,
                            uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                            uint32_t block_x, uint32_t block_y, uint32_t block_z,
                            const void* kernargs, size_t kernarg_bytes,
                            uint32_t dynamic_lds_bytes) {
    if (!dispatch_async(gpu_idx, kernel, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                        kernargs, kernarg_bytes, dynamic_lds_bytes)) return false;
    return wait_idle(gpu_idx);
}

bool Device::upload_to_vram(size_t gpu_idx, uint64_t dst_vram_va, const void* src, size_t bytes) {
    const auto* k = get_kernel(gpu_idx, "kfd_memcpy_u32");
    if (!k || gpu_idx >= num_gpus()) return false;
    // Partition host_pinned_arena_ into per-GPU disjoint slices so multi-rank TP uploads run in parallel safely.
    const size_t ng = std::max<size_t>(num_gpus(), 1);
    const size_t per_gpu = (host_pinned_arena_.size / ng) & ~4095ULL;
    const size_t base_off = gpu_idx * per_gpu;
    const size_t chunk_cap = std::min<size_t>(per_gpu, 4ULL * 1024ULL * 1024ULL);
    if (chunk_cap == 0) return false;
    auto* hp = reinterpret_cast<uint8_t*>(host_pinned_arena_.host_ptr) + base_off;
    const uint64_t hva = host_pinned_arena_.va + base_off;
    const auto* src_b = reinterpret_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min(bytes - done, chunk_cap);
        std::memcpy(hp, src_b + done, chunk);
        struct { uint64_t dst, src, n_u32; } ka{dst_vram_va + done, hva, (chunk + 3u) / 4u};
        const uint32_t grid = static_cast<uint32_t>(((ka.n_u32 + 255u) / 256u) * 256u);
        if (!dispatch_sync(gpu_idx, *k, grid, 1, 1, 256, 1, 1, &ka, sizeof(ka))) return false;
        done += chunk;
    }
    return true;
}

bool Device::download_from_vram(size_t gpu_idx, void* dst, uint64_t src_vram_va, size_t bytes) {
    const auto* k = get_kernel(gpu_idx, "kfd_memcpy_u32");
    if (!k || gpu_idx >= num_gpus()) return false;
    const size_t ng = std::max<size_t>(num_gpus(), 1);
    const size_t per_gpu = (host_pinned_arena_.size / ng) & ~4095ULL;
    const size_t base_off = gpu_idx * per_gpu;
    const size_t chunk_cap = std::min<size_t>(per_gpu, 4ULL * 1024ULL * 1024ULL);
    if (chunk_cap == 0) return false;
    const auto* hp = reinterpret_cast<const uint8_t*>(host_pinned_arena_.host_ptr) + base_off;
    const uint64_t hva = host_pinned_arena_.va + base_off;
    auto* dst_b = reinterpret_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min(bytes - done, chunk_cap);
        struct { uint64_t dst, src, n_u32; } ka{hva, src_vram_va + done, (chunk + 3u) / 4u};
        const uint32_t grid = static_cast<uint32_t>(((ka.n_u32 + 255u) / 256u) * 256u);
        if (!dispatch_sync(gpu_idx, *k, grid, 1, 1, 256, 1, 1, &ka, sizeof(ka))) return false;
        std::memcpy(dst_b + done, hp, chunk);
        done += chunk;
    }
    return true;
}



// ---- SDMA copy engine ---------------------------------------------------------------------------------------
// Everything below drives the byte ring core/sdma_packets.hpp encodes. A transaction is written into the ring
// (packets + one fence packet), then published in order: wptr (bytes), then the doorbell, then the host polls
// the fence word of the slot it used. Every transaction waits for its fence before returning, so the ring holds
// at most one transaction at a time, `write_cursor` only ever trails by the in-flight transaction and the
// page-split staging below can reuse its single bounce buffer without waiting on earlier work.

const std::string& Device::sdma_unavailable_reason() const {
    static const std::string kNoAttempt = "no SDMA queue yet (created on the first sdma_copy)";
    if (sdma_errors_.empty() || sdma_.empty()) return kNoAttempt;
    if (!sdma_errors_[0].empty()) return sdma_errors_[0];
    return kNoAttempt;
}

Device::SdmaInfo Device::sdma_info(size_t gpu_idx) const {
    SdmaInfo info;
    if (gpu_idx >= sdma_.size()) {
        info.error = "GPU index " + std::to_string(gpu_idx) + " out of range";
        return info;
    }
    const auto& q = sdma_[gpu_idx];
    info.created = q.queue_active;
    info.ring_bytes = q.ring_bytes;
    info.max_packet = q.max_packet;
    info.fence_slots = kSdmaFenceSlots;
    info.copies = q.copies;
    info.copy_bytes = q.copy_bytes;
    if (!q.queue_active && gpu_idx < sdma_errors_.size()) info.error = sdma_errors_[gpu_idx];
    return info;
}

bool Device::sdma_squash(size_t gpu_idx, uint64_t dst_va, uint64_t src_va, uint64_t bytes, const void* src_host,
                         void* dst_host, std::string* err) {
    (void) src_host;
    (void) dst_host; // every runtime mapping the engine touches is uncached USERPTR or VRAM: no host flush
    auto& q = sdma_[gpu_idx];
    auto fail = [&](const std::string& why) {
        if (err) *err = why;
        return false;
    };
    if (bytes == 0) return true;
    if (bytes > sdma::max_submission_bytes(q.ring_bytes))
        return fail("SDMA submission of " + std::to_string(bytes) + " bytes exceeds the ring");
    // One submission at a time (the caller waits on its fence), so the ring is drained here: the whole
    // submission fits without checking rptr.
    auto* ring = static_cast<uint32_t*>(q.ring_buf.host_ptr);
    uint64_t cursor = q.write_cursor;
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t n = std::min<uint64_t>(bytes - done, sdma::kMaxCopyBytes);
        uint32_t pkt[sdma::kCopyLinearDwords];
        if (!sdma::encode_copy_linear(pkt, n, dst_va + done, src_va + done)) return fail("SDMA packet encode rejected");
        cursor = sdma::ring_write(ring, q.ring_bytes, cursor, pkt, sdma::kCopyLinearDwords);
        done += n;
    }
    const uint32_t slot = q.fence_slot;
    auto* fence_word = reinterpret_cast<volatile uint32_t*>(q.fence_buf.host_ptr) + slot;
    const uint32_t seq = static_cast<uint32_t>(q.fence_seq + 1);
    __atomic_store_n(fence_word, static_cast<uint32_t>(q.fence_seq), __ATOMIC_RELEASE); // cannot read as done early
    uint32_t fence[sdma::kFenceDwords];
    if (!sdma::encode_fence(fence, q.fence_buf.va + uint64_t(slot) * 4u, seq)) return fail("SDMA fence encode rejected");
    cursor = sdma::ring_write(ring, q.ring_bytes, cursor, fence, sdma::kFenceDwords);

    // Publish exactly as sdma_v4_0_ring_set_wptr: the monotonic byte count to the wptr write-back, then the same
    // value through the 64-bit doorbell.
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    __atomic_store_n(q.write_ptr, cursor, __ATOMIC_RELEASE);
    __atomic_store_n(q.doorbell, cursor, __ATOMIC_RELEASE);
    q.write_cursor = cursor;
    q.fence_seq += 1;
    q.fence_slot = (slot + 1u) % kSdmaFenceSlots;

    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t spins = 0;; ++spins) {
        if (__atomic_load_n(fence_word, __ATOMIC_ACQUIRE) == seq) break;
        if ((spins & 1023u) == 0u) {
            const auto us = std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
            if (static_cast<uint64_t>(us) >= kSdmaTimeoutUs) {
                std::fprintf(stderr, "VJSDMA: GPU %zu SDMA fence timeout after %llu us (wptr %llu rptr %llu); resetting the queue\n",
                             gpu_idx, static_cast<unsigned long long>(kSdmaTimeoutUs),
                             static_cast<unsigned long long>(cursor), static_cast<unsigned long long>(*q.read_ptr));
                destroy_sdma_queue(gpu_idx);
                if (!create_sdma_queue(gpu_idx))
                    std::fprintf(stderr, "VJSDMA: SDMA queue recreate failed: %s\n",
                                 gpu_idx < sdma_errors_.size() ? sdma_errors_[gpu_idx].c_str() : "unknown");
                return fail("SDMA fence timeout after " + std::to_string(kSdmaTimeoutUs) + " us (queue reset)");
            }
        }
#if defined(__x86_64__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
    }
    ++q.copies;
    q.copy_bytes += bytes;
    return true;
}

bool Device::sdma_copy(size_t gpu_idx, uint64_t dst_va, uint64_t src_va, uint64_t bytes, const void* src_host,
                       void* dst_host, std::string* err) {
    (void) src_host;
    (void) dst_host;
    if (gpu_idx >= devices_.size()) {
        if (err) *err = "GPU index " + std::to_string(gpu_idx) + " out of range";
        return false;
    }
    if (bytes == 0) return true;
    if (sdma_.size() != devices_.size()) {
        sdma_.assign(devices_.size(), KfdSdmaQueue{});
        sdma_errors_.assign(devices_.size(), std::string());
    }
    if (!sdma_[gpu_idx].queue_active && sdma_errors_[gpu_idx].empty() && !create_sdma_queue(gpu_idx)) {
        if (err) *err = sdma_errors_[gpu_idx];
        return false;
    }
    if (!sdma_[gpu_idx].queue_active) {
        if (err) *err = gpu_idx < sdma_errors_.size() ? sdma_errors_[gpu_idx] : "no SDMA queue";
        return false;
    }
    // Ring-sized submissions, each waiting on its own fence.
    const uint64_t per_submit = sdma::max_submission_bytes(sdma_[gpu_idx].ring_bytes);
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t n = std::min<uint64_t>(bytes - done, per_submit);
        if (!sdma_squash(gpu_idx, dst_va + done, src_va + done, n, nullptr, nullptr, err)) return false;
        done += n;
    }
    return true;
}

bool Device::sdma_upload(size_t gpu_idx, uint64_t dst_va, const void* src, uint64_t bytes, std::string* err) {
    if (gpu_idx >= sdma_.size() || !sdma_[gpu_idx].queue_active) {
        if (err) *err = "SDMA upload needs a created SDMA queue";
        return false;
    }
    auto& q = sdma_[gpu_idx];
    const auto* s = static_cast<const uint8_t*>(src);
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t n = std::min<uint64_t>(bytes - done, q.bounce_buf.size);
        std::memcpy(q.bounce_host, s + done, static_cast<size_t>(n));
        if (!sdma_squash(gpu_idx, dst_va + done, q.bounce_buf.va, n, nullptr, nullptr, err)) return false;
        done += n;
    }
    return true;
}

bool Device::sdma_download(size_t gpu_idx, void* dst, uint64_t src_va, uint64_t bytes, std::string* err) {
    if (gpu_idx >= sdma_.size() || !sdma_[gpu_idx].queue_active) {
        if (err) *err = "SDMA download needs a created SDMA queue";
        return false;
    }
    auto& q = sdma_[gpu_idx];
    auto* d = static_cast<uint8_t*>(dst);
    for (uint64_t done = 0; done < bytes;) {
        const uint64_t n = std::min<uint64_t>(bytes - done, q.bounce_buf.size);
        if (!sdma_squash(gpu_idx, q.bounce_buf.va, src_va + done, n, nullptr, nullptr, err)) return false;
        std::memcpy(d + done, q.bounce_host, static_cast<size_t>(n));
        done += n;
    }
    return true;
}

#endif  // VEGAJET_CPU_ONLY

} // namespace vegajet::kfd
