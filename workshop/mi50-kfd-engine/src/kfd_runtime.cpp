#include "kfd_runtime.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <fstream>
#include <linux/kfd_ioctl.h>
#include <sstream>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <unistd.h>

namespace mi50 {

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

int kfd_ioctl(int fd, unsigned long req, void* arg) {
    int r;
    do {
        r = ioctl(fd, req, arg);
    } while (r == -1 && (errno == EINTR || errno == EAGAIN));
    return r;
}

} // namespace

uint64_t KfdArena::alloc(uint64_t bytes, uint64_t align) {
    uint64_t start = align_up(offset, align);
    if (start + bytes > slab.size) {
        return 0;
    }
    offset = start + bytes;
    return slab.va + start;
}

std::vector<KfdGpuInfo> KfdRuntime::scan_gfx906_topology() {
    std::vector<KfdGpuInfo> out;
    const std::string base = "/sys/class/kfd/kfd/topology/nodes";
    DIR* dir = opendir(base.c_str());
    if (!dir) return out;

    std::vector<uint32_t> node_ids;
    while (auto* ent = readdir(dir)) {
        if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
        node_ids.push_back(static_cast<uint32_t>(std::stoul(ent->d_name)));
    }
    closedir(dir);
    std::sort(node_ids.begin(), node_ids.end());

    for (uint32_t nid : node_ids) {
        std::string ndir = base + "/" + std::to_string(nid);
        std::ifstream pfile(ndir + "/properties");
        if (!pfile.is_open()) continue;

        KfdGpuInfo info;
        info.node_id = nid;
        std::string key;
        uint64_t val = 0;
        while (pfile >> key >> val) {
            if (key == "gfx_target_version") info.gfx_target_version = static_cast<uint32_t>(val);
            else if (key == "simd_count") info.simd_count = static_cast<uint32_t>(val);
            else if (key == "drm_render_minor") info.drm_render_minor = static_cast<uint32_t>(val);
            else if (key == "location_id") info.location_id = static_cast<uint32_t>(val);
            else if (key == "p2p_links_count") info.p2p_links_count = static_cast<uint32_t>(val);
            else if (key == "cwsr_size") info.cwsr_size = static_cast<uint32_t>(val);
            else if (key == "ctl_stack_size") info.ctl_stack_size = static_cast<uint32_t>(val);
        }

        if (info.gfx_target_version != 90006) continue;

        uint64_t gid = 0;
        if (read_u64_file(ndir + "/gpu_id", gid)) {
            info.gpu_id = static_cast<uint32_t>(gid);
        }

        // Read VRAM size from mem_banks/0/properties
        std::ifstream mfile(ndir + "/mem_banks/0/properties");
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

    // Sort deterministically by PCI location_id (matches BDF / ROCm enumeration)
    std::sort(out.begin(), out.end(), [](const KfdGpuInfo& a, const KfdGpuInfo& b) {
        return a.location_id < b.location_id;
    });
    return out;
}

KfdRuntime::~KfdRuntime() {
    shutdown();
}

uint64_t KfdRuntime::reserve_va(uint64_t size, uint64_t align) {
    uint64_t addr = align_up(va_cursor_, align);
    if (addr + size > va_limit_) {
        std::fprintf(stderr, "[kfd] FATAL: GPUVM VA space exhausted (need %llu B)\n",
                     static_cast<unsigned long long>(size));
        return 0;
    }
    va_cursor_ = addr + size;
    return addr;
}

bool KfdRuntime::init(double vram_arena_gib, size_t host_pinned_mb) {
    if (initialized_) return true;

    gpus_ = scan_gfx906_topology();
    if (gpus_.empty()) {
        std::fprintf(stderr, "[kfd] FATAL: No gfx906 (90006) GPUs found in KFD topology\n");
        return false;
    }

    kfd_fd_ = open("/dev/kfd", O_RDWR | O_CLOEXEC);
    if (kfd_fd_ < 0) {
        std::perror("[kfd] open(/dev/kfd)");
        return false;
    }

    // Acquire DRM render FD and bind VM per GPU
    all_gpu_ids_.clear();
    for (auto& g : gpus_) {
        std::string rpath = "/dev/dri/renderD" + std::to_string(g.drm_render_minor);
        g.drm_fd = open(rpath.c_str(), O_RDWR | O_CLOEXEC);
        if (g.drm_fd < 0) {
            std::perror(("[kfd] open(" + rpath + ")").c_str());
            shutdown();
            return false;
        }
        kfd_ioctl_acquire_vm_args vm_args{};
        vm_args.drm_fd = static_cast<uint32_t>(g.drm_fd);
        vm_args.gpu_id = g.gpu_id;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ACQUIRE_VM, &vm_args) != 0) {
            std::perror("[kfd] AMDKFD_IOC_ACQUIRE_VM");
            shutdown();
            return false;
        }
        all_gpu_ids_.push_back(g.gpu_id);
    }

    // Query process apertures to establish unified SVM/GPUVM VA range across all N GPUs
    kfd_ioctl_get_process_apertures_new_args ap_args{};
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_args) != 0) {
        std::perror("[kfd] AMDKFD_IOC_GET_PROCESS_APERTURES_NEW (count)");
        shutdown();
        return false;
    }
    std::vector<kfd_process_device_apertures> aps(ap_args.num_of_nodes);
    ap_args.kfd_process_device_apertures_ptr = reinterpret_cast<uint64_t>(aps.data());
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, &ap_args) != 0) {
        std::perror("[kfd] AMDKFD_IOC_GET_PROCESS_APERTURES_NEW (fill)");
        shutdown();
        return false;
    }

    uint64_t common_base  = 0;
    uint64_t common_limit = UINT64_MAX;
    for (auto& g : gpus_) {
        for (const auto& a : aps) {
            if (a.gpu_id == g.gpu_id) {
                g.gpuvm_base   = a.gpuvm_base;
                g.gpuvm_limit  = a.gpuvm_limit;
                g.scratch_base = a.scratch_base;
                g.lds_base     = a.lds_base;
                if (a.gpuvm_base > common_base) common_base = a.gpuvm_base;
                if (a.gpuvm_limit < common_limit) common_limit = a.gpuvm_limit;
            }
        }
    }
    // Start above 4 GiB inside the common GPUVM aperture so CPU/GPU VAs stay cleanly above low mem
    va_cursor_ = align_up(std::max<uint64_t>(common_base, 0x0000001000000000ULL), 0x200000ULL);
    va_limit_  = common_limit;

    // Enforce headless VRAM ceiling discipline (never exceed 31.0 GiB/GPU on 32 GiB MI50)
    if (vram_arena_gib > 31.0) vram_arena_gib = 31.0;
    const uint64_t arena_bytes = align_up(static_cast<uint64_t>(vram_arena_gib * 1024.0 * 1024.0 * 1024.0), 0x200000ULL);

    vram_arenas_.resize(gpus_.size());
    kernels_.resize(gpus_.size());
    queues_.resize(gpus_.size());

    for (size_t i = 0; i < gpus_.size(); ++i) {
        if (!alloc_vram(i, arena_bytes, KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE, vram_arenas_[i].slab, false)) {
            std::fprintf(stderr, "[kfd] FATAL: Failed to allocate %.2f GiB flat VRAM arena on GPU %zu\n",
                         vram_arena_gib, i);
            shutdown();
            return false;
        }
        vram_arenas_[i].offset = 0;
    }

    // Allocate pinned mlock + USERPTR host arena mapped across all N GPUs (for async PLE/Engram staging)
    if (host_pinned_mb > 0) {
        if (!alloc_userptr_pinned(host_pinned_mb * 1024ULL * 1024ULL, host_pinned_arena_, true)) {
            std::fprintf(stderr, "[kfd] FATAL: Failed to allocate %zu MiB pinned USERPTR host arena\n", host_pinned_mb);
            shutdown();
            return false;
        }
    }

    // Setup dual-path AllReduce mailbox (PEER_BAR_P2P when p2p_links > 0, else HOST_PINNED_USERPTR)
    if (!setup_allreduce_mailbox()) {
        shutdown();
        return false;
    }

    // Create user-mode HSA AQL compute queue + MMIO doorbell per GPU
    for (size_t i = 0; i < gpus_.size(); ++i) {
        if (!create_aql_queue(i)) {
            std::fprintf(stderr, "[kfd] FATAL: Failed to create AQL queue on GPU %zu\n", i);
            shutdown();
            return false;
        }
    }

    initialized_ = true;
    return true;
}

bool KfdRuntime::setup_allreduce_mailbox() {
    uint32_t total_p2p = 0;
    for (const auto& g : gpus_) total_p2p += g.p2p_links_count;

    const uint64_t mbox_bytes = align_up(sizeof(AllReduceMailbox), 4096ULL);

    if (total_p2p > 0 && gpus_.size() > 1) {
        // Path A: Direct Peer BAR P2P Mailbox (PUBLIC | COHERENT | UNCACHED VRAM mapped to all N GPUs)
        const uint32_t flags = KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                               KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                               KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        if (alloc_vram(0, mbox_bytes, flags, mailbox_buf_, true)) {
            transport_ = AllReduceTransport::kPeerBarP2P;
            // Zero mailbox via CPU BAR map if available
            if (mailbox_buf_.host_ptr) {
                std::memset(mailbox_buf_.host_ptr, 0, sizeof(AllReduceMailbox));
            }
            return true;
        }
        std::fprintf(stderr, "[kfd] WARN: Peer BAR P2P mailbox alloc/map failed; falling back to HOST_PINNED_USERPTR\n");
    }

    // Path B: Zero-Copy Host-Pinned Coherent Bounce Mailbox (mlock + USERPTR mapped to all N GPUs at identical VA)
    if (!alloc_userptr_pinned(mbox_bytes, mailbox_buf_, true)) {
        std::fprintf(stderr, "[kfd] FATAL: Failed to allocate HOST_PINNED_USERPTR AllReduce mailbox\n");
        return false;
    }
    std::memset(mailbox_buf_.host_ptr, 0, sizeof(AllReduceMailbox));
    transport_ = AllReduceTransport::kHostPinnedUserptr;
    return true;
}

bool KfdRuntime::alloc_vram(size_t gpu_idx, uint64_t size, uint32_t extra_flags, KfdBuffer& out, bool map_all_gpus) {
    size = align_up(size, 4096ULL);
    uint64_t va = reserve_va(size, (size >= 0x200000ULL) ? 0x200000ULL : 4096ULL);
    if (!va) return false;

    kfd_ioctl_alloc_memory_of_gpu_args args{};
    args.va_addr = va;
    args.size    = size;
    args.gpu_id  = gpus_[gpu_idx].gpu_id;
    args.flags   = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | extra_flags;

    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
        std::perror("[kfd] AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (VRAM)");
        return false;
    }

    out = KfdBuffer{};
    out.va           = args.va_addr;
    out.size         = args.size;
    out.handle       = args.handle;
    out.owner_gpu_id = args.gpu_id;
    out.flags        = args.flags;

    if ((extra_flags & KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC) && args.mmap_offset != 0) {
        void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, gpus_[gpu_idx].drm_fd,
                       static_cast<off_t>(args.mmap_offset));
        if (p != MAP_FAILED) {
            out.host_ptr = p;
        }
    }

    std::vector<uint32_t> targets = map_all_gpus ? all_gpu_ids_ : std::vector<uint32_t>{gpus_[gpu_idx].gpu_id};
    if (!map_to_gpus(out, targets)) {
        free_buffer(out);
        return false;
    }
    return true;
}

bool KfdRuntime::alloc_gtt(size_t gpu_idx, uint64_t size, uint32_t extra_flags, KfdBuffer& out, bool map_all_gpus) {
    size = align_up(size, 4096ULL);
    // In Linux amdkfd, KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM halves args.size for backing pages
    // and maps them twice consecutively into GPUVM (2x virtual ring mirror).
    const bool is_aql = (extra_flags & KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM) != 0;
    const uint64_t ioctl_size = is_aql ? (size * 2ULL) : size;
    uint64_t va = reserve_va(ioctl_size, 4096ULL);
    if (!va) return false;

    kfd_ioctl_alloc_memory_of_gpu_args args{};
    args.va_addr = va;
    args.size    = ioctl_size;
    args.gpu_id  = gpus_[gpu_idx].gpu_id;
    args.flags   = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | extra_flags;

    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
        std::perror("[kfd] AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (GTT)");
        return false;
    }

    out = KfdBuffer{};
    out.va           = args.va_addr;
    out.size         = size; // CPU-mapped physical backing size
    out.handle       = args.handle;
    out.owner_gpu_id = args.gpu_id;
    out.flags        = args.flags;

    // CPU-map GTT allocation via the owning GPU's DRM render fd using KFD's mmap_offset
    if (args.mmap_offset != 0) {
        void* p = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, gpus_[gpu_idx].drm_fd,
                       static_cast<off_t>(args.mmap_offset));
        if (p == MAP_FAILED) {
            std::perror("[kfd] mmap(GTT via drm_fd)");
            free_buffer(out);
            return false;
        }
        out.host_ptr = p;
    }

    std::vector<uint32_t> targets = map_all_gpus ? all_gpu_ids_ : std::vector<uint32_t>{gpus_[gpu_idx].gpu_id};
    if (!map_to_gpus(out, targets)) {
        free_buffer(out);
        return false;
    }
    return true;
}

bool KfdRuntime::alloc_userptr_pinned(uint64_t size, KfdBuffer& out, bool map_all_gpus) {
    size = align_up(size, 4096ULL);
    void* host_mem = nullptr;
    if (posix_memalign(&host_mem, 4096, size) != 0 || !host_mem) {
        std::fprintf(stderr, "[kfd] posix_memalign(%llu) failed\n", static_cast<unsigned long long>(size));
        return false;
    }
    std::memset(host_mem, 0, size);
    // Pin host pages so DMA / GPU coherent reads never page-fault or migrate
    if (mlock(host_mem, size) != 0) {
        // Non-fatal warning if RLIMIT_MEMLOCK is restrictive, though KFD USERPTR pins pages in kernel
        std::perror("[kfd] WARN: mlock(USERPTR)");
    }

    uint64_t va = reserve_va(size, 4096ULL);
    if (!va) {
        munlock(host_mem, size);
        std::free(host_mem);
        return false;
    }

    kfd_ioctl_alloc_memory_of_gpu_args args{};
    args.va_addr     = va;
    args.size        = size;
    args.mmap_offset = reinterpret_cast<uint64_t>(host_mem); // USERPTR overloads mmap_offset as CPU ptr
    args.gpu_id      = gpus_[0].gpu_id;
    args.flags       = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR |
                       KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                       KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                       KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;

    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
        std::perror("[kfd] AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (USERPTR)");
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

    std::vector<uint32_t> targets = map_all_gpus ? all_gpu_ids_ : std::vector<uint32_t>{gpus_[0].gpu_id};
    if (!map_to_gpus(out, targets)) {
        free_buffer(out);
        return false;
    }
    return true;
}

bool KfdRuntime::map_to_gpus(const KfdBuffer& buf, const std::vector<uint32_t>& gpu_ids) {
    if (gpu_ids.empty()) return true;
    kfd_ioctl_map_memory_to_gpu_args margs{};
    margs.handle               = buf.handle;
    margs.device_ids_array_ptr = reinterpret_cast<uint64_t>(gpu_ids.data());
    margs.n_devices            = static_cast<uint32_t>(gpu_ids.size());
    margs.n_success            = 0;

    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &margs) != 0 || margs.n_success != margs.n_devices) {
        std::fprintf(stderr, "[kfd] AMDKFD_IOC_MAP_MEMORY_TO_GPU failed (errno=%d, mapped %u/%u)\n",
                     errno, margs.n_success, margs.n_devices);
        return false;
    }
    return true;
}

void KfdRuntime::free_buffer(KfdBuffer& buf) {
    if (buf.handle != 0 && kfd_fd_ >= 0) {
        kfd_ioctl_unmap_memory_from_gpu_args uargs{};
        uargs.handle               = buf.handle;
        uargs.device_ids_array_ptr = reinterpret_cast<uint64_t>(all_gpu_ids_.data());
        uargs.n_devices            = static_cast<uint32_t>(all_gpu_ids_.size());
        kfd_ioctl(kfd_fd_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &uargs);

        kfd_ioctl_free_memory_of_gpu_args fargs{};
        fargs.handle = buf.handle;
        kfd_ioctl(kfd_fd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fargs);
    }
    if (buf.host_ptr) {
        if (buf.is_userptr) {
            munlock(buf.host_ptr, buf.size);
            std::free(buf.host_ptr);
        } else {
            munmap(buf.host_ptr, buf.size);
        }
    }
    buf = KfdBuffer{};
}

bool KfdRuntime::create_aql_queue(size_t gpu_idx) {
    auto& q = queues_[gpu_idx];
    q.gpu_idx = static_cast<uint32_t>(gpu_idx);
    q.ring_packets = 1024;
    const uint64_t ring_bytes = static_cast<uint64_t>(q.ring_packets) * sizeof(HsaKernelDispatchPacket);

    // 1. AQL Ring Buffer (GTT | AQL_QUEUE_MEM | COHERENT | UNCACHED)
    if (!alloc_gtt(gpu_idx, ring_bytes,
                   KFD_IOC_ALLOC_MEM_FLAGS_AQL_QUEUE_MEM |
                   KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                   KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED,
                   q.ring_buf, false)) {
        return false;
    }
    // Initialize every AQL packet header to HSA_PACKET_TYPE_INVALID (1)
    auto* pkts = reinterpret_cast<HsaKernelDispatchPacket*>(q.ring_buf.host_ptr);
    std::memset(pkts, 0, ring_bytes);
    for (uint32_t i = 0; i < q.ring_packets; ++i) {
        pkts[i].header = kHsaPacketTypeInvalid;
    }

    // 2. EOP Buffer (4 KiB VRAM)
    if (!alloc_vram(gpu_idx, 4096ULL, 0, q.eop_buf, false)) {
        return false;
    }

    // 3. CWSR Context Save/Restore Buffer (required on Vega 20 / gfx906 when cwsr_size > 0)
    if (gpus_[gpu_idx].cwsr_size > 0) {
        const uint64_t cwsr_total = align_up(gpus_[gpu_idx].cwsr_size, 4096ULL);
        if (!alloc_vram(gpu_idx, cwsr_total, 0, q.cwsr_buf, false)) {
            return false;
        }
    }

    // 4. Coherent host/GPU control page with IDENTICAL CPU VA == GPU VA (required by MEC CP for write_ptr/read_ptr!)
    const uint64_t ctrl_bytes = 65536ULL;
    void* ctrl_host = nullptr;
    if (posix_memalign(&ctrl_host, 4096, ctrl_bytes) != 0 || !ctrl_host) return false;
    std::memset(ctrl_host, 0, ctrl_bytes);
    (void) mlock(ctrl_host, ctrl_bytes);
    {
        kfd_ioctl_alloc_memory_of_gpu_args uargs{};
        uargs.va_addr     = reinterpret_cast<uint64_t>(ctrl_host); // CPU VA == GPU VA!
        uargs.size        = ctrl_bytes;
        uargs.mmap_offset = reinterpret_cast<uint64_t>(ctrl_host);
        uargs.gpu_id      = gpus_[gpu_idx].gpu_id;
        uargs.flags       = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR |
                            KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                            KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                            KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &uargs) != 0) {
            std::perror("[kfd] AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (queue ctrl USERPTR)");
            munlock(ctrl_host, ctrl_bytes);
            std::free(ctrl_host);
            return false;
        }
        q.rw_ptr_buf = KfdBuffer{};
        q.rw_ptr_buf.va           = uargs.va_addr;
        q.rw_ptr_buf.size         = ctrl_bytes;
        q.rw_ptr_buf.handle       = uargs.handle;
        q.rw_ptr_buf.host_ptr     = ctrl_host;
        q.rw_ptr_buf.owner_gpu_id = uargs.gpu_id;
        q.rw_ptr_buf.flags        = uargs.flags;
        q.rw_ptr_buf.is_userptr   = true;
        if (!map_to_gpus(q.rw_ptr_buf, {gpus_[gpu_idx].gpu_id})) {
            free_buffer(q.rw_ptr_buf);
            return false;
        }
    }
    auto* base_host = reinterpret_cast<uint8_t*>(q.rw_ptr_buf.host_ptr);
    q.write_ptr      = reinterpret_cast<volatile uint64_t*>(base_host + 0);
    q.read_ptr       = reinterpret_cast<volatile uint64_t*>(base_host + 64);
    q.completion_sig = reinterpret_cast<AmdSignal*>(base_host + 128);
    q.completion_sig->kind  = 1; // AMD_SIGNAL_KIND_USER
    q.completion_sig->value = 0;
    q.kernarg_host     = base_host + 4096;
    q.kernarg_va       = q.rw_ptr_buf.va + 4096;
    q.kernarg_capacity = ctrl_bytes - 4096;

    // 5. Create AQL Compute Queue via /dev/kfd ioctl
    // Note: KFD expects CPU-mapped user-space addresses for write_pointer_address & read_pointer_address
    // (the CP fetches them through the GPU's SVM mapping / KFD pins them via write_ptr/read_ptr pointers).
    // Wait: use GPU-mapped VA for ring_base, EOP, CWSR; pass host_ptr for write/read pointers (KFD checks access_ok!).
    kfd_ioctl_create_queue_args cargs{};
    cargs.ring_base_address        = q.ring_buf.va;
    cargs.ring_size                = static_cast<uint32_t>(ring_bytes);
    cargs.gpu_id                   = gpus_[gpu_idx].gpu_id;
    cargs.queue_type               = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL;
    cargs.queue_percentage         = KFD_MAX_QUEUE_PERCENTAGE;
    cargs.queue_priority           = 7;
    cargs.write_pointer_address    = reinterpret_cast<uint64_t>(q.write_ptr);
    cargs.read_pointer_address     = reinterpret_cast<uint64_t>(q.read_ptr);
    cargs.eop_buffer_address       = q.eop_buf.va;
    cargs.eop_buffer_size          = static_cast<uint32_t>(q.eop_buf.size);
    cargs.ctx_save_restore_address = q.cwsr_buf.va;
    cargs.ctx_save_restore_size    = gpus_[gpu_idx].cwsr_size;
    cargs.ctl_stack_size           = gpus_[gpu_idx].ctl_stack_size;

    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_CREATE_QUEUE, &cargs) != 0) {
        std::perror("[kfd] AMDKFD_IOC_CREATE_QUEUE (AQL)");
        return false;
    }
    q.queue_id = cargs.queue_id;

    // 6. Map MMIO Doorbell aperture from /dev/kfd
    const uint64_t page_size = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    const uint64_t db_page_off = cargs.doorbell_offset & ~(page_size - 1ULL);
    const uint64_t db_in_page  = cargs.doorbell_offset & (page_size - 1ULL);
    // Vega 20 doorbell aperture is typically 8 KiB (2 pages)
    q.doorbell_map_size = page_size * 2ULL;
    q.doorbell_map = mmap(nullptr, q.doorbell_map_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                          kfd_fd_, static_cast<off_t>(db_page_off));
    if (q.doorbell_map == MAP_FAILED) {
        // Retry with single page mapping
        q.doorbell_map_size = page_size;
        q.doorbell_map = mmap(nullptr, q.doorbell_map_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                              kfd_fd_, static_cast<off_t>(db_page_off));
    }
    if (q.doorbell_map == MAP_FAILED) {
        std::perror("[kfd] mmap(doorbell via /dev/kfd)");
        q.doorbell_map = nullptr;
        return false;
    }
    q.doorbell = reinterpret_cast<volatile uint64_t*>(
        reinterpret_cast<uint8_t*>(q.doorbell_map) + db_in_page);
    q.next_write_idx = 0;
    return true;
}

void KfdRuntime::destroy_aql_queue(size_t gpu_idx) {
    auto& q = queues_[gpu_idx];
    if (q.doorbell_map) {
        munmap(q.doorbell_map, q.doorbell_map_size);
        q.doorbell_map = nullptr;
        q.doorbell = nullptr;
    }
    if (q.queue_id != 0 && kfd_fd_ >= 0) {
        kfd_ioctl_destroy_queue_args dargs{};
        dargs.queue_id = q.queue_id;
        kfd_ioctl(kfd_fd_, AMDKFD_IOC_DESTROY_QUEUE, &dargs);
        q.queue_id = 0;
    }
    free_buffer(q.rw_ptr_buf);
    free_buffer(q.cwsr_buf);
    free_buffer(q.eop_buf);
    free_buffer(q.ring_buf);
}

void KfdRuntime::shutdown() {
    for (size_t i = 0; i < queues_.size(); ++i) {
        destroy_aql_queue(i);
    }
    queues_.clear();
    for (auto& cb : code_buffers_) free_buffer(cb);
    code_buffers_.clear();
    kernels_.clear();

    free_buffer(mailbox_buf_);
    free_buffer(host_pinned_arena_);
    for (auto& a : vram_arenas_) free_buffer(a.slab);
    vram_arenas_.clear();

    for (auto& g : gpus_) {
        if (g.drm_fd >= 0) {
            close(g.drm_fd);
            g.drm_fd = -1;
        }
    }
    gpus_.clear();
    if (kfd_fd_ >= 0) {
        close(kfd_fd_);
        kfd_fd_ = -1;
    }
    initialized_ = false;
}

bool KfdRuntime::load_hsaco(size_t gpu_idx, const std::string& hsaco_path) {
    std::ifstream ifs(hsaco_path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        std::fprintf(stderr, "[kfd] Cannot open .hsaco: %s\n", hsaco_path.c_str());
        return false;
    }
    const size_t fsize = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0);
    std::vector<uint8_t> elf(fsize);
    ifs.read(reinterpret_cast<char*>(elf.data()), static_cast<std::streamsize>(fsize));

    if (fsize < sizeof(Elf64_Ehdr) || std::memcmp(elf.data(), ELFMAG, SELFMAG) != 0) {
        std::fprintf(stderr, "[kfd] %s is not a raw ELF .hsaco\n", hsaco_path.c_str());
        return false;
    }
    const auto* ehdr = reinterpret_cast<const Elf64_Ehdr*>(elf.data());
    const auto* phdrs = reinterpret_cast<const Elf64_Phdr*>(elf.data() + ehdr->e_phoff);

    uint64_t min_vaddr = UINT64_MAX;
    uint64_t max_vaddr = 0;
    for (uint16_t i = 0; i < ehdr->e_phnum; ++i) {
        if (phdrs[i].p_type != PT_LOAD) continue;
        if (phdrs[i].p_vaddr < min_vaddr) min_vaddr = phdrs[i].p_vaddr;
        if (phdrs[i].p_vaddr + phdrs[i].p_memsz > max_vaddr) {
            max_vaddr = phdrs[i].p_vaddr + phdrs[i].p_memsz;
        }
    }
    if (min_vaddr >= max_vaddr) {
        std::fprintf(stderr, "[kfd] %s has no PT_LOAD segments\n", hsaco_path.c_str());
        return false;
    }

    const uint64_t image_size = align_up(max_vaddr - min_vaddr, 4096ULL);
    // Load code object into EXECUTABLE GTT (CPU-writable + GPU instruction-fetchable across all CUs)
    KfdBuffer cbuf;
    if (!alloc_gtt(gpu_idx, image_size,
                   KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT,
                   cbuf, false)) {
        return false;
    }
    std::memset(cbuf.host_ptr, 0, image_size);
    for (uint16_t i = 0; i < ehdr->e_phnum; ++i) {
        if (phdrs[i].p_type != PT_LOAD) continue;
        uint64_t dst_off = phdrs[i].p_vaddr - min_vaddr;
        std::memcpy(reinterpret_cast<uint8_t*>(cbuf.host_ptr) + dst_off,
                    elf.data() + phdrs[i].p_offset, phdrs[i].p_filesz);
    }

    // Parse section headers for .symtab/.dynsym to locate *.kd descriptors and .num_vgpr/.numbered_sgpr
    const auto* shdrs = reinterpret_cast<const Elf64_Shdr*>(elf.data() + ehdr->e_shoff);
    std::unordered_map<std::string, uint32_t> vgprs, sgprs;
    std::unordered_map<std::string, uint64_t> kd_vaddrs;

    for (uint16_t i = 0; i < ehdr->e_shnum; ++i) {
        if (shdrs[i].sh_type != SHT_SYMTAB && shdrs[i].sh_type != SHT_DYNSYM) continue;
        const auto* syms = reinterpret_cast<const Elf64_Sym*>(elf.data() + shdrs[i].sh_offset);
        const size_t nsyms = shdrs[i].sh_size / sizeof(Elf64_Sym);
        const char* strtab = reinterpret_cast<const char*>(elf.data() + shdrs[shdrs[i].sh_link].sh_offset);
        for (size_t s = 0; s < nsyms; ++s) {
            std::string sname = strtab + syms[s].st_name;
            if (sname.size() > 3 && sname.compare(sname.size() - 3, 3, ".kd") == 0) {
                std::string kname = sname.substr(0, sname.size() - 3);
                kd_vaddrs[kname] = syms[s].st_value;
            } else if (sname.size() > 9 && sname.compare(sname.size() - 9, 9, ".num_vgpr") == 0) {
                vgprs[sname.substr(0, sname.size() - 9)] = static_cast<uint32_t>(syms[s].st_value);
            } else if (sname.size() > 14 && sname.compare(sname.size() - 14, 14, ".numbered_sgpr") == 0) {
                sgprs[sname.substr(0, sname.size() - 14)] = static_cast<uint32_t>(syms[s].st_value);
            }
        }
    }

    for (const auto& [kname, vaddr] : kd_vaddrs) {
        uint64_t off = vaddr - min_vaddr;
        const auto* kd = reinterpret_cast<const AmdhsaKernelDescriptor*>(
            reinterpret_cast<const uint8_t*>(cbuf.host_ptr) + off);
        LoadedKernel lk;
        lk.name = kname;
        lk.kd_gpu_va = cbuf.va + off;
        lk.group_segment_fixed_size   = kd->group_segment_fixed_size;
        lk.private_segment_fixed_size = kd->private_segment_fixed_size;
        lk.kernarg_size               = kd->kernarg_size;
        lk.vgpr_count                 = vgprs.count(kname) ? vgprs[kname] : 0;
        lk.sgpr_count                 = sgprs.count(kname) ? sgprs[kname] : 0;
        kernels_[gpu_idx][kname]      = lk;
    }

    code_buffers_.push_back(cbuf);
    return !kd_vaddrs.empty();
}

const LoadedKernel* KfdRuntime::get_kernel(size_t gpu_idx, const std::string& name) const {
    if (gpu_idx >= kernels_.size()) return nullptr;
    auto it = kernels_[gpu_idx].find(name);
    return (it == kernels_[gpu_idx].end()) ? nullptr : &it->second;
}

bool KfdRuntime::dispatch_async(size_t gpu_idx, const LoadedKernel& kernel,
                                uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                uint32_t block_x, uint32_t block_y, uint32_t block_z,
                                const void* kernargs, size_t kernarg_bytes,
                                uint32_t dynamic_lds_bytes) {
    auto& q = queues_[gpu_idx];
    if (kernarg_bytes > q.kernarg_capacity) return false;

    // Copy explicit kernargs + zero hidden AMDHSA kernargs (Code Object v5 uses hidden args after explicit args)
    const size_t total_ka = std::max<size_t>(kernarg_bytes + 256, kernel.kernarg_size + 256);
    std::memset(q.kernarg_host, 0, total_ka);
    if (kernargs && kernarg_bytes > 0) {
        std::memcpy(q.kernarg_host, kernargs, kernarg_bytes);
    }

    // Reset completion signal to 1 (GPU CP decrements to 0 on completion)
    __atomic_store_n(&q.completion_sig->value, 1LL, __ATOMIC_RELEASE);

    const uint64_t idx = q.next_write_idx++;
    const uint32_t slot = static_cast<uint32_t>(idx % q.ring_packets);
    auto* pkt = reinterpret_cast<HsaKernelDispatchPacket*>(q.ring_buf.host_ptr) + slot;

    pkt->setup                = 3; // 3 dimensions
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
    pkt->kernarg_address      = q.kernarg_va;
    pkt->reserved2            = 0;
    pkt->completion_signal    = q.rw_ptr_buf.va + 128; // GPU VA of AmdSignal

    // Release-write packet header LAST so CP never sees a half-written packet
    const uint16_t hdr = make_aql_header(kHsaPacketTypeKernelDispatch, true,
                                         kHsaFenceScopeSystem, kHsaFenceScopeSystem);
    __atomic_store_n(&pkt->header, hdr, __ATOMIC_RELEASE);

    // Advance write_ptr and ring MMIO doorbell
    __atomic_store_n(q.write_ptr, q.next_write_idx, __ATOMIC_RELEASE);
    __atomic_store_n(q.doorbell, idx, __ATOMIC_RELEASE);
    return true;
}

bool KfdRuntime::wait_idle(size_t gpu_idx, uint64_t timeout_us) {
    auto& q = queues_[gpu_idx];
    auto t0 = std::chrono::steady_clock::now();
    while (__atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE) > 0) {
        auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                           std::chrono::steady_clock::now() - t0).count();
        if (static_cast<uint64_t>(elapsed) > timeout_us) {
            std::fprintf(stderr, "[kfd] TIMEOUT waiting for GPU %zu AQL completion (sig=%lld, rptr=%llu, wptr=%llu)\n",
                         gpu_idx,
                         static_cast<long long>(q.completion_sig->value),
                         static_cast<unsigned long long>(*q.read_ptr),
                         static_cast<unsigned long long>(*q.write_ptr));
            return false;
        }
        std::this_thread::yield();
    }
    return true;
}

bool KfdRuntime::dispatch_sync(size_t gpu_idx, const LoadedKernel& kernel,
                               uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                               uint32_t block_x, uint32_t block_y, uint32_t block_z,
                               const void* kernargs, size_t kernarg_bytes,
                               uint32_t dynamic_lds_bytes) {
    if (!dispatch_async(gpu_idx, kernel, grid_x, grid_y, grid_z,
                        block_x, block_y, block_z, kernargs, kernarg_bytes, dynamic_lds_bytes)) {
        return false;
    }
    return wait_idle(gpu_idx);
}

bool KfdRuntime::upload_to_vram(size_t gpu_idx, uint64_t dst_vram_va, const void* src, size_t bytes) {
    const auto* k = get_kernel(gpu_idx, "kfd_memcpy_u32");
    if (!k) return false;
    const size_t chunk_cap = host_pinned_arena_.size;
    const auto* src_bytes = reinterpret_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min(bytes - done, chunk_cap);
        std::memcpy(host_pinned_arena_.host_ptr, src_bytes + done, chunk);
        struct { uint64_t dst; uint64_t src; uint64_t n_u32; } ka{
            dst_vram_va + done, host_pinned_arena_.va, (chunk + 3) / 4
        };
        uint32_t grid = static_cast<uint32_t>(((ka.n_u32 + 255) / 256) * 256);
        if (!dispatch_sync(gpu_idx, *k, grid, 1, 1, 256, 1, 1, &ka, sizeof(ka))) return false;
        done += chunk;
    }
    return true;
}

bool KfdRuntime::download_from_vram(size_t gpu_idx, void* dst, uint64_t src_vram_va, size_t bytes) {
    const auto* k = get_kernel(gpu_idx, "kfd_memcpy_u32");
    if (!k) return false;
    const size_t chunk_cap = host_pinned_arena_.size;
    auto* dst_bytes = reinterpret_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const size_t chunk = std::min(bytes - done, chunk_cap);
        struct { uint64_t dst; uint64_t src; uint64_t n_u32; } ka{
            host_pinned_arena_.va, src_vram_va + done, (chunk + 3) / 4
        };
        uint32_t grid = static_cast<uint32_t>(((ka.n_u32 + 255) / 256) * 256);
        if (!dispatch_sync(gpu_idx, *k, grid, 1, 1, 256, 1, 1, &ka, sizeof(ka))) return false;
        std::memcpy(dst_bytes + done, host_pinned_arena_.host_ptr, chunk);
        done += chunk;
    }
    return true;
}

} // namespace mi50
