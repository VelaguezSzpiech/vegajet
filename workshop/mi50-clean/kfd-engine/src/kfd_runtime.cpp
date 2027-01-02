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
    // Optional single-card restriction (2026-11-26): MI50_KFD_DEVICE=<index in scan order>; unset = all GPUs.
    if (const char* only = std::getenv("MI50_KFD_DEVICE")) {
        const size_t idx = static_cast<size_t>(std::strtoul(only, nullptr, 10));
        if (idx >= gpus_.size()) {
            std::fprintf(stderr, "[kfd] FATAL: MI50_KFD_DEVICE=%zu but only %zu gfx906 GPUs\n", idx, gpus_.size());
            return false;
        }
        auto keep = gpus_[idx];
        gpus_.clear();
        gpus_.push_back(keep);
        std::fprintf(stderr, "[kfd] MI50_KFD_DEVICE=%zu -> only KFD GPU location_id=0x%x\n", idx, keep.location_id);
    }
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
        kfd_ioctl_set_memory_policy_args mp_args{};
        mp_args.gpu_id                  = g.gpu_id;
        mp_args.default_policy          = KFD_IOC_CACHE_POLICY_NONCOHERENT;
        mp_args.alternate_policy        = KFD_IOC_CACHE_POLICY_COHERENT;
        mp_args.alternate_aperture_base = 0x200000ULL;
        mp_args.alternate_aperture_size = 0x7fffffe00000ULL;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_SET_MEMORY_POLICY, &mp_args) != 0) {
            std::perror("[kfd] AMDKFD_IOC_SET_MEMORY_POLICY");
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
        // Power-of-2 512 MiB BO chunks give 100% contiguous drm_buddy 2 MiB huge PTEs under vm_fragment_size=9
        // (+52% full-arena HBM2 BW: 1,452 GB/s vs 952 GB/s single 30.5 GiB BO!) and avoid Huge-PDE aliasing.
        const uint64_t base_va = reserve_va(arena_bytes, 0x200000ULL);
        if (!base_va) {
            std::fprintf(stderr, "[kfd] FATAL: Failed to reserve %.2f GiB GPUVM VA on GPU %zu\n", vram_arena_gib, i);
            shutdown();
            return false;
        }
        vram_arenas_[i].slab = KfdBuffer{};
        vram_arenas_[i].slab.va = base_va;
        vram_arenas_[i].slab.size = arena_bytes;
        vram_arenas_[i].slab.owner_gpu_id = gpus_[i].gpu_id;
        vram_arenas_[i].chunks.clear();
        const uint64_t kMaxChunkBytes = 512ULL * 1024ULL * 1024ULL;
        uint64_t off = 0;
        while (off < arena_bytes) {
            const uint64_t csz = std::min(kMaxChunkBytes, arena_bytes - off);
            kfd_ioctl_alloc_memory_of_gpu_args args{};
            args.va_addr = base_va + off;
            args.size    = csz;
            args.gpu_id  = gpus_[i].gpu_id;
            args.flags   = KFD_IOC_ALLOC_MEM_FLAGS_VRAM |
                           KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                           KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE;
            if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
                std::perror("[kfd] AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (VRAM arena chunk)");
                shutdown();
                return false;
            }
            KfdBuffer cb{};
            cb.va           = args.va_addr;
            cb.size         = args.size;
            cb.handle       = args.handle;
            cb.owner_gpu_id = args.gpu_id;
            cb.flags        = args.flags;
            if (!map_to_gpus(cb, {gpus_[i].gpu_id})) {
                free_buffer(cb);
                shutdown();
                return false;
            }
            vram_arenas_[i].chunks.push_back(cb);
            off += csz;
        }
        if ((vram_arenas_[i].slab.va & 0x1FFFFFULL) != 0ULL) {
            std::fprintf(stderr, "[kfd] FATAL: GPU %zu VRAM arena VA 0x%llx is not 2 MiB aligned!\n",
                         i, static_cast<unsigned long long>(vram_arenas_[i].slab.va));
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

void KfdRuntime::reset_allreduce_mailboxes() {
    if (mailbox_buf_.host_ptr) {
        std::memset(mailbox_buf_.host_ptr, 0, sizeof(AllReduceMailbox));
    }
    if (!p2p_flag_slices_.empty()) {
        for (auto& b : p2p_flag_slices_) {
            if (b.host_ptr) std::memset(b.host_ptr, 0, b.size);
        }
    } else if (mailbox_flag_buf_.host_ptr) {
        std::memset(mailbox_flag_buf_.host_ptr, 0, sizeof(AllReduceFlags));
    }
    if (!p2p_payload_slices_.empty()) {
        for (auto& b : p2p_payload_slices_) {
            if (b.host_ptr) std::memset(b.host_ptr, 0, b.size);
        }
    } else if (mailbox_payload_buf_.host_ptr) {
        std::memset(mailbox_payload_buf_.host_ptr, 0, sizeof(AllReducePayload));
    }
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
}

bool KfdRuntime::setup_allreduce_mailbox() {
    uint32_t total_p2p = 0;
    for (const auto& g : gpus_) total_p2p += g.p2p_links_count;

    const uint64_t mbox_bytes    = align_up(sizeof(AllReduceMailbox), 4096ULL);
    const uint64_t payload_bytes = align_up(sizeof(AllReducePayload), 0x200000ULL); // 2 MiB aligned
    const uint64_t flag_bytes    = align_up(sizeof(AllReduceFlags), 4096ULL);

    const bool force_host = (std::getenv("MI50_FORCE_HOST_AR") != nullptr && std::atoi(std::getenv("MI50_FORCE_HOST_AR")) != 0);
    if (!force_host && total_p2p > 0 && gpus_.size() > 1) {
        // Path A: Push-Only Dual-BAR Direct Peer P2P Mailbox!
        // Each GPU g owns its OWN local RX payload slice (128 KiB @ base + g*128KiB) and RX flag page (4 KiB @ fbase + g*4KiB)
        // in GPU g's OWN local VRAM, mapped across all GPUs!
        // -> Sender issues 100% POSTED PCIe writes to peer's BAR0; Receiver polls & reads 100% from local HBM2 (ZERO remote MRd)!
        const uint32_t uc_flags = KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                                  KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                                  KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        const uint32_t cc_flags = KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC |
                                  KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        const uint64_t p_slice = 2ULL * 1048576ULL; // 2 MiB per rank (exact 2 MiB fragment alignment, supports M<=64!)
        const uint64_t f_slice = 4096ULL;           // 4 KiB per rank
        const uint64_t p_base  = reserve_va(kMaxGpus * p_slice, 0x200000ULL);
        const uint64_t f_base  = reserve_va(kMaxGpus * f_slice, 4096ULL);

        auto alloc_vram_at = [&](size_t gidx, uint64_t va, uint64_t sz, uint32_t eflags, KfdBuffer& out) -> bool {
            kfd_ioctl_alloc_memory_of_gpu_args args{};
            args.va_addr = va;
            args.size    = sz;
            args.gpu_id  = gpus_[gidx].gpu_id;
            args.flags   = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | eflags;
            if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) return false;
            out = KfdBuffer{};
            out.va           = args.va_addr;
            out.size         = args.size;
            out.handle       = args.handle;
            out.owner_gpu_id = args.gpu_id;
            out.flags        = args.flags;
            if (args.mmap_offset != 0) {
                void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, gpus_[gidx].drm_fd,
                               static_cast<off_t>(args.mmap_offset));
                if (p != MAP_FAILED) out.host_ptr = p;
            }
            if (!map_to_gpus(out, all_gpu_ids_)) {
                free_buffer(out);
                return false;
            }
            return true;
        };

        bool ok = (p_base != 0 && f_base != 0) && alloc_vram(0, mbox_bytes, uc_flags, mailbox_buf_, true);
        p2p_payload_slices_.resize(gpus_.size());
        p2p_flag_slices_.resize(gpus_.size());
        for (size_t g = 0; ok && g < gpus_.size(); ++g) {
            ok = ok && alloc_vram_at(g, p_base + g * p_slice, p_slice, cc_flags, p2p_payload_slices_[g]);
            ok = ok && alloc_vram_at(g, f_base + g * f_slice, f_slice, uc_flags, p2p_flag_slices_[g]);
        }
        if (ok) {
            mailbox_payload_buf_.va       = p_base;
            mailbox_payload_buf_.host_ptr = p2p_payload_slices_[0].host_ptr;
            mailbox_flag_buf_.va          = f_base;
            mailbox_flag_buf_.host_ptr    = p2p_flag_slices_[0].host_ptr;
            transport_ = AllReduceTransport::kPeerBarP2P;
            reset_allreduce_mailboxes();
            std::printf("[kfd] AllReduce mailbox: PEER_BAR_P2P PUSH-ONLY DUAL-BAR (local-RX payload @ 0x%llx + local-RX flags @ 0x%llx)\n",
                        static_cast<unsigned long long>(mailbox_payload_buf_.va),
                        static_cast<unsigned long long>(mailbox_flag_buf_.va));
            return true;
        }
        for (auto& b : p2p_payload_slices_) free_buffer(b);
        for (auto& b : p2p_flag_slices_) free_buffer(b);
        p2p_payload_slices_.clear();
        p2p_flag_slices_.clear();
        free_buffer(mailbox_buf_);
        std::fprintf(stderr, "[kfd] WARN: Push-Only Peer BAR P2P mailbox alloc/map failed; falling back to HOST_PINNED_USERPTR\n");
    }

    // Path B: Split-MTYPE Host-Pinned Mailbox:
    // - payload: MTYPE_NC (NO COHERENT/UNCACHED -> TCC write-combining!) backed by 2 MiB HugePage (MAP_HUGETLB)
    // - flags:   MTYPE_UC (COHERENT | UNCACHED) 64 B cache-line isolated per rank
    if (!alloc_userptr_pinned(mbox_bytes, mailbox_buf_, true)) {
        std::fprintf(stderr, "[kfd] FATAL: Failed to allocate legacy HOST_PINNED_USERPTR AllReduce mailbox\n");
        return false;
    }
    if (!alloc_userptr_nc_hugepage(payload_bytes, mailbox_payload_buf_, true)) {
        std::fprintf(stderr, "[kfd] FATAL: Failed to allocate MTYPE_NC HugePage AllReduce payload\n");
        return false;
    }
    if (!alloc_userptr_pinned(flag_bytes, mailbox_flag_buf_, true)) {
        std::fprintf(stderr, "[kfd] FATAL: Failed to allocate MTYPE_UC AllReduce flags\n");
        return false;
    }
    reset_allreduce_mailboxes();
    transport_ = AllReduceTransport::kHostPinnedUserptr;
    std::printf("[kfd] AllReduce mailbox: HOST_PINNED_USERPTR (COHERENT-WC %s payload @ 0x%llx + MTYPE_UC flags @ 0x%llx)\n",
                mailbox_payload_buf_.is_hugetlb ? "2MiB-HUGETLB" : "2MiB-THP",
                static_cast<unsigned long long>(mailbox_payload_buf_.va),
                static_cast<unsigned long long>(mailbox_flag_buf_.va));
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

bool KfdRuntime::alloc_userptr_nc_hugepage(uint64_t size, KfdBuffer& out, bool map_all_gpus) {
    size = align_up(size, 0x200000ULL); // 2 MiB HugePage granularity
    void* host_mem = mmap(nullptr, size, PROT_READ | PROT_WRITE,
                          MAP_PRIVATE | MAP_ANONYMOUS | MAP_HUGETLB, -1, 0);
    bool is_hugetlb = (host_mem != MAP_FAILED);
    if (!is_hugetlb) {
        host_mem = nullptr;
        if (posix_memalign(&host_mem, 0x200000ULL, size) != 0 || !host_mem) {
            std::fprintf(stderr, "[kfd] posix_memalign(2MiB, %llu) failed\n", static_cast<unsigned long long>(size));
            return false;
        }
        madvise(host_mem, size, MADV_HUGEPAGE);
        if (mlock(host_mem, size) != 0) {
            std::perror("[kfd] WARN: mlock(NC USERPTR)");
        }
    }
    std::memset(host_mem, 0, size);

    uint64_t va = reserve_va(size, 0x200000ULL);
    if (!va) {
        if (is_hugetlb) munmap(host_mem, size);
        else { munlock(host_mem, size); std::free(host_mem); }
        return false;
    }

    // Coherent Write-Combining HugePage (COHERENT WITHOUT UNCACHED -> PCIe-coherent coalesced bursts!)
    // Optional MI50_AR_UC=1 diagnostic adds UNCACHED to force strict MTYPE_UC PCIe ordering.
    const bool force_uc = (std::getenv("MI50_AR_UC") != nullptr && std::atoi(std::getenv("MI50_AR_UC")) != 0);
    kfd_ioctl_alloc_memory_of_gpu_args args{};
    args.va_addr     = va;
    args.size        = size;
    args.mmap_offset = reinterpret_cast<uint64_t>(host_mem);
    args.gpu_id      = gpus_[0].gpu_id;
    args.flags       = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR |
                       KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                       KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                       (force_uc ? KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED : 0u);

    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
        std::perror("[kfd] AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (NC HugePage USERPTR)");
        if (is_hugetlb) munmap(host_mem, size);
        else { munlock(host_mem, size); std::free(host_mem); }
        return false;
    }

    out = KfdBuffer{};
    out.va           = args.va_addr;
    out.size         = args.size;
    out.handle       = args.handle;
    out.host_ptr     = host_mem;
    out.owner_gpu_id = args.gpu_id;
    out.flags        = args.flags;
    out.is_userptr   = !is_hugetlb;
    out.is_hugetlb   = is_hugetlb;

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
        if (buf.is_hugetlb) {
            munmap(buf.host_ptr, buf.size);
        } else if (buf.is_userptr) {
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
    q.ring_packets = 2048;
    const uint64_t ring_bytes = static_cast<uint64_t>(q.ring_packets) * sizeof(HsaKernelDispatchPacket);

    // 1. AQL Ring Buffer (2 MiB-aligned VA to keep PTE fragments isolated under vm_fragment_size=9!)
    const uint64_t ring_va_aligned = reserve_va(ring_bytes, 0x200000ULL);
    if (!ring_va_aligned) return false;
    void* ring_res = mmap(reinterpret_cast<void*>(ring_va_aligned), ring_bytes,
                          PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (ring_res == MAP_FAILED) {
        std::perror("[kfd] mmap(ring VA in GPUVM)");
        return false;
    }
    std::memset(ring_res, 0, ring_bytes);
    (void) mlock(ring_res, ring_bytes);
    {
        kfd_ioctl_alloc_memory_of_gpu_args rargs{};
        rargs.va_addr     = ring_va_aligned;
        rargs.size        = ring_bytes;
        rargs.mmap_offset = ring_va_aligned; // USERPTR CPU VA
        rargs.gpu_id      = gpus_[gpu_idx].gpu_id;
        rargs.flags       = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR |
                            KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                            KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE |
                            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                            KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                            KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &rargs) != 0) {
            std::perror("[kfd] AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (AQL ring)");
            munmap(ring_res, ring_bytes);
            return false;
        }
        q.ring_buf = KfdBuffer{};
        q.ring_buf.va           = rargs.va_addr;
        q.ring_buf.size         = ring_bytes;
        q.ring_buf.handle       = rargs.handle;
        q.ring_buf.host_ptr     = ring_res;
        q.ring_buf.owner_gpu_id = rargs.gpu_id;
        q.ring_buf.flags        = rargs.flags;
        q.ring_buf.is_userptr   = false; // mmap-backed (freed via munmap)
        if (!map_to_gpus(q.ring_buf, {gpus_[gpu_idx].gpu_id})) {
            free_buffer(q.ring_buf);
            return false;
        }
    }
    // Initialize every AQL packet header to HSA_PACKET_TYPE_INVALID (1)
    auto* pkts = reinterpret_cast<HsaKernelDispatchPacket*>(q.ring_buf.host_ptr);
    std::memset(pkts, 0, ring_bytes);
    for (uint32_t i = 0; i < q.ring_packets; ++i) {
        pkts[i].header = kHsaPacketTypeInvalid;
    }

    // 2. EOP Buffer (4 KiB VRAM — amdkfd requires exact match with cargs.eop_buffer_size)
    if (!alloc_vram(gpu_idx, 4096ULL,
                    KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE,
                    q.eop_buf, false)) {
        return false;
    }

    // 3. CWSR Context Save/Restore Buffer (GTT, 2 MiB-aligned VA, CPU VA == GPU VA via MAP_FIXED)
    const uint32_t cwsr_req_size = gpus_[gpu_idx].cwsr_size + gpus_[gpu_idx].ctl_stack_size;
    if (cwsr_req_size > 0) {
        const uint64_t cwsr_total = align_up(static_cast<uint64_t>(cwsr_req_size) + 65536ULL, 4096ULL);
        const uint64_t cwsr_va = reserve_va(cwsr_total, 0x200000ULL);
        if (!cwsr_va) return false;
        void* cwsr_res = mmap(reinterpret_cast<void*>(cwsr_va), cwsr_total, PROT_NONE,
                              MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
        if (cwsr_res == MAP_FAILED) {
            std::perror("[kfd] mmap(CWSR VA reserve in GPUVM)");
            return false;
        }
        kfd_ioctl_alloc_memory_of_gpu_args cwsr_args{};
        cwsr_args.va_addr = reinterpret_cast<uint64_t>(cwsr_res);
        cwsr_args.size    = cwsr_total;
        cwsr_args.gpu_id  = gpus_[gpu_idx].gpu_id;
        cwsr_args.flags   = KFD_IOC_ALLOC_MEM_FLAGS_GTT |
                            KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                            KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &cwsr_args) != 0) {
            std::perror("[kfd] AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (CWSR)");
            munmap(cwsr_res, cwsr_total);
            return false;
        }
        void* cm = mmap(cwsr_res, cwsr_total, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                        gpus_[gpu_idx].drm_fd, static_cast<off_t>(cwsr_args.mmap_offset));
        if (cm == MAP_FAILED) {
            std::perror("[kfd] mmap(CWSR MAP_FIXED)");
            munmap(cwsr_res, cwsr_total);
            return false;
        }
        q.cwsr_buf = KfdBuffer{};
        q.cwsr_buf.va           = cwsr_args.va_addr;
        q.cwsr_buf.size         = cwsr_total;
        q.cwsr_buf.handle       = cwsr_args.handle;
        q.cwsr_buf.host_ptr     = cwsr_res;
        q.cwsr_buf.owner_gpu_id = cwsr_args.gpu_id;
        q.cwsr_buf.flags        = cwsr_args.flags;
        if (!map_to_gpus(q.cwsr_buf, {gpus_[gpu_idx].gpu_id})) {
            free_buffer(q.cwsr_buf);
            return false;
        }
    }

    // 4. Coherent 4 KiB (single-page) host/GPU control page with IDENTICAL CPU VA == GPU VA
    // 2 MiB VA alignment isolates this page from CWSR/kernarg PTE blocks under vm_fragment_size=9!
    const uint64_t ctrl_bytes = 4096ULL;
    const uint64_t ctrl_va = reserve_va(ctrl_bytes, 0x200000ULL);
    if (!ctrl_va) return false;
    void* ctrl_host = mmap(reinterpret_cast<void*>(ctrl_va), ctrl_bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (ctrl_host == MAP_FAILED) {
        std::perror("[kfd] mmap(queue ctrl in GPUVM)");
        return false;
    }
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
                            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                            KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                            KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &uargs) != 0) {
            std::perror("[kfd] AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (queue ctrl USERPTR)");
            munmap(ctrl_host, ctrl_bytes);
            return false;
        }
        q.rw_ptr_buf = KfdBuffer{};
        q.rw_ptr_buf.va           = uargs.va_addr;
        q.rw_ptr_buf.size         = ctrl_bytes;
        q.rw_ptr_buf.handle       = uargs.handle;
        q.rw_ptr_buf.host_ptr     = ctrl_host;
        q.rw_ptr_buf.owner_gpu_id = uargs.gpu_id;
        q.rw_ptr_buf.flags        = uargs.flags;
        q.rw_ptr_buf.is_userptr   = false; // munmap on free
        if (!map_to_gpus(q.rw_ptr_buf, {gpus_[gpu_idx].gpu_id})) {
            free_buffer(q.rw_ptr_buf);
            return false;
        }
    }
    auto* base_host = reinterpret_cast<uint8_t*>(q.rw_ptr_buf.host_ptr);
    q.write_ptr      = reinterpret_cast<volatile uint64_t*>(base_host + 0x38);
    q.read_ptr       = reinterpret_cast<volatile uint64_t*>(base_host + 0x80);
    q.completion_sig = reinterpret_cast<AmdSignal*>(base_host + 0x200);
    q.completion_sig->kind  = 1; // AMD_SIGNAL_KIND_USER
    q.completion_sig->value = 0;

    // 4b. 1 MiB coherent kernarg ring (2048 slots x 512 B), 2 MiB-aligned & mlock'd
    const uint64_t ka_bytes = 2048ULL * 512ULL;
    const uint64_t ka_va = reserve_va(ka_bytes, 0x200000ULL);
    if (!ka_va) return false;
    void* ka_host = mmap(reinterpret_cast<void*>(ka_va), ka_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE, -1, 0);
    if (ka_host == MAP_FAILED) {
        std::perror("[kfd] mmap(kernarg ring GPUVM VA)");
        return false;
    }
    std::memset(ka_host, 0, ka_bytes);
    (void) mlock(ka_host, ka_bytes);
    {
        kfd_ioctl_alloc_memory_of_gpu_args kargs{};
        kargs.va_addr     = reinterpret_cast<uint64_t>(ka_host);
        kargs.size        = ka_bytes;
        kargs.mmap_offset = reinterpret_cast<uint64_t>(ka_host);
        kargs.gpu_id      = gpus_[gpu_idx].gpu_id;
        kargs.flags       = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR |
                            KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                            KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                            KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                            KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &kargs) != 0) {
            std::perror("[kfd] AMDKFD_IOC_ALLOC_MEMORY_OF_GPU (kernarg ring)");
            munmap(ka_host, ka_bytes);
            return false;
        }
        q.kernarg_buf = KfdBuffer{};
        q.kernarg_buf.va           = kargs.va_addr;
        q.kernarg_buf.size         = ka_bytes;
        q.kernarg_buf.handle       = kargs.handle;
        q.kernarg_buf.host_ptr     = ka_host;
        q.kernarg_buf.owner_gpu_id = kargs.gpu_id;
        q.kernarg_buf.flags        = kargs.flags;
        q.kernarg_buf.is_userptr   = false;
        if (!map_to_gpus(q.kernarg_buf, {gpus_[gpu_idx].gpu_id})) {
            free_buffer(q.kernarg_buf);
            return false;
        }
    }
    q.kernarg_host     = q.kernarg_buf.host_ptr;
    q.kernarg_va       = q.kernarg_buf.va;
    q.kernarg_capacity = 512;
    q.kernarg_slot     = 0;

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
    cargs.eop_buffer_size          = 4096ULL;
    cargs.ctx_save_restore_address = q.cwsr_buf.va;
    cargs.ctx_save_restore_size    = cwsr_req_size;
    cargs.ctl_stack_size           = gpus_[gpu_idx].ctl_stack_size;

    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_CREATE_QUEUE, &cargs) != 0) {
        std::perror("[kfd] AMDKFD_IOC_CREATE_QUEUE (AQL)");
        std::fprintf(stderr,
            "  debug cargs: ring_va=0x%llx ring_sz=%u wptr=0x%llx rptr=0x%llx eop=0x%llx(%llu) cwsr=0x%llx(%u) ctl=%u gpu_id=%u vm=[0x%llx..0x%llx]\n",
            (unsigned long long)cargs.ring_base_address, cargs.ring_size,
            (unsigned long long)cargs.write_pointer_address, (unsigned long long)cargs.read_pointer_address,
            (unsigned long long)cargs.eop_buffer_address, (unsigned long long)cargs.eop_buffer_size,
            (unsigned long long)cargs.ctx_save_restore_address, cargs.ctx_save_restore_size,
            cargs.ctl_stack_size, cargs.gpu_id,
            (unsigned long long)gpus_[gpu_idx].gpuvm_base, (unsigned long long)gpus_[gpu_idx].gpuvm_limit);
        return false;
    }
    q.queue_id = cargs.queue_id;
    q.queue_active = true;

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
    if (q.queue_active && kfd_fd_ >= 0) {
        kfd_ioctl_destroy_queue_args dargs{};
        dargs.queue_id = q.queue_id;
        kfd_ioctl(kfd_fd_, AMDKFD_IOC_DESTROY_QUEUE, &dargs);
        q.queue_id = 0;
        q.queue_active = false;
    }
    free_buffer(q.kernarg_buf);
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

    for (auto& b : p2p_flag_slices_) free_buffer(b);
    for (auto& b : p2p_payload_slices_) free_buffer(b);
    p2p_flag_slices_.clear();
    p2p_payload_slices_.clear();
    if (mailbox_flag_buf_.handle) free_buffer(mailbox_flag_buf_);
    if (mailbox_payload_buf_.handle) free_buffer(mailbox_payload_buf_);
    free_buffer(mailbox_buf_);
    free_buffer(host_pinned_arena_);
    for (auto& a : vram_arenas_) {
        for (auto& cb : a.chunks) free_buffer(cb);
        a.chunks.clear();
        if (a.slab.handle) free_buffer(a.slab);
    }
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
    // Load code object into non-coherent EXECUTABLE GTT so shader code + __constant__ LUTs cache in 4 MiB L2 (TCC)!
    // (NEVER pass COHERENT here, which bypassed L2 and forced 8 KiB iq2s_grid reloads over PCIe!)
    KfdBuffer cbuf;
    if (!alloc_gtt(gpu_idx, image_size, KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE, cbuf, false)) {
        return false;
    }
    std::memset(cbuf.host_ptr, 0, image_size);
    for (uint16_t i = 0; i < ehdr->e_phnum; ++i) {
        if (phdrs[i].p_type != PT_LOAD) continue;
        uint64_t dst_off = phdrs[i].p_vaddr - min_vaddr;
        std::memcpy(reinterpret_cast<uint8_t*>(cbuf.host_ptr) + dst_off,
                    elf.data() + phdrs[i].p_offset, phdrs[i].p_filesz);
    }

    // Parse section headers for .symtab/.dynsym AND Priority 2 MessagePack NT_AMDGPU_METADATA (.amdhsa.kernels)!
    const auto* shdrs = reinterpret_cast<const Elf64_Shdr*>(elf.data() + ehdr->e_shoff);
    std::unordered_map<std::string, uint32_t> vgprs, sgprs;
    std::unordered_map<std::string, uint64_t> kd_vaddrs;

    struct MsgPackKernelMeta {
        uint32_t vgpr_count = 0;
        uint32_t sgpr_count = 0;
        uint32_t group_seg  = 0;
        uint32_t priv_seg   = 0;
        uint32_t wavefront  = 64;
        uint32_t max_wg     = 256;
        bool     valid      = false;
    };
    std::unordered_map<std::string, MsgPackKernelMeta> mp_meta;

    // Minimal zero-dependency bounds-checked MessagePack reader for LLVM AMDHSA v3-v5 .note section
    struct MpReader {
        const uint8_t* p;
        size_t len;
        size_t pos = 0;
        bool ok() const { return pos < len; }
        uint8_t u8() { return (pos < len) ? p[pos++] : 0; }
        uint16_t be16() { uint16_t a = u8(), b = u8(); return static_cast<uint16_t>((a << 8) | b); }
        uint32_t be32() { uint32_t a = be16(), b = be16(); return (a << 16) | b; }
        uint64_t be64() { uint64_t a = be32(), b = be32(); return (a << 32) | b; }
        bool read_str(std::string& out) {
            if (!ok()) return false;
            uint8_t b = u8();
            size_t n = 0;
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
            if ((b & 0x80u) == 0u || (b & 0xE0u) == 0xE0u) return; // pos/neg fixint
            if ((b & 0xE0u) == 0xA0u) { pos = std::min(len, pos + (b & 0x1Fu)); return; }
            if ((b & 0xF0u) == 0x90u) { size_t n = b & 0x0Fu; for (size_t i = 0; i < n && ok(); ++i) skip(); return; }
            if ((b & 0xF0u) == 0x80u) { size_t n = b & 0x0Fu; for (size_t i = 0; i < n && ok(); ++i) { skip(); skip(); } return; }
            switch (b) {
                case 0xC0u: case 0xC2u: case 0xC3u: return;
                case 0xC4u: case 0xD9u: pos = std::min(len, pos + u8()); return;
                case 0xC5u: case 0xDAu: pos = std::min(len, pos + be16()); return;
                case 0xC6u: case 0xDBu: pos = std::min(len, pos + be32()); return;
                case 0xCAu: case 0xCEu: case 0xD2u: pos = std::min(len, pos + 4u); return;
                case 0xCBu: case 0xCFu: case 0xD3u: pos = std::min(len, pos + 8u); return;
                case 0xCCu: case 0xD0u: pos = std::min(len, pos + 1u); return;
                case 0xCDu: case 0xD1u: pos = std::min(len, pos + 2u); return;
                case 0xDCu: { size_t n = be16(); for (size_t i = 0; i < n && ok(); ++i) skip(); return; }
                case 0xDDu: { size_t n = be32(); for (size_t i = 0; i < n && ok(); ++i) skip(); return; }
                case 0xDEu: { size_t n = be16(); for (size_t i = 0; i < n && ok(); ++i) { skip(); skip(); } return; }
                case 0xDFu: { size_t n = be32(); for (size_t i = 0; i < n && ok(); ++i) { skip(); skip(); } return; }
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
            size_t name_off = off + 12u;
            size_t desc_off = name_off + align_up(namesz, 4ULL);
            size_t next_off = desc_off + align_up(descsz, 4ULL);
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
                                    if (fk == ".name") { r.read_str(kname); }
                                    else if (fk == ".symbol") { r.read_str(ksym); }
                                    else if (fk == ".vgpr_count" && r.read_uint(uv)) { km.vgpr_count = static_cast<uint32_t>(uv); }
                                    else if (fk == ".sgpr_count" && r.read_uint(uv)) { km.sgpr_count = static_cast<uint32_t>(uv); }
                                    else if (fk == ".group_segment_fixed_size" && r.read_uint(uv)) { km.group_seg = static_cast<uint32_t>(uv); }
                                    else if (fk == ".private_segment_fixed_size" && r.read_uint(uv)) { km.priv_seg = static_cast<uint32_t>(uv); }
                                    else if (fk == ".wavefront_size" && r.read_uint(uv)) { km.wavefront = static_cast<uint32_t>(uv); }
                                    else if (fk == ".max_flat_workgroup_size" && r.read_uint(uv)) { km.max_wg = static_cast<uint32_t>(uv); }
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
        lk.wavefront_size             = 64u;
        lk.max_flat_workgroup_size    = 256u;
        if (mp_meta.count(kname) && mp_meta[kname].valid) {
            const auto& km = mp_meta[kname];
            if (km.vgpr_count > 0u) lk.vgpr_count = km.vgpr_count;
            if (km.sgpr_count > 0u) lk.sgpr_count = km.sgpr_count;
            lk.group_segment_fixed_size   = km.group_seg;
            lk.private_segment_fixed_size = std::max(lk.private_segment_fixed_size, km.priv_seg);
            if (km.wavefront > 0u) lk.wavefront_size = km.wavefront;
            if (km.max_wg > 0u)    lk.max_flat_workgroup_size = km.max_wg;
            lk.from_msgpack_note = true;
        }
        // Priority 2 HARD RUNTIME GATE: strictly 0 B private register spill!
        if (lk.private_segment_fixed_size != 0u) {
            std::fprintf(stderr, "[kfd] FATAL: kernel '%s' in %s has private_segment_fixed_size=%u B (must be 0 B!)\n",
                         kname.c_str(), hsaco_path.c_str(), lk.private_segment_fixed_size);
            free_buffer(cbuf);
            return false;
        }
        // Vega 20 4-VGPR / 16-SGPR occupancy granule calculation
        const uint32_t vgpr_alloc = static_cast<uint32_t>(align_up(std::max<uint32_t>(4u, lk.vgpr_count), 4ULL));
        const uint32_t sgpr_alloc = static_cast<uint32_t>(align_up(std::max<uint32_t>(16u, lk.sgpr_count + 6u), 16ULL));
        lk.resident_waves_per_simd = std::min<uint32_t>(10u, std::min<uint32_t>(256u / vgpr_alloc, 800u / sgpr_alloc));
        kernels_[gpu_idx][kname] = lk;
    }

    code_buffers_.push_back(cbuf);
    return !kd_vaddrs.empty();
}

const LoadedKernel* KfdRuntime::get_kernel(size_t gpu_idx, const std::string& name) const {
    if (gpu_idx >= kernels_.size()) return nullptr;
    auto it = kernels_[gpu_idx].find(name);
    return (it == kernels_[gpu_idx].end()) ? nullptr : &it->second;
}

bool KfdRuntime::enqueue_kernel(size_t gpu_idx, const LoadedKernel& kernel,
                                uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                uint32_t block_x, uint32_t block_y, uint32_t block_z,
                                const void* kernargs, size_t kernarg_bytes,
                                bool barrier, uint32_t dynamic_lds_bytes) {
    auto& q = queues_[gpu_idx];
    const size_t hidden_off = align_up(kernarg_bytes, 8ULL);
    const size_t total_ka   = std::max<size_t>(hidden_off + 256, kernel.kernarg_size);
    if (total_ka > 512) return false;

    const uint32_t kslot = (q.kernarg_slot++) & 2047u;
    uint8_t* ka_dst_host = reinterpret_cast<uint8_t*>(q.kernarg_host) + static_cast<size_t>(kslot) * 512ULL;
    uint64_t ka_dst_va   = q.kernarg_va + static_cast<uint64_t>(kslot) * 512ULL;

    std::memset(ka_dst_host, 0, total_ka);
    if (kernargs && kernarg_bytes > 0) {
        std::memcpy(ka_dst_host, kernargs, kernarg_bytes);
    }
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

    // Wait if AQL ring is near capacity so we never overwrite an in-flight packet
    {
        auto tw0 = std::chrono::steady_clock::now();
        while (q.next_write_idx - __atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE) >= static_cast<uint64_t>(q.ring_packets - 2u)) {
            if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - tw0).count() >= 5) {
                std::fprintf(stderr, "[kfd] TIMEOUT in enqueue_kernel GPU %zu (next_w=%llu rptr=%llu wptr=%llu ring=%u)\n",
                             gpu_idx, (unsigned long long)q.next_write_idx,
                             (unsigned long long)*q.read_ptr, (unsigned long long)*q.write_ptr, q.ring_packets);
                return false;
            }
            std::this_thread::yield();
        }
    }

    const uint64_t idx  = q.next_write_idx++;
    const uint32_t slot = static_cast<uint32_t>(idx % q.ring_packets);
    auto* pkt = reinterpret_cast<HsaKernelDispatchPacket*>(q.ring_buf.host_ptr) + slot;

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
    pkt->completion_signal    = 0;

    static int env_acq = -1, env_rel = -1;
    if (env_acq < 0) {
        const char* a = std::getenv("MI50_AQL_ACQ");
        const char* r = std::getenv("MI50_AQL_REL");
        env_acq = a ? std::atoi(a) : static_cast<int>(kHsaFenceScopeAgent);
        env_rel = r ? std::atoi(r) : static_cast<int>(kHsaFenceScopeAgent);
    }
    __atomic_thread_fence(__ATOMIC_RELEASE);
    const uint16_t hdr = make_aql_header(kHsaPacketTypeKernelDispatch, barrier,
                                         static_cast<uint16_t>(env_acq), static_cast<uint16_t>(env_rel));
    __atomic_store_n(&pkt->header, hdr, __ATOMIC_RELEASE);
    return true;
}

bool KfdRuntime::submit_batch(size_t gpu_idx) {
    auto& q = queues_[gpu_idx];
    {
        auto tw0 = std::chrono::steady_clock::now();
        while (q.next_write_idx - __atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE) >= static_cast<uint64_t>(q.ring_packets - 1u)) {
            if (std::chrono::duration_cast<std::chrono::seconds>(std::chrono::steady_clock::now() - tw0).count() >= 5) {
                std::fprintf(stderr, "[kfd] TIMEOUT in submit_batch GPU %zu (next_w=%llu rptr=%llu wptr=%llu ring=%u)\n",
                             gpu_idx, (unsigned long long)q.next_write_idx,
                             (unsigned long long)*q.read_ptr, (unsigned long long)*q.write_ptr, q.ring_packets);
                return false;
            }
            std::this_thread::yield();
        }
    }
    __atomic_store_n(&q.completion_sig->value, 1LL, __ATOMIC_RELEASE);

    const uint64_t idx  = q.next_write_idx++;
    const uint32_t slot = static_cast<uint32_t>(idx % q.ring_packets);
    auto* raw = reinterpret_cast<uint64_t*>(
        reinterpret_cast<HsaKernelDispatchPacket*>(q.ring_buf.host_ptr) + slot);
    auto* raw16 = reinterpret_cast<uint16_t*>(raw);
    // Keep header as INVALID (1) while writing payload fields; never transiently write 0 (VENDOR_SPECIFIC)!
    raw16[1] = 0; raw16[2] = 0; raw16[3] = 0;
    for (int i = 1; i < 7; ++i) raw[i] = 0;
    raw[7] = q.rw_ptr_buf.va + 0x200; // completion_signal at byte offset 56

    __atomic_thread_fence(__ATOMIC_RELEASE);
    // HSA_PACKET_TYPE_BARRIER_AND (3), barrier=1, acq=SYSTEM(2), rel=SYSTEM(2)
    const uint16_t hdr = make_aql_header(3u, true, kHsaFenceScopeSystem, kHsaFenceScopeSystem);
    __atomic_store_n(&raw16[0], hdr, __ATOMIC_RELEASE);

    __atomic_store_n(q.write_ptr, q.next_write_idx, __ATOMIC_RELEASE);
    __atomic_store_n(q.doorbell, idx, __ATOMIC_RELEASE);
    return true;
}

void KfdRuntime::ring_doorbell(size_t gpu_idx) {
    auto& q = queues_[gpu_idx];
    if (q.next_write_idx == 0) return;
    __atomic_store_n(q.write_ptr, q.next_write_idx, __ATOMIC_RELEASE);
    __atomic_store_n(q.doorbell, q.next_write_idx - 1u, __ATOMIC_RELEASE);
}

bool KfdRuntime::dispatch_async(size_t gpu_idx, const LoadedKernel& kernel,
                                uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                                uint32_t block_x, uint32_t block_y, uint32_t block_z,
                                const void* kernargs, size_t kernarg_bytes,
                                uint32_t dynamic_lds_bytes) {
    if (!enqueue_kernel(gpu_idx, kernel, grid_x, grid_y, grid_z,
                        block_x, block_y, block_z, kernargs, kernarg_bytes,
                        true, dynamic_lds_bytes)) {
        return false;
    }
    return submit_batch(gpu_idx);
}

bool KfdRuntime::wait_idle(size_t gpu_idx, uint64_t timeout_us) {
    auto& q = queues_[gpu_idx];
    auto t0 = std::chrono::steady_clock::now();
    uint32_t spins = 0;
    while (__atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE) > 0) {
        if ((++spins & 1023u) == 0u) {
            auto elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                               std::chrono::steady_clock::now() - t0).count();
            if (static_cast<uint64_t>(elapsed) > timeout_us) {
                std::fprintf(stderr, "[kfd] TIMEOUT waiting for GPU %zu AQL completion (sig=%lld, rptr=%llu, wptr=%llu)\n",
                             gpu_idx,
                             static_cast<long long>(q.completion_sig->value),
                             static_cast<unsigned long long>(*q.read_ptr),
                             static_cast<unsigned long long>(*q.write_ptr));
                for (size_t g = 0; g < queues_.size(); ++g) {
                    std::fprintf(stderr, "  GPU%zu: sig=%lld rptr=%llu wptr=%llu\n",
                                 g, (long long)queues_[g].completion_sig->value,
                                 (unsigned long long)*queues_[g].read_ptr, (unsigned long long)*queues_[g].write_ptr);
                }
                if (p2p_flag_slices_.size() >= 2 && p2p_flag_slices_[0].host_ptr && p2p_flag_slices_[1].host_ptr) {
                    auto* f0 = reinterpret_cast<volatile uint32_t*>(p2p_flag_slices_[0].host_ptr);
                    auto* f1 = reinterpret_cast<volatile uint32_t*>(p2p_flag_slices_[1].host_ptr);
                    std::fprintf(stderr, "  P2P RX flags g0[0..4]=%u,%u,%u,%u,%u | g1[0..4]=%u,%u,%u,%u,%u\n",
                                 f0[0], f0[16], f0[32], f0[48], f0[64], f1[0], f1[16], f1[32], f1[48], f1[64]);
                } else if (auto* fl = mailbox_flags_host()) {
                    std::fprintf(stderr, "  AR flags g0[0..4]=%u,%u,%u,%u,%u | g1[0..4]=%u,%u,%u,%u,%u\n",
                                 fl->epoch[0][0][0], fl->epoch[0][1][0], fl->epoch[0][2][0], fl->epoch[0][3][0], fl->epoch[0][4][0],
                                 fl->epoch[1][0][0], fl->epoch[1][1][0], fl->epoch[1][2][0], fl->epoch[1][3][0], fl->epoch[1][4][0]);
                }
                return false;
            }
        }
#if defined(__x86_64__)
        __builtin_ia32_pause();
#else
        std::this_thread::yield();
#endif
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
    // Cap each kfd_memcpy_u32 dispatch to <= 4 MiB (<0.6 ms) so HWS never CWSR-preempts a huge copy dispatch!
    const size_t chunk_cap = std::min<size_t>(host_pinned_arena_.size, 4ULL * 1024ULL * 1024ULL);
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
    const size_t chunk_cap = std::min<size_t>(host_pinned_arena_.size, 4ULL * 1024ULL * 1024ULL);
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
