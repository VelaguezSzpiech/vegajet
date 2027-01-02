#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi50 {

// ============================================================================
// HSA AQL & Kernel Descriptor ABI (AMDHSA Code Object v3-v5 / gfx906 Vega 20)
// ============================================================================
struct alignas(64) HsaKernelDispatchPacket {
    uint16_t header;
    uint16_t setup;
    uint16_t workgroup_size_x;
    uint16_t workgroup_size_y;
    uint16_t workgroup_size_z;
    uint16_t reserved0;
    uint32_t grid_size_x;
    uint32_t grid_size_y;
    uint32_t grid_size_z;
    uint32_t private_segment_size;
    uint32_t group_segment_size;
    uint64_t kernel_object;
    uint64_t kernarg_address;
    uint64_t reserved2;
    uint64_t completion_signal;
};
static_assert(sizeof(HsaKernelDispatchPacket) == 64, "AQL packet must be 64 bytes");

// AMD HSA signal layout expected by Vega 20 CP firmware (64 bytes, 64-byte aligned)
struct alignas(64) AmdSignal {
    int64_t  kind;                 // 1 = AMD_SIGNAL_KIND_USER
    union {
        volatile int64_t value;
        volatile uint64_t* legacy_hardware_doorbell_ptr;
    };
    uint64_t event_mailbox_ptr;
    uint32_t event_id;
    uint32_t reserved1;
    uint64_t start_ts;
    uint64_t end_ts;
    uint64_t queue_ptr;
    uint32_t reserved3[2];
};
static_assert(sizeof(AmdSignal) == 64, "AmdSignal must be 64 bytes");

// AMDHSA Kernel Descriptor (.kd symbol in .rodata of .hsaco ELF)
struct alignas(64) AmdhsaKernelDescriptor {
    uint32_t group_segment_fixed_size;
    uint32_t private_segment_fixed_size;
    uint32_t kernarg_size;
    uint8_t  reserved0[4];
    int64_t  kernel_code_entry_byte_offset;
    uint8_t  reserved1[20];
    uint32_t compute_pgm_rsrc3;
    uint32_t compute_pgm_rsrc1;
    uint32_t compute_pgm_rsrc2;
    uint16_t kernel_code_properties;
    uint16_t kernarg_preload;
    uint8_t  reserved2[4];
};
static_assert(sizeof(AmdhsaKernelDescriptor) == 64, "Kernel descriptor must be 64 bytes");

constexpr uint16_t kHsaPacketTypeInvalid        = 1;
constexpr uint16_t kHsaPacketTypeKernelDispatch = 2;
constexpr uint16_t kHsaFenceScopeNone           = 0;
constexpr uint16_t kHsaFenceScopeAgent          = 1;
constexpr uint16_t kHsaFenceScopeSystem         = 2;

inline uint16_t make_aql_header(uint16_t type, bool barrier, uint16_t acq_scope, uint16_t rel_scope) {
    return static_cast<uint16_t>(
        (type & 0xFFu) |
        ((barrier ? 1u : 0u) << 8) |
        ((acq_scope & 0x3u) << 9) |
        ((rel_scope & 0x3u) << 11)
    );
}

// ============================================================================
// Dual-Path AllReduce Transport Mode
// ============================================================================
enum class AllReduceTransport {
    kPeerBarP2P,        // KFD_IOC_ALLOC_MEM_FLAGS_VRAM | PUBLIC | COHERENT | UNCACHED (when p2p_links > 0)
    kHostPinnedUserptr, // mlock() + KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | COHERENT | UNCACHED (X399 fallback)
};

// Shared mailbox slot layout (64-byte cache-line isolated per GPU rank)
constexpr uint32_t kMaxGpus = 4;
constexpr uint32_t kMailboxMaxElems = 16384; // Up to 16384 FP16 elements (32 KiB) per rank slot

struct alignas(64) AllReduceMailbox {
    volatile uint32_t epoch[kMaxGpus][16];    // One 64-byte cache line per rank to avoid false sharing
    uint16_t          payload[kMaxGpus][kMailboxMaxElems]; // FP16 partial sums per rank
    uint16_t          reduced[kMailboxMaxElems];           // Reduced FP16 output (optional broadcast)
};

// Lever 2/6 Push-Only Dual-BAR Split-MTYPE Interconnect Buffers:
// - AllReduceFlags:   4 KiB per dst_rank (in PEER_BAR_P2P, dst_rank's page lives in dst_rank's OWN local VRAM!)
// - AllReducePayload: 128 KiB per dst_rank (in PEER_BAR_P2P, dst_rank's slice lives in dst_rank's OWN local VRAM!)
//   -> Sender does 100% POSTED PCIe writes to peer's BAR0; Receiver polls & reads 100% from its OWN local HBM2!
struct alignas(4096) AllReduceFlags {
    volatile uint32_t epoch[kMaxGpus][64][16]; // 4 KiB per dst_rank (slot 0..15 = 64B cacheline each)
};

struct alignas(4096) AllReducePayload {
    uint8_t rx_rank[kMaxGpus][2][1048576]; // 2 MiB per dst_rank (2 ping-pong slots x 1 MiB -> supports M<=64 FP32/FP16/INT8!)
};

// ============================================================================
// KFD Topology & GPU Device Representation
// ============================================================================
struct KfdGpuInfo {
    uint32_t    node_id = 0;
    uint32_t    gpu_id = 0;
    uint32_t    drm_render_minor = 0;
    uint32_t    gfx_target_version = 0;
    uint32_t    simd_count = 0;
    uint32_t    cu_count() const { return (simd_count > 0u) ? (simd_count / 4u) : 60u; }
    uint32_t    location_id = 0;
    uint32_t    p2p_links_count = 0;
    uint32_t    cwsr_size = 0;
    uint32_t    ctl_stack_size = 0;
    uint64_t    vram_bytes = 0;
    uint64_t    gpuvm_base = 0;
    uint64_t    gpuvm_limit = 0;
    uint64_t    scratch_base = 0;
    uint64_t    lds_base = 0;
    int         drm_fd = -1;
};

struct KfdBuffer {
    uint64_t va = 0;
    uint64_t size = 0;
    uint64_t handle = 0;
    void*    host_ptr = nullptr; // non-null for mmap'd GTT/VRAM-BAR or USERPTR
    uint32_t owner_gpu_id = 0;
    uint32_t flags = 0;
    bool     is_userptr = false;
    bool     is_hugetlb = false;
};

struct KfdArena {
    KfdBuffer slab;
    std::vector<KfdBuffer> chunks; // Contiguous <=512 MiB BOs mapped back-to-back at slab.va (avoids Linux 7.0 vm_block_size=11 4 GiB Huge-PDE aliasing!)
    uint64_t  offset = 0;
    uint64_t  alloc(uint64_t bytes, uint64_t align = 4096);
    void      reset() { offset = 0; }
    uint64_t  used() const { return offset; }
    uint64_t  capacity() const { return slab.size; }
};

struct LoadedKernel {
    std::string name;
    uint64_t    kd_gpu_va = 0;
    uint32_t    group_segment_fixed_size = 0;
    uint32_t    private_segment_fixed_size = 0;
    uint32_t    kernarg_size = 0;
    uint32_t    vgpr_count = 0;
    uint32_t    sgpr_count = 0;
    uint32_t    wavefront_size = 64;
    uint32_t    max_flat_workgroup_size = 256;
    uint32_t    resident_waves_per_simd = 4; // Vega 20 4-VGPR / 16-SGPR occupancy granule
    bool        from_msgpack_note = false;   // true if verified from NT_AMDGPU_METADATA MessagePack note!

    uint32_t resident_wgs_per_cu(uint32_t wg_threads = 256u) const {
        const uint32_t waves_wg = std::max<uint32_t>(1u, (wg_threads + wavefront_size - 1u) / wavefront_size);
        const uint32_t by_waves = (resident_waves_per_simd * 4u) / waves_wg;
        const uint32_t lds_alloc = (group_segment_fixed_size == 0u) ? 0u : ((group_segment_fixed_size + 255u) & ~255u);
        const uint32_t by_lds = (lds_alloc == 0u) ? 40u : (65536u / lds_alloc);
        return std::min(by_waves, by_lds);
    }
};

struct KfdAqlQueue {
    uint32_t  gpu_idx = 0;
    uint32_t  queue_id = 0;
    bool      queue_active = false;
    uint32_t  ring_packets = 2048;
    KfdBuffer ring_buf;      // 128 KiB AQL ring (2048 x 64 B packets)
    KfdBuffer eop_buf;       // 4 KiB EOP buffer in VRAM
    KfdBuffer cwsr_buf;      // CWSR context save/restore buffer (when required)
    KfdBuffer rw_ptr_buf;    // 4 KiB single-page coherent control buffer (write_ptr, read_ptr, signals)
    KfdBuffer kernarg_buf;   // 1 MiB coherent USERPTR kernarg ring (2048 slots x 512 B)
    volatile uint64_t* write_ptr = nullptr;
    volatile uint64_t* read_ptr  = nullptr;
    volatile uint64_t* doorbell  = nullptr;
    void*     doorbell_map = nullptr;
    size_t    doorbell_map_size = 0;
    uint64_t  next_write_idx = 0;
    AmdSignal* completion_sig = nullptr;
    uint64_t  kernarg_va = 0;
    void*     kernarg_host = nullptr;
    size_t    kernarg_capacity = 0;
    uint32_t  kernarg_slot = 0;
};

// ============================================================================
// Bare-Metal /dev/kfd Runtime Class
// ============================================================================
class KfdRuntime {
public:
    KfdRuntime() = default;
    ~KfdRuntime();

    KfdRuntime(const KfdRuntime&) = delete;
    KfdRuntime& operator=(const KfdRuntime&) = delete;

    // Read-only topology scan of /sys/class/kfd/kfd/topology/nodes/* (safe without opening /dev/kfd)
    static std::vector<KfdGpuInfo> scan_gfx906_topology();

    // Initialize /dev/kfd, acquire DRM VMs, allocate flat VRAM arenas, setup dual-path AllReduce mailbox & AQL queues
    // vram_arena_gib: default 31.0 GiB ceiling (or smaller e.g. 2.0 GiB for unit tests/benchmarks)
    bool init(double vram_arena_gib = 4.0, size_t host_pinned_mb = 256);
    void shutdown();

    size_t num_gpus() const { return gpus_.size(); }
    const KfdGpuInfo& gpu(size_t idx) const { return gpus_[idx]; }
    KfdArena& vram_arena(size_t idx) { return vram_arenas_[idx]; }
    AllReduceTransport allreduce_transport() const { return transport_; }
    const KfdBuffer& host_pinned_arena() const { return host_pinned_arena_; }
    AllReduceMailbox* mailbox_host() const { return reinterpret_cast<AllReduceMailbox*>(mailbox_buf_.host_ptr); }
    uint64_t mailbox_gpu_va() const { return mailbox_buf_.va; }
    AllReduceFlags* mailbox_flags_host() const { return reinterpret_cast<AllReduceFlags*>(mailbox_flag_buf_.host_ptr); }
    uint64_t mailbox_flags_gpu_va() const { return mailbox_flag_buf_.va; }
    AllReducePayload* mailbox_payload_host() const { return reinterpret_cast<AllReducePayload*>(mailbox_payload_buf_.host_ptr); }
    uint64_t mailbox_payload_gpu_va() const { return mailbox_payload_buf_.va; }
    bool mailbox_payload_hugetlb() const { return mailbox_payload_buf_.is_hugetlb; }
    void reset_allreduce_mailboxes();

    // Memory allocation & mapping
    bool alloc_vram(size_t gpu_idx, uint64_t size, uint32_t extra_flags, KfdBuffer& out, bool map_all_gpus = false);
    bool alloc_gtt(size_t gpu_idx, uint64_t size, uint32_t extra_flags, KfdBuffer& out, bool map_all_gpus = false);
    bool alloc_userptr_pinned(uint64_t size, KfdBuffer& out, bool map_all_gpus = true);
    bool alloc_userptr_nc_hugepage(uint64_t size, KfdBuffer& out, bool map_all_gpus = true);
    bool map_to_gpus(const KfdBuffer& buf, const std::vector<uint32_t>& gpu_ids);
    void free_buffer(KfdBuffer& buf);

    // Load a compiled unbundled gfx906 ELF .hsaco onto a specific GPU
    bool load_hsaco(size_t gpu_idx, const std::string& hsaco_path);
    const LoadedKernel* get_kernel(size_t gpu_idx, const std::string& name) const;

    // AQL kernel dispatch (async submit + wait, plus zero-bubble pipelined batch enqueue!)
    bool dispatch_async(size_t gpu_idx, const LoadedKernel& kernel,
                        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                        uint32_t block_x, uint32_t block_y, uint32_t block_z,
                        const void* kernargs, size_t kernarg_bytes,
                        uint32_t dynamic_lds_bytes = 0);
    // Pipelined zero-bubble enqueue: writes AQL packet with barrier=1, no doorbell ring yet
    bool enqueue_kernel(size_t gpu_idx, const LoadedKernel& kernel,
                        uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                        uint32_t block_x, uint32_t block_y, uint32_t block_z,
                        const void* kernargs, size_t kernarg_bytes,
                        bool barrier = true, uint32_t dynamic_lds_bytes = 0);
    // Appends a BARRIER_AND completion packet and rings the MMIO doorbell ONCE for all queued packets
    bool submit_batch(size_t gpu_idx);
    // Rings the MMIO doorbell for already-enqueued packets without emitting a completion barrier (overlaps CPU enqueue with GPU!)
    void ring_doorbell(size_t gpu_idx);
    bool wait_idle(size_t gpu_idx, uint64_t timeout_us = 10000000ULL);
    bool dispatch_sync(size_t gpu_idx, const LoadedKernel& kernel,
                       uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                       uint32_t block_x, uint32_t block_y, uint32_t block_z,
                       const void* kernargs, size_t kernarg_bytes,
                       uint32_t dynamic_lds_bytes = 0);

    // Copy helper using CPU-mapped staging buffer or direct BAR mapping
    bool upload_to_vram(size_t gpu_idx, uint64_t dst_vram_va, const void* src, size_t bytes);
    bool download_from_vram(size_t gpu_idx, void* dst, uint64_t src_vram_va, size_t bytes);

private:
    uint64_t reserve_va(uint64_t size, uint64_t align = 0x200000ULL);
    bool create_aql_queue(size_t gpu_idx);
    void destroy_aql_queue(size_t gpu_idx);
    bool setup_allreduce_mailbox();

    int kfd_fd_ = -1;
    std::vector<KfdGpuInfo> gpus_;
    std::vector<uint32_t> all_gpu_ids_;
    std::vector<KfdArena> vram_arenas_;
    std::vector<KfdAqlQueue> queues_;
    std::vector<KfdBuffer> code_buffers_;
    std::vector<std::unordered_map<std::string, LoadedKernel>> kernels_;

    KfdBuffer host_pinned_arena_;
    KfdBuffer mailbox_buf_;
    KfdBuffer mailbox_payload_buf_;
    KfdBuffer mailbox_flag_buf_;
    std::vector<KfdBuffer> p2p_payload_slices_;
    std::vector<KfdBuffer> p2p_flag_slices_;
    AllReduceTransport transport_ = AllReduceTransport::kHostPinnedUserptr;

    uint64_t va_cursor_ = 0;
    uint64_t va_limit_  = 0;
    bool initialized_   = false;
};

} // namespace mi50
