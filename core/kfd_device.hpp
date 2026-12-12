// SPDX-License-Identifier: AGPL-3.0-only
// Bare-metal /dev/kfd runtime interface for VegaJet (gfx906 / Vega 20).
// Under VEGAJET_CPU_ONLY=1 every entry point is a clean stub that never opens a device node;
// under VEGAJET_CPU_ONLY=0 this implements the full hardened Linux 7.0 KFD runtime:
//   - 512 MiB 2 MiB-aligned BO chunking in KfdArena
//   - 4 MiB max VRAM upload/download chunks (<0.6 ms)
//   - mlock() + 2 MiB VA isolation for ring/cwsr/ctrl/kernarg
//   - AQL Format 1 pre-init + release fence + atomic 16-bit header write last
//   - Push-Only Dual-BAR0 PEER_BAR_P2P AllReduce mailboxes
//   - AMDGPU MessagePack .amdhsa.kernels ELF parser with HARD runtime private_segment_fixed_size == 0 assert
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vegajet::kfd {

// HSA AQL kernel dispatch packet (64 bytes).
struct alignas(64) AqlDispatchPacket {
    uint16_t header;
    uint16_t setup;
    uint16_t workgroup_size_x, workgroup_size_y, workgroup_size_z;
    uint16_t reserved0;
    uint32_t grid_size_x, grid_size_y, grid_size_z;
    uint32_t private_segment_size;
    uint32_t group_segment_size;
    uint64_t kernel_object;
    uint64_t kernarg_address;
    uint64_t reserved2;
    uint64_t completion_signal;
};
static_assert(sizeof(AqlDispatchPacket) == 64, "AQL packet must be 64 bytes");

// AMD HSA signal layout expected by Vega 20 CP firmware (64 bytes, 64-byte aligned).
struct alignas(64) AmdSignal {
    int64_t kind; // 1 = AMD_SIGNAL_KIND_USER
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

// AMDHSA kernel descriptor (the `.kd` symbol of a code object, 64 bytes).
struct alignas(64) KernelDescriptor {
    uint32_t group_segment_fixed_size;
    uint32_t private_segment_fixed_size;
    uint32_t kernarg_size;
    uint8_t reserved0[4];
    int64_t kernel_code_entry_byte_offset;
    uint8_t reserved1[20];
    uint32_t compute_pgm_rsrc3;
    uint32_t compute_pgm_rsrc1;
    uint32_t compute_pgm_rsrc2;
    uint16_t kernel_code_properties;
    uint16_t kernarg_preload;
    uint8_t reserved2[4];
};
static_assert(sizeof(KernelDescriptor) == 64, "kernel descriptor must be 64 bytes");

constexpr uint16_t kPacketTypeInvalid = 1;
constexpr uint16_t kPacketTypeKernelDispatch = 2;
constexpr uint16_t kPacketTypeBarrierAnd = 3;
constexpr uint16_t kFenceScopeNone = 0;
constexpr uint16_t kFenceScopeAgent = 1;
constexpr uint16_t kFenceScopeSystem = 2;

inline uint16_t make_aql_header(uint16_t type, bool barrier, uint16_t acquire, uint16_t release) {
    return static_cast<uint16_t>((type & 0xFFu) | ((barrier ? 1u : 0u) << 8) | ((acquire & 3u) << 9) |
                                 ((release & 3u) << 11));
}

enum class AllReduceTransport {
    None,
    PeerBarP2P,
    HostPinnedUserptr,
};

constexpr uint32_t kMaxGpus = 4;

// SDMA copy engine: rotating 32-bit fence slots in one 4 KiB VRAM page, and the bounded wait for a fence.
constexpr uint32_t kSdmaFenceSlots = 16;
constexpr uint64_t kSdmaTimeoutUs = 5000000ULL; // 5 s: a stuck SDMA queue is reset, never waited on forever

constexpr uint64_t kArFlagPeerBytes = 4096ULL; // 64 x 64 B isolated MTYPE_UC flag lines per src_rank
constexpr uint64_t kArFlagGpuBytes =
    kMaxGpus * kArFlagPeerBytes; // 16 KiB per dst_rank (indexed by [src_rank][slot & 63])

struct alignas(4096) AllReduceFlags {
    volatile uint32_t epoch[kMaxGpus][kMaxGpus][64][16]; // 16 KiB per dst_rank (64B isolated slots per src_rank)
};

constexpr uint64_t kArSlotBytes = 2ULL * 1048576ULL;      // 2 MiB per ping-pong slot (fits M=512 INT8 AR in 1 slice!)
constexpr uint64_t kArPeerBytes = 2ULL * kArSlotBytes;    // 4 MiB per (dst_rank, src_rank) pair (2 ping-pong slots)
constexpr uint64_t kArGpuBytes = kMaxGpus * kArPeerBytes; // 16 MiB per dst_rank (4 src slots x 2 pp x 2 MiB)

struct alignas(4096) AllReducePayload {
    uint8_t rx_rank[kMaxGpus][kMaxGpus][2][kArSlotBytes]; // 16 MiB per dst_rank
};

struct DeviceInfo {
    uint32_t node_id = 0;
    uint32_t gpu_id = 0;
    uint32_t drm_render_minor = 0;
    uint32_t gfx_target_version = 0; // 90006 for gfx906
    // SDMA v4.0 copy engine firmware version from topology (bits 23:8 of sdma_fw_version; 0 = none reported).
    uint32_t sdma_fw_version = 0;
    uint32_t n_cu = 0;
    uint32_t simd_count = 0;
    uint32_t domain = 0;
    uint32_t location_id = 0;
    uint32_t p2p_links_count = 0;
    uint32_t cwsr_size = 0;
    uint32_t ctl_stack_size = 0;
    uint64_t vram_bytes = 0;
    uint64_t unique_id = 0;
    std::string unique_id_hex; // 16-char lowercase hex from sysfs/KFD
    std::string bdf;           // dddd:bb:dd.f
    double mclk_mhz = 0.0;     // active pp_dpm_mclk MHz (0 if unreadable)
    int drm_fd = -1;
};

struct KfdBuffer {
    uint64_t va = 0;
    uint64_t size = 0;
    uint64_t handle = 0;
    void* host_ptr = nullptr;
    // The host pages belong to the caller (register_userptr_pinned): free_buffer releases the GPU BO and never
    // munlocks, frees or unmaps them.
    bool borrowed_host = false;
    uint32_t owner_gpu_id = 0;
    uint32_t flags = 0;
    bool is_userptr = false;
    bool is_hugetlb = false;
};

// Hot-tensor VA clustering (opt-in). A tiered arena packs every always-touched tensor (dense projections,
// shared experts, router, LM head, KV cache, GDN state, workspace) into [0, hot_limit) -- the first few
// 512 MiB BO chunks -- and pushes sparsely-read data (routed MoE experts, token embedding) above it, so
// the per-token working set spans as few UTCL2 2 MiB translations as possible.
enum class Tier : uint8_t { HOT = 0, COLD = 1 };

constexpr uint64_t kArenaChunkBytes = 512ULL * 1024ULL * 1024ULL; // BO chunk size (vm_fragment_size=9)
constexpr uint64_t kDefaultHotChunks = 5;                         // 2.5 GiB HOT tier by default

// Sizes of the BO chunks init() maps back-to-back for an arena of `arena_bytes`: all chunk_bytes, then one tail.
std::vector<uint64_t> arena_chunk_sizes(uint64_t arena_bytes, uint64_t chunk_bytes = kArenaChunkBytes);

// HOT tier size requested by the environment: VEGAJET_VA_CLUSTER=1 turns clustering on (default
// kDefaultHotChunks chunks), VEGAJET_VA_HOT_MIB=<n> overrides the size. 0 = off (legacy arena).
uint64_t va_cluster_hot_bytes(const char* cluster_env, const char* hot_mib_env);

struct KfdArena {
    KfdBuffer slab;
    std::vector<KfdBuffer> chunks; // <=512 MiB 2 MiB-aligned BOs mapped back-to-back
    uint64_t offset = 0;           // COLD (and untiered) bump cursor, arena-relative
    // Tiering: off while hot_limit == 0 (every call behaves exactly like the untiered arena, `tier` is ignored).
    // On: HOT allocations bump hot_offset inside [0, hot_limit), COLD ones bump offset inside [hot_limit,
    // capacity). A request that does not fit its tier spills into the other one (counted) instead of failing.
    uint64_t hot_limit = 0;
    uint64_t hot_offset = 0;
    Tier default_tier = Tier::COLD; // tier of alloc(bytes, align); enable_tiers() sets HOT
    uint64_t hot_spill_bytes = 0;   // HOT requests served from the COLD tier
    uint64_t cold_spill_bytes = 0;  // COLD requests served from the HOT tier
    // Quarantined [begin, end) arena offsets that alloc() never hands out (HBM2 regions logging correctable
    // errors, found with `vegajet soak`). Set from VEGAJET_VRAM_QUARANTINE="<gpu>:<offset_mib>+<len_mib>[,...]".
    std::vector<std::pair<uint64_t, uint64_t>> quarantine;
    uint64_t alloc(uint64_t bytes, uint64_t align = 4096);
    uint64_t alloc(uint64_t bytes, uint64_t align, Tier tier);
    // Splits a still-empty arena: HOT = hot_bytes rounded up to whole chunk_bytes chunks, so the tier boundary is
    // a BO chunk boundary. Fails (arena unchanged) when the arena is not empty or HOT would not leave a COLD chunk.
    bool enable_tiers(uint64_t hot_bytes, uint64_t chunk_bytes = kArenaChunkBytes);
    bool tiered() const { return hot_limit != 0; }
    void reset() {
        offset = hot_limit;
        hot_offset = 0;
        hot_spill_bytes = cold_spill_bytes = 0;
    }
    uint64_t used() const { return offset - hot_limit + hot_offset; } // bytes handed out (both tiers)
    uint64_t capacity() const { return slab.size; }
    uint64_t hot_used() const { return hot_offset; }
    uint64_t cold_used() const { return offset - hot_limit; }
    // Bump-cursor snapshot for an all-or-nothing group of allocations.
    struct Mark {
        uint64_t offset, hot_offset, hot_spill, cold_spill;
    };
    Mark mark() const { return {offset, hot_offset, hot_spill_bytes, cold_spill_bytes}; }
    void rollback(const Mark& m) {
        offset = m.offset;
        hot_offset = m.hot_offset;
        hot_spill_bytes = m.hot_spill;
        cold_spill_bytes = m.cold_spill;
    }
};

// Scoped default tier: allocations made through alloc(bytes, align) inside the scope land in `tier`.
class ArenaTierScope {
  public:
    ArenaTierScope(KfdArena& a, Tier tier) : a_(a), prev_(a.default_tier) { a_.default_tier = tier; }
    ~ArenaTierScope() { a_.default_tier = prev_; }
    ArenaTierScope(const ArenaTierScope&) = delete;
    ArenaTierScope& operator=(const ArenaTierScope&) = delete;

  private:
    KfdArena& a_;
    Tier prev_;
};

struct LoadedKernel {
    std::string name;
    uint64_t kd_gpu_va = 0;
    uint32_t group_segment_fixed_size = 0;
    uint32_t private_segment_fixed_size = 0;
    uint32_t kernarg_size = 0;
    uint32_t vgpr_count = 0;
    uint32_t sgpr_count = 0;
    // .vgpr_spill_count / .sgpr_spill_count from amdhsa.kernels. Both are gated to 0 at load: with a 0 B private
    // segment gfx9 spills SGPRs into VGPR lanes, so a spilling kernel consumes the lanes its occupancy needs.
    uint32_t vgpr_spill_count = 0;
    uint32_t sgpr_spill_count = 0;
    uint32_t wavefront_size = 64;
    uint32_t max_flat_workgroup_size = 256;
    uint32_t resident_waves_per_simd = 4;
    bool from_msgpack_note = false;
};

struct KfdAqlQueue {
    uint32_t gpu_idx = 0;
    uint32_t queue_id = 0;
    bool queue_active = false;
    bool activation_failed = false;
    uint32_t cwsr_request = 0;
    uint32_t ctl_stack_request = 0;
    uint32_t ring_packets = 2048;
    KfdBuffer ring_buf;
    KfdBuffer eop_buf;
    KfdBuffer cwsr_buf;
    KfdBuffer rw_ptr_buf;
    KfdBuffer kernarg_buf;
    volatile uint64_t* write_ptr = nullptr;
    volatile uint64_t* read_ptr = nullptr;
    volatile uint64_t* doorbell = nullptr;
    void* doorbell_map = nullptr;
    size_t doorbell_map_size = 0;
    uint64_t next_write_idx = 0;
    AmdSignal* completion_sig = nullptr;
    uint64_t kernarg_va = 0;
    void* kernarg_host = nullptr;
    size_t kernarg_capacity = 0;
    uint32_t kernarg_slot = 0;
    uint64_t kernarg_fence_end = 0; // write index immediately after the last submitted completion barrier
    uint64_t forced_flushes = 0;    // ring-full publishes done by aql_wait_space (see below)
};

// SDMA copy queue (KFD_IOC_QUEUE_TYPE_SDMA). Unlike an AQL ring this is a BYTE ring: write/read pointers and
// the doorbell count bytes, and the ring holds SDMA v4.0 packets (core/sdma_packets.hpp) terminated by a fence
// packet the host polls. Created on the first sdma_copy() of a device, never at normal engine init.
struct KfdSdmaQueue {
    uint32_t gpu_idx = 0;
    uint32_t queue_id = 0;
    bool queue_active = false;
    uint32_t ring_bytes = 0;    // kernel ring size (power of two, >= KFD_MIN_QUEUE_RING_SIZE)
    uint32_t max_packet = 0;    // largest copy packet the engine accepts (bytes)
    KfdBuffer ring_buf;         // ring pages (host-visible USERPTR, GPU ring_base_address)
    KfdBuffer rw_ptr_buf;       // wptr @0x38, rptr @0x78
    KfdBuffer fence_buf;        // host page (GPU-visible USERPTR): 32-bit fence words, dword `slot` per submission
    // One cached 4 MiB USERPTR bounce BO: host staging -> VRAM for buffers that are not GPU-visible.
    KfdBuffer bounce_buf;
    void* bounce_host = nullptr;
    std::vector<bool> bounce_page_h2d; // per bounce page: the current content came from the host (H2D)
    volatile uint64_t* write_ptr = nullptr;
    volatile uint64_t* read_ptr = nullptr;
    volatile uint64_t* doorbell = nullptr;
    void* doorbell_map = nullptr;
    size_t doorbell_map_size = 0;
    uint64_t write_cursor = 0;   // bytes ever written: published unwrapped to write_ptr and the doorbell (sdma_v4_0)
    uint64_t fence_seq = 0;      // submissions so far; the fence word of slot s carries seq values
    uint32_t fence_slot = 0;     // next fence word (rotating 16 slots)
    uint64_t copies = 0;         // completed sdma_copy calls
    uint64_t copy_bytes = 0;     // bytes moved by completed sdma_copy calls
};

// Ring-full guard (host-memory logic only, no ioctl; shared by Runtime and the CPU mock-ring test).
// Waits until fewer than ring_packets - keep_free packets are outstanding (bounded by timeout_us). If the ring is
// full of packets that were written but never published (write_ptr/doorbell not yet advanced, e.g. a long token
// enqueued between the early ring_doorbell() and submit_batch()), the CP cannot drain them and the old wait spun
// until its 5 s timeout. Here the written packets are published first (write_ptr, then the doorbell), counted in
// forced_flushes. Every published packet already carries its final header, so this only starts work early.
bool aql_wait_space(KfdAqlQueue& q, uint32_t keep_free, uint64_t timeout_us);

// Resolves default .hsaco directory: cli_override -> $VEGAJET_HSACO_DIR -> build dir -> ./hsaco.
std::string resolve_hsaco_dir(const std::string& cli_override = "");

class Device {
  public:
    Device() = default;
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    // True only in GPU builds with /dev/kfd support compiled in.
    static bool compiled_with_gpu();

    // Read-only topology scan of /sys/class/kfd/kfd/topology/nodes/* (safe without opening /dev/kfd).
    static std::vector<DeviceInfo> scan_gfx906_topology();

    // Opens /dev/kfd with default arena sizing (30.5 GiB ceiling, 64 MiB pinned staging).
    bool open(std::string* err);
    bool init(double vram_arena_gib, size_t host_pinned_mb, std::string* err = nullptr);
    // Load code between these calls. Finish activation before exposing the device.
    bool prepare_compute(double vram_arena_gib, size_t host_pinned_mb, std::string* err);
    bool activate_compute_ranks(size_t count, std::string* err);
    void shutdown();

    // Loads a single unbundled gfx906 .hsaco onto all open GPUs (hard-asserts private_segment_fixed_size == 0!).
    bool load_code_object(const std::string& path, std::string* err);
    bool load_hsaco(size_t gpu_idx, const std::string& path, std::string* err = nullptr);
    // Loads standard VegaJet .hsaco set from hsaco_dir.
    bool load_hsaco_dir(const std::string& hsaco_dir, std::string* err = nullptr);

    // Zero-reload .hsaco hot-reload: drains all active AQL queues, validates & stages the updated .hsaco
    // (re-running the MessagePack 0 B spill + VGPR + code-size gate), then atomically unmaps/frees the old
    // executable BOs without touching the resident weight/KV/scratch VRAM arena.
    bool reload_hsaco(const std::string& module_name, std::string* err = nullptr);
    bool reload_all_hsacos(std::string* err = nullptr);
    std::vector<std::string> loaded_module_names() const;
    uint64_t reload_generation() const { return reload_generation_; }
    // Warm A/B code swap (judge Tier 3): record which kernels run while the model loads and in each sweep run
    // (mark_dispatch_epoch() before every run), then reload every module whose file differs in `dir` (same file
    // names). Refused unless each changed module passes kfd::swap_refusal (core/kfd_swap_guard.hpp): none of its
    // kernels ran during load, and the ones that ran in the previous arm ran in every run of it.
    void record_dispatches(bool on) {
        record_dispatches_ = on;
        dispatch_log_valid_ |= on;
    }
    void mark_dispatch_epoch();
    bool swap_code_dir(const std::string& dir, std::vector<std::string>* swapped, std::string* err = nullptr);

    const LoadedKernel* get_kernel(size_t gpu_idx, const std::string& name) const;
    const std::vector<DeviceInfo>& devices() const { return devices_; }
    size_t num_gpus() const { return devices_.size(); }
    KfdArena& vram_arena(size_t gpu_idx) { return vram_arenas_[gpu_idx]; }
    AllReduceTransport allreduce_transport() const { return transport_; }
    uint64_t mailbox_payload_gpu_va() const { return mailbox_payload_buf_.va; }
    uint64_t mailbox_flags_gpu_va() const { return mailbox_flag_buf_.va; }
    // Base VA of dst's local RX payload mailbox written by src (add (ep & 1) * kArSlotBytes for ping-pong bank).
    uint64_t ar_rx_base_va(size_t dst, size_t src) const {
        if (mailbox_payload_buf_.va == 0 || dst >= kMaxGpus || src >= kMaxGpus) return 0;
        return mailbox_payload_buf_.va + dst * kArGpuBytes + src * kArPeerBytes;
    }
    // VA of dst's local MTYPE_UC flag cacheline signaled by src for logical AR slot `slot`.
    uint64_t ar_flag_va(size_t dst, size_t src, uint32_t slot) const {
        if (mailbox_flag_buf_.va == 0 || dst >= kMaxGpus || src >= kMaxGpus) return 0;
        return mailbox_flag_buf_.va + dst * kArFlagGpuBytes + src * kArFlagPeerBytes + (slot & 63u) * 64ULL;
    }
    // GPU VA and size of the peer-mapped payload slice owned by `gpu_idx` (0 when the transport is not PEER_BAR_P2P).
    uint64_t p2p_payload_slice_va(size_t gpu_idx) const {
        return gpu_idx < p2p_payload_slices_.size() ? p2p_payload_slices_[gpu_idx].va : 0;
    }
    uint64_t p2p_payload_slice_bytes(size_t gpu_idx) const {
        return gpu_idx < p2p_payload_slices_.size() ? p2p_payload_slices_[gpu_idx].size : 0;
    }
    void reset_allreduce_mailboxes();

    const KfdBuffer& host_pinned_arena() const { return host_pinned_arena_; }
    bool alloc_userptr_pinned(uint64_t size, KfdBuffer& out, bool map_all_gpus = true);
    // Queue memory as a KFD GTT BO at a 2 MiB-isolated VA (CPU VA == GPU VA); VEGAJET_QUEUE_USERPTR=1 -> legacy userptr.
    bool alloc_queue_gtt(size_t gpu_idx, uint64_t bytes, uint32_t extra_flags, KfdBuffer& out);
    static bool queue_userptr_mode();
    // Registers pages the caller already owns (page-aligned address, size rounded up to the page) IN PLACE as a USERPTR
    // BO on the first open GPU, exactly as alloc_userptr_pinned registers its own pages: the host address stays valid
    // and unchanged, the GPU reaches them at out.va. free_buffer releases the BO only. No side effects on failure.
    bool register_userptr_pinned(void* address, uint64_t size, KfdBuffer& out, bool map_all_gpus = true);
    // Device primitives; callers validate indices and keep buffers alive through queue completion.
    bool alloc_vram(size_t gpu_idx, uint64_t size, uint32_t extra_flags, KfdBuffer& out, bool map_all_gpus = false);
    bool map_to_gpus(const KfdBuffer& buf, const std::vector<uint32_t>& gpu_ids);
    void free_buffer(KfdBuffer& buf);

    // AQL kernel dispatch
    bool enqueue_kernel(size_t gpu_idx, const LoadedKernel& kernel, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                        uint32_t block_x, uint32_t block_y, uint32_t block_z, const void* kernargs,
                        size_t kernarg_bytes, bool barrier = true, uint32_t dynamic_lds_bytes = 0);
    bool submit_batch(size_t gpu_idx);
    void ring_doorbell(size_t gpu_idx);
    bool wait_idle(size_t gpu_idx, uint64_t timeout_us = 10000000ULL);
    bool dispatch_async(size_t gpu_idx, const LoadedKernel& kernel, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                        uint32_t block_x, uint32_t block_y, uint32_t block_z, const void* kernargs,
                        size_t kernarg_bytes, uint32_t dynamic_lds_bytes = 0);
    bool dispatch_sync(size_t gpu_idx, const LoadedKernel& kernel, uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                       uint32_t block_x, uint32_t block_y, uint32_t block_z, const void* kernargs, size_t kernarg_bytes,
                       uint32_t dynamic_lds_bytes = 0);

    // 4 MiB chunk-capped VRAM transfers (safe against Linux 7.0 CWSR preemption)
    bool upload_to_vram(size_t gpu_idx, uint64_t dst_vram_va, const void* src, size_t bytes);
    bool download_from_vram(size_t gpu_idx, void* dst, uint64_t src_vram_va, size_t bytes);

    // ---- SDMA copy queue (gfx906 SDMA v4.0) ----------------------------------------------------------------
    // The queue is created on the first sdma_copy() and lives until shutdown()/~Device; nothing else in the
    // runtime creates or depends on it. Engine copies are synchronous: the call returns after the queue's fence
    // packet has been observed, so stale bytes are flushed for every later transfer.
    // sdma_copy: engine copy [src_va, src_va+bytes) -> [dst_va, dst_va+bytes); `src_host`/`dst_host` are the host
    // addresses of those ranges when they are pinned USERPTR arena pages (nullptr = pure VRAM/GTT VA). bytes must be
    // a multiple of 4; hosts without an SDMA ring, unaligned ranges and timeouts return false with `err`.
    bool sdma_available() const { return !sdma_.empty() && sdma_[0].queue_active; }
    // The device error why the SDMA queue could not be created, or "no SDMA queue yet" before the first sdma_copy.
    const std::string& sdma_unavailable_reason() const;
    bool sdma_copy(size_t gpu_idx, uint64_t dst_va, uint64_t src_va, uint64_t bytes, const void* src_host = nullptr,
                   void* dst_host = nullptr, std::string* err = nullptr);
    // Upload `bytes` from host memory `src` into GPU VA `dst_va` through the SDMA engine (host staging buffer when
    // `src` is not registered GPU-visible). Returns false when no SDMA queue can be created.
    bool sdma_upload(size_t gpu_idx, uint64_t dst_va, const void* src, uint64_t bytes, std::string* err = nullptr);
    bool sdma_download(size_t gpu_idx, void* dst, uint64_t src_va, uint64_t bytes, std::string* err = nullptr);
    // Established engine sizes: @c max_packet is the largest single copy packet, @c ring_bytes the byte ring.
    // Both 0 when no queue exists. Exposed for the bench's JSON and the VJ-400 upload adapter.
    struct SdmaInfo {
        bool created = false;
        uint32_t ring_bytes = 0;
        uint32_t max_packet = 0;
        uint32_t fence_slots = 0;
        uint64_t copies = 0;
        uint64_t copy_bytes = 0;
        std::string error;
    };
    SdmaInfo sdma_info(size_t gpu_idx = 0) const;

  private:
    friend class Runtime; // internal executor facade; never part of the shared ABI
    friend struct QueueStartupTest;
    struct LoadedModule {
        std::string name;
        std::string path;
        std::vector<KfdBuffer> code_buffers;
        std::vector<std::string> kernel_names;
    };

#ifndef VEGAJET_CPU_ONLY
    uint64_t reserve_va(uint64_t size, uint64_t align = 0x200000ULL);
    bool prepare_aql_queue(size_t gpu_idx);
    bool activate_aql_queue(size_t gpu_idx);
    void destroy_aql_queue(size_t gpu_idx);
    bool create_sdma_queue(size_t gpu_idx);
    void destroy_sdma_queue(size_t gpu_idx);
    // Makes [va, va+bytes) host-visible: true when the range is already GPU-visible (paste it directly).
    // Otherwise copies through the queue's bounce BO in chunks and sets the bounce offsets to transfer.
    bool sdma_stage_in(size_t gpu_idx, uint64_t va, const void* host, uint64_t bytes, uint64_t& bounce_src,
                       uint64_t& bounce_dst, uint64_t& bounce_bytes, std::string* err);
    bool sdma_squash(size_t gpu_idx, uint64_t dst_va, uint64_t src_va, uint64_t bytes, const void* src_host,
                     void* dst_host, std::string* err);
    bool setup_allreduce_mailbox();
    bool load_hsaco_staged(size_t gpu_idx, const std::string& path, KfdBuffer& out_buf,
                           std::unordered_map<std::string, LoadedKernel>& out_kernels, std::string* err);
#endif

    int kfd_fd_ = -1;
    // VEGAJET_DISPATCH_LOG=<file>: unbuffered host-side journal, one record per enqueue (E), submit (S) and completed
    // wait (C), written before the action reaches the GPU so a fault can be attributed to a dispatch boundary.
    int dlog_fd_ = -1;
    uint64_t dlog_seq_ = 0;
    std::vector<DeviceInfo> devices_;
    std::vector<uint32_t> all_gpu_ids_;
    std::vector<KfdArena> vram_arenas_;
    std::vector<KfdAqlQueue> queues_;
    std::vector<KfdSdmaQueue> sdma_;         // per GPU, created on demand by the first sdma_copy()
    std::vector<std::string> sdma_errors_;   // per GPU: why create_sdma_queue() failed ("" = not attempted/fine)
    std::vector<KfdBuffer> code_buffers_;
    std::vector<LoadedModule> loaded_modules_;
    std::string last_hsaco_dir_;
    uint64_t reload_generation_ = 0;
    bool record_dispatches_ = false;
    bool dispatch_log_valid_ = false;
    bool load_closed_ = false;                         // the load epoch ends at the first epoch mark or swap
    std::unordered_set<std::string> dispatched_names_;  // current epoch
    std::unordered_set<std::string> load_names_;        // kernels that ran while the model loaded
    std::vector<std::unordered_set<std::string>> run_epochs_;  // one per sweep run since the last swap
    void close_dispatch_epoch();
    std::vector<std::unordered_map<std::string, LoadedKernel>> kernels_;

    KfdBuffer host_pinned_arena_;
    KfdBuffer mailbox_payload_buf_;
    KfdBuffer mailbox_flag_buf_;
    std::vector<KfdBuffer> p2p_payload_slices_;
    std::vector<KfdBuffer> p2p_flag_slices_;
    AllReduceTransport transport_ = AllReduceTransport::HostPinnedUserptr;

    uint64_t va_cursor_ = 0;
    uint64_t va_limit_ = 0;
    bool open_ = false;
    size_t active_compute_ranks_ = 0;
};

} // namespace vegajet::kfd