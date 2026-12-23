// SPDX-License-Identifier: AGPL-3.0-only
#include "core/kfd_device.hpp"
#include "core/forensic_timeout.hpp"
#include "core/quiesce.hpp"
#include "core/moe_dot8_select.hpp"
#include "core/kfd_swap_guard.hpp"
#include "core/kfd_aql.hpp"
#include "core/ds41_aql_moe.hpp"
#include "core/kfd_dirty_words.hpp"
#include "core/ds41_raw_fast_replay.hpp"
#include "core/vj_preflight_guards.hpp"
#include "core/kfd_queue_memory.hpp"
#include "core/gpu_select.hpp"
#include "core/hsaco_gate.hpp"
#include "core/prefill_toggles.hpp"
#include "core/sdma_packets.hpp"

#include <array>
#include <map>
#include <algorithm>
#include <atomic>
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

#endif

namespace vegajet::kfd {

bool ds41_fast_submit_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("VJ_DS41_VERIFY_FAST_SUBMIT");
        return v && !std::strcmp(v, "1");
    }();
    return enabled;
}

bool aql_dirty_word_patch_enabled() {
    static const bool enabled = [] {
        const char* v = std::getenv("VJ_AQL_DIRTY_WORD_PATCH");
        // Explicit 0 retains the stock staging control for seeded replay A/B.
        return v ? !std::strcmp(v, "1") : rawfast::seeded_raw_fast_replay_enabled();
    }();
    return enabled;
}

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

namespace {
std::atomic<bool> g_kfd_poisoned{false};
std::atomic<uint64_t> g_release_refusals{0};
}
uint64_t Device::release_refusal_count() { return g_release_refusals.load(std::memory_order_acquire); }
bool Device::process_poisoned() { return g_kfd_poisoned.load(std::memory_order_acquire); }
void Device::quarantine_uncertain_submission() {
    g_kfd_poisoned.store(true, std::memory_order_release);
    std::fprintf(stderr, "[vegajet::kfd] uncertain submission; process quarantined, restart required\n");
}

// ---- Process-lifetime BO ownership registry -------------------------------------------------------------------
// Static storage only: nothing here allocates, so it can be used after an ioctl and it outlives every Device,
// vector and KfdBuffer. A record is reserved BEFORE the ALLOC ioctl, becomes Live when the kernel returns a
// handle, and is removed only after UNMAP (exact confirmed set, rc==0 and full n_success) and FREE (rc==0) were
// both verified. Anything else turns it Quarantined for the rest of the process.
namespace {
constexpr size_t kBoRegistryCap = 16384;
constexpr size_t kBoMaxMapped   = 16;
// Releasing: UNMAP/FREE of this record is in flight on some thread (the lock is NOT held across those ioctls). Any other
// release or map of the same BO refuses without side effects; the owner of the transition either clears the record
// (FREE verified) or turns it Quarantined, never leaves it Releasing.
enum : uint8_t { kBoFree = 0, kBoReserved = 1, kBoLive = 2, kBoQuarantined = 3, kBoReleasing = 4 };
constexpr bool bo_occupied(uint8_t st) { return st == kBoLive || st == kBoQuarantined || st == kBoReleasing; }
struct BoRecord {
    uint8_t state = kBoFree;
    bool borrowed = false;
    bool map_uncertain = false;
    bool map_busy = false;               // a MAP ioctl for this BO is in flight (lock not held)
    uint8_t n_mapped = 0;
    uint32_t mapped[kBoMaxMapped] = {};   // GPU ids whose MAP the kernel confirmed in full
    uint64_t handle = 0, va = 0, size = 0;
    uintptr_t host = 0;
    uint64_t host_len = 0;
    uint32_t nonce = 0;                  // Device lifetime that allocated it (J1)
};
BoRecord g_bo[kBoRegistryCap];
std::atomic_flag g_bo_lock = ATOMIC_FLAG_INIT;
struct BoLock {
    BoLock() { while (g_bo_lock.test_and_set(std::memory_order_acquire)) {} }
    ~BoLock() { g_bo_lock.clear(std::memory_order_release); }
};
[[maybe_unused]] long bo_reserve() {
    BoLock l;
    for (size_t i = 0; i < kBoRegistryCap; ++i)
        if (g_bo[i].state == kBoFree) { g_bo[i] = BoRecord{}; g_bo[i].state = kBoReserved; return static_cast<long>(i); }
    return -1;
}
[[maybe_unused]] void bo_abort(long i) {
    BoLock l;
    if (i >= 0 && g_bo[i].state == kBoReserved) g_bo[i] = BoRecord{};
}
[[maybe_unused]] void bo_commit(long i, uint64_t handle, uint64_t va, uint64_t size, const void* host, uint64_t host_len,
                                bool borrowed, uint32_t nonce) {
    bool duplicate = false;
    {
        BoLock l;
        BoRecord& r = g_bo[i];
        r.handle = handle; r.va = va; r.size = size;
        r.host = reinterpret_cast<uintptr_t>(host); r.host_len = host_len; r.borrowed = borrowed; r.nonce = nonce;
        r.state = kBoLive;
        // A handle that is still owned by another record means the kernel's handle space and ours disagree: neither
        // record can be told apart by key any more. Quarantine both, never shadow one with the other.
        for (size_t k = 0; k < kBoRegistryCap; ++k)
            if (static_cast<long>(k) != i && bo_occupied(g_bo[k].state) && g_bo[k].handle == handle) {
                g_bo[k].state = kBoQuarantined;
                g_bo[k].map_uncertain = true;
                duplicate = true;
            }
        if (duplicate) { r.state = kBoQuarantined; r.map_uncertain = true; }
    }
    if (duplicate) {
        g_kfd_poisoned.store(true, std::memory_order_release);
        std::fprintf(stderr,
                     "[vegajet::kfd] QUARANTINE type=BO op=ALLOC duplicate handle=%llu va=0x%llx size=%llu: "
                     "both records and their memory left to process teardown\n",
                     static_cast<unsigned long long>(handle), static_cast<unsigned long long>(va),
                     static_cast<unsigned long long>(size));
    }
}
// Host pages attached after the ALLOC (queue/CWSR/VRAM mappings made once the handle exists).
[[maybe_unused]] void bo_set_host(uint64_t handle, const void* host, uint64_t host_len) {
    BoLock l;
    // Only a record without host pages yet: with (quarantined) duplicate handles the older record keeps its own pages.
    for (auto& r : g_bo)
        if (bo_occupied(r.state) && r.handle == handle && r.host == 0) { r.host = reinterpret_cast<uintptr_t>(host); r.host_len = host_len; return; }
}
// The handle alone is not an identity (the kernel recycles freed handles): the caller's descriptor must also agree on
// va, size and, when it carries host pages, on the host pointer. Mismatch = not this BO's owner: -1, no side effect.
// J1: the owning Device lifetime's nonce is part of the key (a stale copy of a dead lifetime has a different one, even
// when handle/va/size/host were all reused). 0 never matches.
[[maybe_unused]] long bo_find_locked(uint64_t handle, uint64_t va, uint64_t size, const void* host, uint32_t nonce) {
    for (size_t i = 0; i < kBoRegistryCap; ++i) {
        const BoRecord& r = g_bo[i];
        if (!bo_occupied(r.state) || r.handle != handle) continue;
        if (r.va != va || r.size != size || nonce == 0 || r.nonce != nonce) continue;
        if (host != nullptr && reinterpret_cast<uintptr_t>(host) != r.host) continue;
        return static_cast<long>(i);
    }
    return -1;
}
[[maybe_unused]] void bo_quarantine(long i, const char* op, int err) {
    uint64_t h = 0, va = 0, sz = 0; unsigned mapped = 0; int borrowed = 0;
    {
        BoLock l;
        BoRecord& r = g_bo[i];
        r.state = kBoQuarantined;
        r.map_busy = false;
        h = r.handle; va = r.va; sz = r.size; mapped = r.n_mapped; borrowed = r.borrowed;
    }
    g_kfd_poisoned.store(true, std::memory_order_release);
    std::fprintf(stderr,
                 "[vegajet::kfd] QUARANTINE type=BO op=%s handle=%llu va=0x%llx size=%llu mapped=%u borrowed=%d errno=%d: "
                 "memory and host pages left to process teardown\n",
                 op, static_cast<unsigned long long>(h), static_cast<unsigned long long>(va),
                 static_cast<unsigned long long>(sz), mapped, borrowed, err);
}
// Queue buffers are the Device's own members. The only drift healed is a va drift of a member the CURRENT Device lifetime
// owns (descriptor nonce == owner nonce) whose other anchors still agree with the unique Live record of that handle:
// same nonce, same size and same host pages. Anything else (stale lifetime, host-less member, size/host drift, a handle the
// kernel recycled to someone else's BO) is not adopted: the identity-checked release refuses it, with no ioctl.
// The copy is never rewritten from a record it does not match, and the nonce is never copied from the registry.
[[maybe_unused]] void bo_adopt_descriptor(KfdBuffer& b, uint32_t owner_nonce) {
    if (b.handle == 0 || b.host_ptr == nullptr || owner_nonce == 0 || b.lifetime_nonce() != owner_nonce) return;
    uint64_t old_va = b.va, new_va = b.va;
    {
        BoLock l;
        long found = -1;
        for (size_t i = 0; i < kBoRegistryCap; ++i)
            if (bo_occupied(g_bo[i].state) && g_bo[i].handle == b.handle) { if (found >= 0) return; found = static_cast<long>(i); }
        if (found < 0) return;
        const BoRecord& r = g_bo[found];
        if (r.state != kBoLive || r.nonce != owner_nonce || r.size != b.size || r.host != reinterpret_cast<uintptr_t>(b.host_ptr)) return;
        new_va = r.va;
    }
    if (new_va == old_va) return;
    b.va = new_va;
    std::fprintf(stderr, "[vegajet::kfd] queue descriptor drift healed: handle=%llu va 0x%llx -> 0x%llx\n",
                 static_cast<unsigned long long>(b.handle), static_cast<unsigned long long>(old_va), static_cast<unsigned long long>(new_va));
}
} // namespace

bool Device::host_range_retained(const void* p, uint64_t n) {
    if (!p || n == 0) return false;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    const uintptr_t b = a + static_cast<uintptr_t>(n) < a ? UINTPTR_MAX : a + static_cast<uintptr_t>(n);
    BoLock l;
    for (const auto& r : g_bo) {
        if (!bo_occupied(r.state) || r.host == 0) continue;
        const uintptr_t e = r.host + static_cast<uintptr_t>(r.host_len) < r.host ? UINTPTR_MAX : r.host + static_cast<uintptr_t>(r.host_len);
        if (a < e && r.host < b) return true;
    }
    return false;
}
size_t Device::retained_buffer_count() {
    BoLock l;
    size_t n = 0;
    for (const auto& r : g_bo) n += bo_occupied(r.state);
    return n;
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

// Ring-guard plumbing (Ledger D2). aql_wait_space above bounds (next_write_idx - read_ptr) but can only free room
// by publishing, so it cannot bound one un-flushed submission; AqlRingGuard (core/kfd_aql_ring_guard.h) can.
// VJ_AQL_RING_GUARD=flush|error|off, parsed once. The default flushes instead of ever wrapping the ring.
AqlGuardMode aql_ring_guard_mode() {
    static const AqlGuardMode mode = [] {
        const char* e = std::getenv("VJ_AQL_RING_GUARD");
        if (e && *e && !aql_guard_streq(e, "flush") && !aql_guard_streq(e, "error") && !aql_guard_streq(e, "off"))
            std::fprintf(stderr, "[vegajet::kfd] VJ_AQL_RING_GUARD='%s' is not flush|error|off: using flush\n", e);
        return aql_guard_mode_from_name(e);
    }();
    return mode;
}

bool aql_ring_guard_verbose() {
    static const bool on = toggles::env_on(std::getenv("VJ_AQL_RING_GUARD_VERBOSE"));
    return on;
}

// The ledger diagnostic: exact packet count vs ring capacity, then the action the guard took.
void aql_ring_guard_report(size_t gpu_idx, const AqlRingGuard& g, GuardAction action) {
    std::fprintf(stderr,
                 "[vegajet::kfd] AQL RING GUARD: gpu=%zu pending=%u limit=%u capacity=%u reserve=%u remaining=%d "
                 "action=%s forced_flushes=%llu\n",
                 gpu_idx, g.pending, g.limit, g.capacity, g.reserve, static_cast<int>(g.remaining()),
                 aql_guard_action_name(action), static_cast<unsigned long long>(g.forced_flushes));
}

#ifndef VEGAJET_CPU_ONLY
// Publishes every staged packet, then waits (bounded) until the command processor has fetched all of them, so the
// ring is empty and the slot the next window writes cannot still hold an unfetched packet. Bounded spin in the
// aql_wait_space style. Packet consumption is not kernel completion: the waves keep running.
bool Device::aql_guard_flush_and_drain(KfdAqlQueue& q, size_t gpu_idx, uint64_t timeout_us, const char* phase) {
    const uint64_t target = q.next_write_idx;
    if (!q.read_ptr || !aql_publish_packets(q)) {
        report_queue_failure(*this, active_compute_ranks_, gpu_idx, phase, [] {});
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const uint64_t read = __atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE);
        if (read >= target) break;
        if (static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count()) >=
            timeout_us) {
            report_queue_failure(*this, active_compute_ranks_, gpu_idx, phase, [&] {
                quarantine("AQL drain", gpu_idx, q.queue_id, ETIMEDOUT);
            });
            std::fprintf(stderr,
                         "[vegajet::kfd] AQL RING GUARD: gpu=%zu forced flush did not drain within %llu us "
                         "(published=%llu read=%llu)\n",
                         gpu_idx, static_cast<unsigned long long>(timeout_us),
                         static_cast<unsigned long long>(target), static_cast<unsigned long long>(read));
            return false;
        }
        std::this_thread::yield();
    }
    if (aql_ring_guard_verbose())
        std::fprintf(stderr, "[vegajet::kfd] AQL RING GUARD: gpu=%zu ring drained to %llu, window restarts empty\n",
                     gpu_idx, static_cast<unsigned long long>(target));
    return true;
}

#endif

#ifdef VEGAJET_CPU_ONLY

bool Device::compiled_with_gpu() { return false; }
bool Device::drain_requested() { return quiesce::requested(); }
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
const KfdBuffer* Device::raw_token_buffer(size_t, uint64_t) { return nullptr; }
uint64_t Device::bind_kapatch_table(const void*, uint64_t) { return 0; }
bool Device::stage_kapatch_chain(size_t, const std::vector<AqlPrebakedDispatch>&) { return false; }
bool Device::alloc_queue_gtt(size_t, uint64_t, uint32_t, KfdBuffer&) { return false; }
bool Device::queue_userptr_mode() { return false; }
bool Device::register_userptr_pinned(void*, uint64_t, KfdBuffer&, bool) { return false; }
bool Device::alloc_vram(size_t, uint64_t, uint32_t, KfdBuffer&, bool) { return false; }
bool Device::map_to_gpus(const KfdBuffer&, const std::vector<uint32_t>&) { return false; }
bool Device::map_to_gpu(const KfdBuffer&, uint32_t) { return false; }
bool Device::release_buffer(KfdBuffer& b) { return b.handle == 0 && b.host_ptr == nullptr; }
void Device::free_buffer(KfdBuffer&) {}
bool Device::enqueue_kernel(size_t, const LoadedKernel&, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, uint32_t, const void*, size_t, bool, uint32_t) { return false; }
bool Device::submit_batch(size_t) { return false; }
bool Device::submit_group(const uint32_t*, size_t, size_t, const std::function<bool(size_t)>&, bool) { return false; }
PrebakedStatus Device::submit_prebaked(size_t, const std::vector<AqlPrebakedDispatch>&, std::string*, bool, bool* reused,
                                       bool, bool) {
    if (reused) *reused = false;
    return PrebakedStatus::Fallback;
}
PrebakedStatus Device::stage_raw_prebaked(size_t, const std::vector<AqlPrebakedDispatch>&, std::string*, bool* reused,
                                         uint64_t) {
    if (reused) *reused = false;
    return PrebakedStatus::Fallback;
}
PrebakedStatus Device::submit_verify_prebaked(size_t, const std::vector<AqlPrebakedDispatch>&, std::string* why,
                                             bool* reused, uint64_t, const VerifySpecs&, VerifyWindow) {
    if (reused) *reused = false;
    if (why) *why = "CPU-only runtime";
    return PrebakedStatus::Fallback;
}
PrebakedStatus Device::submit_proposal_prebaked(size_t, const std::vector<AqlPrebakedDispatch>&, std::string* why,
                                               bool, bool* reused, uint64_t) {
    if (reused) *reused = false;
    if (why) *why = "CPU-only runtime";
    return PrebakedStatus::Fallback;
}
size_t Device::cached_prebaked_entries(size_t, int) const { return 0; }
uint64_t Device::next_ring_packet_va(size_t, uint64_t) const { return 0; }
uint64_t Device::kernarg_slot_va(size_t, uint32_t) const { return 0; }
bool Device::publish_prebaked(size_t) { return false; }
void Device::invalidate_prebaked(size_t) {}
void Device::ring_doorbell(size_t) {}
bool Device::wait_idle(size_t, uint64_t) { return false; }
bool Device::wait_group_rank(size_t) { return false; }
bool Device::wait_chunk_complete(size_t, uint64_t, const char*) { return false; }
bool Device::dispatch_async(size_t, const LoadedKernel&, uint32_t, uint32_t, uint32_t,
                             uint32_t, uint32_t, uint32_t, const void*, size_t, uint32_t) { return false; }
bool Device::dispatch_sync(size_t, const LoadedKernel&, uint32_t, uint32_t, uint32_t,
                            uint32_t, uint32_t, uint32_t, const void*, size_t, uint32_t) { return false; }
bool Device::upload_to_vram(size_t, uint64_t, const void*, size_t) { return false; }
bool Device::upload_ranges_to_vram(size_t, const HostUploadRange*, size_t) { return false; }
bool Device::download_from_vram(size_t, void*, uint64_t, size_t) { return false; }
// SDMA is device-only: the pure packet/ring code is host-side, but a queue needs /dev/kfd.
const std::string& Device::sdma_unavailable_reason() const {
    static const std::string why = "no SDMA queue: VegaJet was built with VEGAJET_CPU_ONLY=ON";
    return why;
}
bool Device::sdma_warmup_word(size_t, uint64_t, uint64_t) { return false; }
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
bool Device::drain_requested() { return quiesce::requested(); }

bool Device::begin_lifetime() {
    static std::atomic<uint32_t> g{0};
    uint32_t n = g.load(std::memory_order_relaxed);
    while (n != UINT32_MAX) {
        if (g.compare_exchange_weak(n, n + 1, std::memory_order_relaxed)) {
            lifetime_nonce_ = n + 1;
            return true;
        }
    }
    lifetime_nonce_ = 0;
    return false;
}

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
    if (process_poisoned()) {
        if (err) *err = "KFD runtime is poisoned: a queue DESTROY failed earlier in this process; restart the process";
        return false;
    }
    if (open_ && active_compute_ranks_ == devices_.size()) return true;
    if (!prepare_compute(vram_arena_gib, host_pinned_mb, err)) return false;
    if (activate_compute_ranks(devices_.size(), err)) return true;
    shutdown();
    return false;
}

bool Device::prepare_compute(double vram_arena_gib, size_t host_pinned_mb, std::string* err) {
    if (teardown_pending_) return teardown_refusal(err);
    if (process_poisoned()) {   // before any open(2): a re-open would reattach to the same kernel process and its queues
        if (err) *err = "KFD runtime is poisoned: a queue DESTROY failed earlier in this process; restart the process";
        return false;
    }
    if (open_ || kfd_fd_ >= 0) {
        if (err) *err = "compute device already prepared";
        return false;
    }
    if (!begin_lifetime()) {
        if (err) *err = "KFD device identity exhausted; restart the process";
        return false;
    }
    if (const char* dl = std::getenv("VEGAJET_DISPATCH_LOG"); dl && dl[0] && dlog_fd_ < 0)
        dlog_fd_ = ::open(dl, O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644);
    {
        // Share the CLI/socket latch. Never call into KFD from signal context.
        for (int sig : {SIGINT, SIGTERM, SIGUSR1}) {
            struct sigaction cur{};
            if (sigaction(sig, nullptr, &cur) == 0 && cur.sa_handler == SIG_DFL) std::signal(sig, vj_request_quiesce);
        }
    }

    devices_ = scan_gfx906_topology();
    if (!gpusel::filter_from_env(devices_, err)) return false;  // per-process selection (--gpu / VJ_GPU_DEVICES)
    if (devices_.empty()) {
        if (err) *err = "No gfx906 (90006) GPUs found in /sys/class/kfd/kfd/topology/nodes";
        return false;
    }
    {   // Refuse an arena the cards cannot hold before any device is opened (16 GB cards used to fail late).
        const auto budget = preflight::check_runtime_free_memory(devices_, vram_arena_gib);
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
            const long slot = bo_reserve();
            if (slot < 0) {
                if (err) *err = "VRAM 512 MiB BO alloc refused: ownership registry full";
                shutdown();
                return false;
            }
            if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
                const int e = errno;
                bo_abort(slot);
                if (err) *err = std::string("VRAM 512 MiB BO alloc failed: ") + std::strerror(e);
                shutdown();
                return false;
            }
            bo_commit(slot, args.handle, args.va_addr, args.size, nullptr, 0, false, lifetime_nonce());
            KfdBuffer cb{};
            cb.va           = args.va_addr;
            cb.size         = args.size;
            cb.handle       = args.handle; cb.set_lifetime_nonce(lifetime_nonce());
            cb.owner_gpu_id = args.gpu_id;
            cb.flags        = args.flags;
            if (!map_to_gpu(cb, devices_[i].gpu_id)) {
                (void) release_buffer(cb);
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
            const long slot = bo_reserve();
            if (slot < 0) return false;
            if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) { bo_abort(slot); return false; }
            bo_commit(slot, args.handle, args.va_addr, args.size, nullptr, 0, false, lifetime_nonce());
            out = KfdBuffer{};
            out.va           = args.va_addr;
            out.size         = args.size;
            out.handle       = args.handle; out.set_lifetime_nonce(lifetime_nonce());
            out.owner_gpu_id = args.gpu_id;
            out.flags        = args.flags;
            if (args.mmap_offset != 0) {
                void* p = mmap(nullptr, sz, PROT_READ | PROT_WRITE, MAP_SHARED, devices_[gidx].drm_fd,
                               static_cast<off_t>(args.mmap_offset));
                if (p != MAP_FAILED) { out.host_ptr = p; bo_set_host(out.handle, p, sz); }
            }
            if (!map_to_gpus(out, all_gpu_ids_)) {
                (void) release_buffer(out);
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
        bool released = true;
        for (auto& b : p2p_payload_slices_) released = release_buffer(b) && released;
        for (auto& b : p2p_flag_slices_) released = release_buffer(b) && released;
        if (!released) return false;   // quarantined: keep the slice records, fall back to nothing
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
    if (teardown_pending_) return teardown_refusal(nullptr);
    if (process_poisoned()) return false;
    size = align_up(size, 4096ULL);
    const uint64_t va = reserve_va(size, (size >= 0x200000ULL) ? 0x200000ULL : 4096ULL);
    if (!va) return false;
    kfd_ioctl_alloc_memory_of_gpu_args args{};
    args.va_addr = va;
    args.size    = size;
    args.gpu_id  = devices_[gpu_idx].gpu_id;
    args.flags   = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | extra_flags;
    const long slot = bo_reserve();   // all ownership tracking exists before the first side-effecting ioctl
    if (slot < 0) return false;
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) { bo_abort(slot); return false; }
    bo_commit(slot, args.handle, args.va_addr, args.size, nullptr, 0, false, lifetime_nonce());
    out = KfdBuffer{};
    out.va           = args.va_addr;
    out.size         = args.size;
    out.handle       = args.handle; out.set_lifetime_nonce(lifetime_nonce());
    out.owner_gpu_id = args.gpu_id;
    out.flags        = args.flags;
    if (!(map_all_gpus ? map_to_gpus(out, all_gpu_ids_) : map_to_gpu(out, devices_[gpu_idx].gpu_id))) {
        (void) release_buffer(out);
        return false;
    }
    return true;
}

// Device owns the immutable image through final queue drain, even on an uncertain submit.
uint64_t Device::bind_kapatch_table(const void* rows, uint64_t bytes) {
    if (!rows || !bytes || bytes > (2ull << 30) || kapatch_table_.handle ||
        !alloc_userptr_pinned(bytes, kapatch_table_, true)) return 0;
    std::memcpy(kapatch_table_.host_ptr, rows, bytes);
    return kapatch_table_.va;
}

const KfdBuffer* Device::raw_token_buffer(size_t rank, uint64_t bytes) {
    if (rank >= raw_token_buffers_.size() || rank >= active_compute_ranks_ || !bytes) return nullptr;
    auto& buffer = raw_token_buffers_[rank];
    if (!buffer.handle && !alloc_userptr_pinned(bytes, buffer)) return nullptr;
    return buffer.host_ptr && bytes <= buffer.size ? &buffer : nullptr;
}

bool Device::alloc_userptr_pinned(uint64_t size, KfdBuffer& out, bool map_all_gpus) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    if (process_poisoned()) return false;
    size = align_up(size, 4096ULL);
    const long slot = bo_reserve();
    if (slot < 0) return false;
    void* host_mem = nullptr;
    if (posix_memalign(&host_mem, 4096, size) != 0 || !host_mem) { bo_abort(slot); return false; }
    std::memset(host_mem, 0, size);
    // A single movable USERPTR BO can evict every queue in this process.
    if (mlock(host_mem, size) != 0) {
        bo_abort(slot);
        std::free(host_mem);
        return false;
    }

    const uint64_t va = reserve_va(size, 4096ULL);
    if (!va) { bo_abort(slot); munlock(host_mem, size); std::free(host_mem); return false; }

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
        bo_abort(slot);
        munlock(host_mem, size);
        std::free(host_mem);
        return false;
    }
    bo_commit(slot, args.handle, args.va_addr, args.size, host_mem, size, false, lifetime_nonce());
    out = KfdBuffer{};
    out.va           = args.va_addr;
    out.size         = args.size;
    out.handle       = args.handle; out.set_lifetime_nonce(lifetime_nonce());
    out.host_ptr     = host_mem;
    out.owner_gpu_id = args.gpu_id;
    out.flags        = args.flags;
    out.is_userptr   = true;
    if (!(map_all_gpus ? map_to_gpus(out, all_gpu_ids_) : map_to_gpu(out, devices_[0].gpu_id))) {
        (void) release_buffer(out);   // false: pages stay allocated, locked and registered (quarantined)
        return false;
    }
    return true;
}

bool Device::register_userptr_pinned(void* address, uint64_t size, KfdBuffer& out, bool map_all_gpus) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    if (process_poisoned()) return false;
    const long page = ::sysconf(_SC_PAGESIZE);
    if (!address || size == 0 || page <= 0 || reinterpret_cast<uintptr_t>(address) % uint64_t(page) != 0) return false;
    size = align_up(size, uint64_t(page));
    const uint64_t va = reserve_va(size, 4096ULL);
    if (!va) return false;
    const long slot = bo_reserve();
    if (slot < 0) return false;
    kfd_ioctl_alloc_memory_of_gpu_args args{};
    args.va_addr     = va;
    args.size        = size;
    args.mmap_offset = reinterpret_cast<uint64_t>(address);
    args.gpu_id      = devices_[0].gpu_id;
    args.flags       = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR |
                       KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                       KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                       KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) { bo_abort(slot); return false; }
    bo_commit(slot, args.handle, args.va_addr, args.size, address, size, true, lifetime_nonce());
    out = KfdBuffer{};
    out.va            = args.va_addr;
    out.size          = args.size;
    out.handle        = args.handle; out.set_lifetime_nonce(lifetime_nonce());
    out.host_ptr      = address;
    out.borrowed_host = true;
    out.owner_gpu_id  = args.gpu_id;
    out.flags         = args.flags;
    out.is_userptr    = true;
    if (!(map_all_gpus ? map_to_gpus(out, all_gpu_ids_) : map_to_gpu(out, devices_[0].gpu_id))) {
        // false here is NOT "nothing happened": when the rollback was refused the BO stays live over `address`.
        // The caller must consult host_range_retained(address, size) before releasing the pages.
        (void) release_buffer(out);
        return false;
    }
    return true;
}

namespace {
// Shared by map_to_gpus/map_to_gpu. No allocation anywhere: a fixed local array carries the ids still to map.
[[maybe_unused]] bool map_confirmed(int fd, uint32_t owner_nonce, const KfdBuffer& buf, const uint32_t* ids, size_t n) {
    if (g_kfd_poisoned.load(std::memory_order_acquire)) return false;
    if (n == 0) return true;
    if (fd < 0 || buf.handle == 0 || n > kBoMaxMapped) return false;
    if (owner_nonce == 0 || buf.lifetime_nonce() != owner_nonce) return false;   // J1: another Device lifetime's buffer: refuse, nothing done
    uint32_t pending[kBoMaxMapped];
    size_t np = 0;
    long idx;
    {
        BoLock l;
        idx = bo_find_locked(buf.handle, buf.va, buf.size, buf.host_ptr, buf.lifetime_nonce());
        if (idx < 0) return false;                                    // not ours (unknown / stale / aliased): nothing was done
        BoRecord& r = g_bo[idx];
        if (r.state != kBoLive || r.map_uncertain || r.map_busy) return false;   // releasing or mapping elsewhere: refuse
        for (size_t k = 0; k < n; ++k) {
            bool have = false;
            for (size_t m = 0; m < r.n_mapped; ++m) have = have || r.mapped[m] == ids[k];
            for (size_t m = 0; m < np; ++m) have = have || pending[m] == ids[k];
            if (!have) pending[np++] = ids[k];
        }
        if (np == 0) return true;
        if (size_t(r.n_mapped) + np > kBoMaxMapped) return false;     // clean refusal before any ioctl
        r.map_busy = true;                                            // claimed: the lock is dropped across the ioctl
    }
    kfd_ioctl_map_memory_to_gpu_args margs{};
    margs.handle               = buf.handle;
    margs.device_ids_array_ptr = reinterpret_cast<uint64_t>(pending);
    margs.n_devices            = static_cast<uint32_t>(np);
    int rc = -1, e = EIO;
    bool threw = false;
    try {
        rc = kfd_ioctl(fd, AMDKFD_IOC_MAP_MEMORY_TO_GPU, &margs);
        e  = errno;
    } catch (...) { threw = true; }   // the ioctl layer's outcome is unknown: same as a lost reply
    if (!threw && rc == 0 && margs.n_success == margs.n_devices) {
        BoLock l;
        BoRecord& r = g_bo[idx];
        r.map_busy = false;
        if (r.state != kBoLive) {   // J2: quarantined while the ioctl ran (duplicate handle): never report success on it
            r.map_uncertain = true;
            g_release_refusals.fetch_add(1, std::memory_order_release);
            return false;
        }
        for (size_t k = 0; k < np; ++k) r.mapped[r.n_mapped++] = pending[k];
        return true;
    }
    // Error, short n_success or a lost reply: which devices hold a mapping is unknowable here, so the BO may be
    // mapped anywhere in the requested set. It is never released again.
    { BoLock l; g_bo[idx].map_uncertain = true; }
    g_release_refusals.fetch_add(1, std::memory_order_release);
    bo_quarantine(idx, "MAP", threw ? EIO : rc == 0 ? 0 : e);
    return false;
}
} // namespace

bool Device::map_to_gpus(const KfdBuffer& buf, const std::vector<uint32_t>& gpu_ids) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    return map_confirmed(kfd_fd_, lifetime_nonce_, buf, gpu_ids.data(), gpu_ids.size());
}

bool Device::map_to_gpu(const KfdBuffer& buf, uint32_t gpu_id) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    return map_confirmed(kfd_fd_, lifetime_nonce_, buf, &gpu_id, 1);
}

bool Device::release_buffer(KfdBuffer& buf) {
    if (release_buffer_impl(buf)) return true;
    g_release_refusals.fetch_add(1, std::memory_order_release);
    return false;
}

bool Device::release_buffer_impl(KfdBuffer& buf) {
    if (buf.handle == 0) {
        if (!buf.host_ptr) return true;                 // empty record
        if (process_poisoned()) return false;           // queue ownership unknown: touch nothing
        if (buf.host_ptr && !buf.borrowed_host) {
            if (buf.is_hugetlb) munmap(buf.host_ptr, buf.size);
            else if (buf.is_userptr) { munlock(buf.host_ptr, buf.size); std::free(buf.host_ptr); }
            else munmap(buf.host_ptr, buf.size);
        }
        buf = KfdBuffer{};
        return true;
    }
    if (process_poisoned()) return false;   // queue ownership unknown: a resident queue may still reference this memory
    long idx;
    uint32_t ids[kBoMaxMapped];
    size_t n = 0;
    bool borrowed = false;
    bool known = false;
    {
        BoLock l;
        // J1: only the Device lifetime that allocated the BO may release it (owner nonce), and the record must carry the
        // same nonce as the copy (a copy of a dead lifetime never matches a recycled handle/va/size/host).
        idx = buf.lifetime_nonce() == lifetime_nonce_ ? bo_find_locked(buf.handle, buf.va, buf.size, buf.host_ptr, buf.lifetime_nonce()) : -1;
        if (idx >= 0) {
            known = true;
            BoRecord& r = g_bo[idx];
            if (r.state != kBoLive || r.map_uncertain || r.map_busy) return false;   // quarantined, mapping or already releasing
            r.state = kBoReleasing;       // claim the BO: no other release / map can start while the lock is dropped
            n = r.n_mapped;
            for (size_t k = 0; k < n; ++k) ids[k] = r.mapped[k];
            borrowed = r.borrowed;
        }
    }
    if (!known) {
        std::fprintf(stderr, "[vegajet::kfd] release refused: handle %llu is not in the ownership registry (or this copy is stale / belongs to another Device lifetime)\n",
                     static_cast<unsigned long long>(buf.handle));
        return false;                       // not releasable on a guess
    }
    if (kfd_fd_ < 0) { bo_quarantine(idx, "UNMAP", EBADF); return false; }
    // From here the record is Releasing and this thread owns the transition; every exit either clears it or quarantines it.
    try {
        if (n > 0) {
            kfd_ioctl_unmap_memory_from_gpu_args uargs{};
            uargs.handle               = buf.handle;
            uargs.device_ids_array_ptr = reinterpret_cast<uint64_t>(ids);
            uargs.n_devices            = static_cast<uint32_t>(n);
            const int rc = kfd_ioctl(kfd_fd_, AMDKFD_IOC_UNMAP_MEMORY_FROM_GPU, &uargs);
            const int e  = errno;
            // rc==0 alone is not a proof: the whole confirmed set must have been unmapped.
            if (rc != 0 || uargs.n_success != uargs.n_devices) { bo_quarantine(idx, "UNMAP", rc != 0 ? e : 0); return false; }
            BoLock l;
            g_bo[idx].n_mapped = 0;
        }
        {   // J2: only a Releasing record may be freed; bo_commit may have quarantined it (ambiguous handle) meanwhile
            BoLock l;
            if (g_bo[idx].state != kBoReleasing) return false;   // already quarantined + latched: no FREE, pages kept
        }
        kfd_ioctl_free_memory_of_gpu_args fargs{};
        fargs.handle = buf.handle;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_FREE_MEMORY_OF_GPU, &fargs) != 0) { const int e = errno; bo_quarantine(idx, "FREE", e); return false; }
    } catch (...) {
        // Unknown whether the kernel acted: keep the BO and its host pages, latch the process. Never rethrow half-way.
        bo_quarantine(idx, "EXCEPTION", EIO);
        return false;
    }
    {
        BoLock l;
        // J2: the handle was recycled before this clear and bo_commit quarantined the record: keep the record and the host
        // pages (fail closed, process latched); only the caller's copy stays as it is.
        if (g_bo[idx].state != kBoReleasing) return false;
        g_bo[idx] = BoRecord{};
    }
    if (buf.host_ptr && !borrowed) {  // borrowed pages (register_userptr_pinned) stay with their owner
        if (buf.is_hugetlb) munmap(buf.host_ptr, buf.size);
        else if (buf.is_userptr) { munlock(buf.host_ptr, buf.size); std::free(buf.host_ptr); }
        else munmap(buf.host_ptr, buf.size);
    }
    buf = KfdBuffer{};
    return true;
}

void Device::free_buffer(KfdBuffer& buf) { (void) release_buffer(buf); }

// Queue memory (AQL / SDMA ring, rptr/wptr/signal page, kernarg ring, SDMA fence page) as KFD GTT BOs: kernel-owned
// TTM pages mmapped at a 2 MiB-isolated reserved VA (CPU VA == GPU VA, like CWSR and ROCr's queue memory). Their GPU
// PTEs never depend on Linux MM / MMU-notifier revalidation. Every CPF page fault seen at process start (no-retry,
// PTE not valid, VMID 8, 2026-12-04/05) hit the former anonymous-userptr rptr/wptr page of the compute queue.
bool Device::queue_userptr_mode() {
    static const bool on = queue_userptr_requested();
    return on;
}

bool Device::alloc_queue_gtt(size_t gpu_idx, uint64_t bytes, uint32_t extra, KfdBuffer& out) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    if (process_poisoned()) return false;
    bytes = align_up(bytes, 4096ULL);
    const uint64_t va = reserve_va(bytes, 0x200000ULL);
    if (!va) return false;
    void* res = mmap(reinterpret_cast<void*>(va), bytes, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED_NOREPLACE,
                     -1, 0);
    if (res == MAP_FAILED) return false;
    const long slot = bo_reserve();
    if (slot < 0) { munmap(res, bytes); return false; }
    kfd_ioctl_alloc_memory_of_gpu_args args{};
    args.va_addr = va;
    args.size    = bytes;
    args.gpu_id  = devices_[gpu_idx].gpu_id;
    args.flags   = queue_bo_flags(extra);
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
        bo_abort(slot);
        munmap(res, bytes);
        return false;
    }
    bo_commit(slot, args.handle, args.va_addr, bytes, res, bytes, false, lifetime_nonce());
    void* m = mmap(res, bytes, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED, devices_[gpu_idx].drm_fd,
                   static_cast<off_t>(args.mmap_offset));
    if (m == MAP_FAILED) {
        // The reservation guards this BO's VA: give it up only once FREE is proven. A refused free keeps both.
        KfdBuffer tmp{};
        tmp.va = args.va_addr; tmp.size = bytes; tmp.handle = args.handle; tmp.set_lifetime_nonce(lifetime_nonce()); tmp.owner_gpu_id = args.gpu_id;
        if (release_buffer(tmp)) munmap(res, bytes);
        return false;
    }
    std::memset(m, 0, bytes);
    out              = KfdBuffer{};
    out.va           = args.va_addr;
    out.size         = bytes;
    out.handle       = args.handle; out.set_lifetime_nonce(lifetime_nonce());
    out.host_ptr     = m;
    out.owner_gpu_id = args.gpu_id;
    out.flags        = args.flags;
    out.is_userptr   = false;
    if (!map_to_gpu(out, devices_[gpu_idx].gpu_id)) {
        (void) release_buffer(out);
        return false;
    }
    return true;
}

// VJ_VRAM_KERNARG (default off). 1 / uc: kernarg ring in VRAM | PUBLIC | COHERENT. On gfx906 (GC 9.4.0) amdgpu maps
// COHERENT (with or without UNCACHED) to MTYPE_UC, exactly the GPU cache policy of today's GTT COHERENT|UNCACHED ring:
// the waves' K$/L1 behaviour is unchanged, an L2 miss just goes to local HBM instead of over PCIe to host DRAM.
// 2 / nc: VRAM | PUBLIC without COHERENT (MTYPE_NC, L2-cacheable): EXPERIMENTAL. The token-end BARRIER_AND
// completion packet is SYSTEM/SYSTEM, and the runtime additionally forces packet 0 of every publish window to
// SYSTEM acquire under mode 2 so stale L2 kernarg lines cannot be read across tokens; silicon parity still has to
// qualify it. VJ_VRAM_KERNARG_FLUSH=readback allows running without the HDP flush page (read-back only); otherwise a
// missing HDP page falls back to the GTT ring.
uint8_t Device::vram_kernarg_mode() {
    const char* e = std::getenv("VJ_VRAM_KERNARG");
    if (!e || !e[0] || std::strcmp(e, "0") == 0) return uint8_t{0};
    if (std::strcmp(e, "1") == 0 || std::strcmp(e, "uc") == 0) return uint8_t{1};
    if (std::strcmp(e, "2") == 0 || std::strcmp(e, "nc") == 0) return uint8_t{2};
    std::fprintf(stderr, "[vegajet::kfd] VJ_VRAM_KERNARG='%s' not understood (0|1|uc|2|nc): GTT kernarg ring kept\n", e);
    return uint8_t{0};
}

// VJ_VRAM_AQL_RING (default off). 1 / on / vram: the 2048 x 64 B AQL packet ring in CPU-visible
// VRAM | PUBLIC | COHERENT (MTYPE_UC), so all Command Processors fetch packets from local HBM instead of host GTT
// over PCIe. Host WC writes are flushed (sfence + HDP + read-back) before write_ptr/doorbell become visible.
// Missing HDP flush page or a driver-rejected CPU-visible VRAM ring BO falls back to the GTT ring with a log line.
uint8_t Device::vram_aql_ring_mode() {
    const char* e = std::getenv("VJ_VRAM_AQL_RING");
    if (!e || !e[0] || std::strcmp(e, "0") == 0) return uint8_t{0};
    if (std::strcmp(e, "1") == 0 || std::strcmp(e, "on") == 0 || std::strcmp(e, "vram") == 0 ||
        std::strcmp(e, "uc") == 0)
        return uint8_t{1};
    std::fprintf(stderr, "[vegajet::kfd] VJ_VRAM_AQL_RING='%s' not understood (0|1): GTT AQL ring kept\n", e);
    return uint8_t{0};
}

bool Device::alloc_hdp_flush_page(size_t gpu_idx, KfdBuffer& out) {
    if (::sysconf(_SC_PAGESIZE) != 4096) return false;   // KFD refuses MMIO remap on larger pages
    const uint64_t va = reserve_va(4096ULL, 4096ULL);
    if (!va) return false;
    const long slot = bo_reserve();
    if (slot < 0) return false;
    kfd_ioctl_alloc_memory_of_gpu_args args{};
    args.va_addr = va;
    args.size    = 4096ULL;
    args.gpu_id  = devices_[gpu_idx].gpu_id;
    args.flags   = KFD_IOC_ALLOC_MEM_FLAGS_MMIO_REMAP | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE;
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) { bo_abort(slot); return false; }
    bo_commit(slot, args.handle, args.va_addr, args.size, nullptr, 0, false, lifetime_nonce());
    out = KfdBuffer{};
    out.va           = args.va_addr;
    out.size         = args.size;
    out.handle       = args.handle; out.set_lifetime_nonce(lifetime_nonce());
    out.owner_gpu_id = args.gpu_id;
    out.flags        = args.flags;
    // KFD returns a /dev/kfd mmap cookie (KFD_MMAP_TYPE_MMIO | gpu id) for this flag; kfd_mmio_mmap maps the 4 KiB
    // remap page UC. The page is never mapped to the GPU: only the host writes it.
    void* p = mmap(nullptr, 4096, PROT_READ | PROT_WRITE, MAP_SHARED, kfd_fd_, static_cast<off_t>(args.mmap_offset));
    if (p == MAP_FAILED) { (void) release_buffer(out); return false; }
    out.host_ptr = p;
    bo_set_host(out.handle, p, 4096);
    return true;
}

bool Device::ensure_hdp_flush_page(size_t gpu_idx) {
    auto& q = queues_[gpu_idx];
    if (q.hdp_flush) return true;
    KfdBuffer hdp{};
    if (!alloc_hdp_flush_page(gpu_idx, hdp)) return false;
    q.hdp_buf   = hdp;
    q.hdp_flush = reinterpret_cast<volatile uint32_t*>(reinterpret_cast<uint8_t*>(hdp.host_ptr) +
                                                       KFD_MMIO_REMAP_HDP_MEM_FLUSH_CNTL);
    return true;
}

// VJ_AQL_TEMPLATE_SLOTS: extra 1 KiB kernarg slots per queue reserved for cached prebaked templates (default 14336,
// i.e. a 16 MiB pool: room for every DS41 verify width M=2..6 (~6.6k slots on rank 0), the raw replay slices and the
// DSpark proposal at once). 0 restores the legacy 2048-slot pool. Clamped to 63488 (64 MiB pool).
static uint32_t aql_template_slots() {
    static const uint32_t v = [] {
        const char* e = std::getenv("VJ_AQL_TEMPLATE_SLOTS");
        if (!e || !*e) return 14336u;
        char* end = nullptr;
        const unsigned long n = std::strtoul(e, &end, 10);
        if (end == e || *end) return 14336u;
        return static_cast<uint32_t>(std::min<unsigned long>(n, 63488ul));
    }();
    return v;
}

bool Device::alloc_vram_kernarg_ring(size_t gpu_idx, uint8_t mode, uint64_t bytes) {
    auto& q = queues_[gpu_idx];
    const bool readback_ok = [] {
        const char* e = std::getenv("VJ_VRAM_KERNARG_FLUSH");
        return e && std::strcmp(e, "readback") == 0;
    }();
    const bool have_hdp = q.hdp_flush != nullptr;
    if (!have_hdp && !readback_ok) {
        std::fprintf(stderr, "[vegajet::kfd] GPU %zu: VJ_VRAM_KERNARG: no HDP flush page (KFD MMIO remap): GTT kernarg ring kept"
                     " (VJ_VRAM_KERNARG_FLUSH=readback to run with read-back only)\n", gpu_idx);
        return false;
    }
    bytes = align_up(bytes, 4096ULL);
    const uint64_t va = reserve_va(bytes, 0x200000ULL);
    const long slot = va ? bo_reserve() : -1;
    kfd_ioctl_alloc_memory_of_gpu_args args{};
    bool ok = slot >= 0;
    if (ok) {
        args.va_addr = va;
        args.size    = bytes;
        args.gpu_id  = devices_[gpu_idx].gpu_id;
        args.flags   = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                       KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC | (mode == 1 ? KFD_IOC_ALLOC_MEM_FLAGS_COHERENT : 0u);
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) { bo_abort(slot); ok = false; }
    }
    KfdBuffer kb{};
    if (ok) {
        bo_commit(slot, args.handle, args.va_addr, args.size, nullptr, 0, false, lifetime_nonce());
        kb.va           = args.va_addr;
        kb.size         = args.size;
        kb.handle       = args.handle; kb.set_lifetime_nonce(lifetime_nonce());
        kb.owner_gpu_id = args.gpu_id;
        kb.flags        = args.flags;
        void* p = args.mmap_offset ? mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, devices_[gpu_idx].drm_fd,
                                          static_cast<off_t>(args.mmap_offset))
                                   : MAP_FAILED;
        if (p == MAP_FAILED) {
            ok = false;
        } else {
            kb.host_ptr = p;
            bo_set_host(kb.handle, p, bytes);
            ok = map_to_gpu(kb, devices_[gpu_idx].gpu_id);
        }
        if (!ok) (void) release_buffer(kb);
    }
    if (!ok) {
        std::fprintf(stderr, "[vegajet::kfd] GPU %zu: VJ_VRAM_KERNARG: CPU-visible VRAM kernarg ring unavailable: GTT kernarg ring kept\n",
                     gpu_idx);
        return false;
    }
    std::memset(kb.host_ptr, 0, bytes);   // WC writes; flushed with the first publish (kernarg_dirty)
    q.kernarg_buf    = kb;
    q.kernarg_probe  = reinterpret_cast<volatile const uint8_t*>(kb.host_ptr);
    q.kernarg_vram   = mode;
    q.kernarg_dirty  = true;
    std::printf("[vegajet::kfd] GPU %zu: VJ_VRAM_KERNARG=%s: kernarg ring in CPU-visible VRAM @ 0x%llx (%llu KiB, %s), flush=%s\n",
                gpu_idx, mode == 1 ? "uc" : "nc", static_cast<unsigned long long>(kb.va),
                static_cast<unsigned long long>(bytes >> 10), mode == 1 ? "COHERENT/MTYPE_UC" : "NC/L2-cached EXPERIMENTAL",
                have_hdp ? "sfence+HDP+readback" : "sfence+readback");
    return true;
}

bool Device::alloc_vram_aql_ring(size_t gpu_idx, uint64_t bytes) {
    auto& q = queues_[gpu_idx];
    if (!q.hdp_flush) return false;   // caller requires an HDP flush page for a VRAM AQL ring
    bytes = align_up(bytes, 4096ULL);
    const uint64_t va = reserve_va(bytes, 0x200000ULL);
    const long slot = va ? bo_reserve() : -1;
    kfd_ioctl_alloc_memory_of_gpu_args args{};
    bool ok = slot >= 0;
    if (ok) {
        args.va_addr = va;
        args.size    = bytes;
        args.gpu_id  = devices_[gpu_idx].gpu_id;
        args.flags   = KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                       KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
                       KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) { bo_abort(slot); ok = false; }
    }
    KfdBuffer rb{};
    if (ok) {
        bo_commit(slot, args.handle, args.va_addr, args.size, nullptr, 0, false, lifetime_nonce());
        rb.va           = args.va_addr;
        rb.size         = args.size;
        rb.handle       = args.handle; rb.set_lifetime_nonce(lifetime_nonce());
        rb.owner_gpu_id = args.gpu_id;
        rb.flags        = args.flags;
        void* p = args.mmap_offset ? mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_SHARED, devices_[gpu_idx].drm_fd,
                                          static_cast<off_t>(args.mmap_offset))
                                   : MAP_FAILED;
        if (p == MAP_FAILED) {
            ok = false;
        } else {
            rb.host_ptr = p;
            bo_set_host(rb.handle, p, bytes);
            ok = map_to_gpu(rb, devices_[gpu_idx].gpu_id);
        }
        if (!ok) (void) release_buffer(rb);
    }
    if (!ok) {
        std::fprintf(stderr, "[vegajet::kfd] GPU %zu: VJ_VRAM_AQL_RING=1: CPU-visible VRAM AQL ring BO unavailable: GTT AQL ring kept\n",
                     gpu_idx);
        return false;
    }
    q.ring_buf    = rb;
    q.ring_vram   = 1;
    q.ring_probe  = reinterpret_cast<volatile const uint8_t*>(rb.host_ptr);
    q.ring_dirty  = true;
    std::printf("[vegajet::kfd] GPU %zu: VJ_VRAM_AQL_RING=1: AQL packet ring in CPU-visible VRAM @ 0x%llx (%llu KiB, COHERENT/MTYPE_UC), flush=%s\n",
                gpu_idx, static_cast<unsigned long long>(rb.va), static_cast<unsigned long long>(bytes >> 10),
                q.hdp_flush ? "sfence+HDP+readback" : "sfence+readback");
    return true;
}

bool Device::prepare_aql_queue(size_t gpu_idx) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    auto& q = queues_[gpu_idx];
    q.gpu_idx      = static_cast<uint32_t>(gpu_idx);
    q.ring_packets = 2048u;
    q.ring_guard.retune(q.ring_packets);   // D2 hard bound: 1984 staged packets per un-flushed window
    const uint64_t ring_bytes = static_cast<uint64_t>(q.ring_packets) * sizeof(AqlDispatchPacket);
    q.ring_vram      = 0;
    q.ring_dirty     = false;
    q.ring_probe     = nullptr;
    q.ring_flushes   = 0;
    q.kernarg_vram   = 0;
    q.kernarg_dirty  = false;
    q.kernarg_probe  = nullptr;
    q.deferred_begin = q.next_write_idx;
    q.deferred_hdr.clear();
    q.hdp_flush      = nullptr;

    const uint8_t vram_ring_cfg = vram_aql_ring_mode();
    uint8_t vram_mode           = vram_kernarg_mode();
    const bool kernarg_readback_ok = [] {
        const char* e = std::getenv("VJ_VRAM_KERNARG_FLUSH");
        return e && std::strcmp(e, "readback") == 0;
    }();
    bool have_hdp = false;
    if (vram_ring_cfg || vram_mode) have_hdp = ensure_hdp_flush_page(gpu_idx);
    if (vram_ring_cfg && !have_hdp)
        std::fprintf(stderr, "[vegajet::kfd] GPU %zu: VJ_VRAM_AQL_RING=1: no HDP flush page (KFD MMIO remap): GTT AQL ring kept\n",
                     gpu_idx);
    if (vram_mode && !have_hdp && !kernarg_readback_ok) {
        std::fprintf(stderr, "[vegajet::kfd] GPU %zu: VJ_VRAM_KERNARG: no HDP flush page (KFD MMIO remap): GTT kernarg ring kept\n",
                     gpu_idx);
        vram_mode = 0;
    }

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
        const long slot = bo_reserve();
        if (slot < 0) { munmap(p, bytes); return false; }
        std::memset(p, 0, bytes);
        if (mlock(p, bytes) != 0) { bo_abort(slot); munmap(p, bytes); return false; }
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
            bo_abort(slot);
            munmap(p, bytes);
            return false;
        }
        bo_commit(slot, args.handle, args.va_addr, bytes, p, bytes, false, lifetime_nonce());
        out = KfdBuffer{};
        out.va           = args.va_addr;
        out.size         = bytes;
        out.handle       = args.handle; out.set_lifetime_nonce(lifetime_nonce());
        out.host_ptr     = p;
        out.owner_gpu_id = args.gpu_id;
        out.flags        = args.flags;
        out.is_userptr   = false;
        if (!map_to_gpu(out, devices_[gpu_idx].gpu_id)) { (void) release_buffer(out); return false; }
        return true;
    };

    // 1. 2 MiB-isolated AQL ring pre-initialized to Format 1 (HSA_PACKET_TYPE_INVALID).
    // VJ_VRAM_AQL_RING=1 puts it in CPU-visible VRAM COHERENT and falls back to the GTT ring on any failure.
    if (!(vram_ring_cfg && have_hdp && alloc_vram_aql_ring(gpu_idx, ring_bytes)) &&
        !alloc_iso_userptr(ring_bytes, KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE, q.ring_buf)) return false;
    auto* pkts = reinterpret_cast<AqlDispatchPacket*>(q.ring_buf.host_ptr);
    for (uint32_t i = 0; i < q.ring_packets; ++i) pkts[i].header = kPacketTypeInvalid;
    if (q.ring_vram) {
        // WC writes of the invalid headers: flushed with the first publish before any header becomes valid.
        q.ring_dirty = true;
        q.ring_probe = reinterpret_cast<volatile const uint8_t*>(q.ring_buf.host_ptr);
    }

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
        const long cslot = bo_reserve();
        if (cslot < 0) { munmap(cwsr_res, cwsr_total); return false; }
        kfd_ioctl_alloc_memory_of_gpu_args cargs{};
        cargs.va_addr = cwsr_va;
        cargs.size    = cwsr_total;
        cargs.gpu_id  = devices_[gpu_idx].gpu_id;
        cargs.flags   = KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &cargs) != 0) { bo_abort(cslot); munmap(cwsr_res, cwsr_total); return false; }
        bo_commit(cslot, cargs.handle, cargs.va_addr, cwsr_total, cwsr_res, cwsr_total, false, lifetime_nonce());
        void* cm = mmap(cwsr_res, cwsr_total, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_FIXED,
                        devices_[gpu_idx].drm_fd, static_cast<off_t>(cargs.mmap_offset));
        if (cm == MAP_FAILED) {
            KfdBuffer tmp{};
            tmp.va = cargs.va_addr; tmp.size = cwsr_total; tmp.handle = cargs.handle; tmp.set_lifetime_nonce(lifetime_nonce()); tmp.owner_gpu_id = cargs.gpu_id;
            if (release_buffer(tmp)) munmap(cwsr_res, cwsr_total);   // refused free: BO and VA guard both stay
            return false;
        }
        q.cwsr_buf = KfdBuffer{};
        q.cwsr_buf.va           = cargs.va_addr;
        q.cwsr_buf.size         = cwsr_total;
        q.cwsr_buf.handle       = cargs.handle; q.cwsr_buf.set_lifetime_nonce(lifetime_nonce());
        q.cwsr_buf.host_ptr     = cwsr_res;
        q.cwsr_buf.owner_gpu_id = cargs.gpu_id;
        q.cwsr_buf.flags        = cargs.flags;
        if (!map_to_gpu(q.cwsr_buf, devices_[gpu_idx].gpu_id)) { (void) release_buffer(q.cwsr_buf); return false; }
    }

    // 4. 2 MiB-isolated 4 KiB ctrl page + 2 MiB kernarg ring (2048 x 1024 B)
    if (!alloc_iso_userptr(4096ULL, 0u, q.rw_ptr_buf)) return false;
    auto* base_host = reinterpret_cast<uint8_t*>(q.rw_ptr_buf.host_ptr);
    q.write_ptr      = reinterpret_cast<volatile uint64_t*>(base_host + 0x38);
    q.read_ptr       = reinterpret_cast<volatile uint64_t*>(base_host + 0x80);
    q.completion_sig = reinterpret_cast<AmdSignal*>(base_host + 0x200);
    q.completion_sig->kind  = 1;
    q.completion_sig->value = 0;

    q.kernarg_vram   = 0;
    q.kernarg_dirty  = false;
    q.kernarg_probe  = nullptr;
    // Kernarg pool = 2048 legacy ring slots + a persistent template region for the cached prebaked entries (verify
    // widths M=2..6, raw slices, DSpark proposal). VJ_AQL_TEMPLATE_SLOTS (default 14336 -> 16 MiB pool per queue,
    // 0 = legacy 2 MiB layout). A failed larger allocation falls back to the legacy layout, never to no queue.
    const uint32_t template_slots = aql_template_slots();
    const uint64_t pool_slots = uint64_t(KfdAqlQueue::kLegacyKernargSlots) + template_slots;
    bool pool_ok = (vram_mode && alloc_vram_kernarg_ring(gpu_idx, vram_mode, pool_slots * 1024ULL)) ||
                   alloc_iso_userptr(pool_slots * 1024ULL, 0u, q.kernarg_buf);
    q.kernarg_slots_total = static_cast<uint32_t>(pool_slots);
    if (!pool_ok && template_slots) {
        std::fprintf(stderr, "[vegajet::kfd] GPU %zu: %u-slot kernarg template region unavailable; legacy 2048-slot pool\n",
                     gpu_idx, template_slots);
        q.kernarg_slots_total = KfdAqlQueue::kLegacyKernargSlots;
        pool_ok = (vram_mode && alloc_vram_kernarg_ring(gpu_idx, vram_mode, 2048ULL * 1024ULL)) ||
                  alloc_iso_userptr(2048ULL * 1024ULL, 0u, q.kernarg_buf);
    }
    if (!pool_ok) return false;
    q.kernarg_host     = q.kernarg_buf.host_ptr;
    q.kernarg_va       = q.kernarg_buf.va;
    q.kernarg_capacity = 1024;
    q.kernarg_slot     = 0;
    q.kernarg_keys.assign(q.kernarg_slots_total, KfdAqlQueue::KernargSlotKey{});  // fresh BO: no slot content is known yet
    // alloc_vram_kernarg_ring zeroed the whole BO. Never assume that of borrowed/legacy slots.
    q.zero_template_end = q.kernarg_vram ? q.kernarg_slots_total : 0;
    if (q.ring_vram || q.kernarg_vram) {
        q.deferred_begin = q.next_write_idx;
        q.deferred_hdr.assign(q.ring_packets, uint16_t{0});
    }
    if (!q.ring_vram && !q.kernarg_vram && q.hdp_flush) {
        if (release_buffer(q.hdp_buf)) q.hdp_flush = nullptr;
    }
    return true;
}

// Single-threaded startup only. No rank can publish until all participants
// are ready. Roll back partially created queues before returning failure.
bool Device::activate_compute_ranks(size_t count, std::string* err) {
    if (teardown_pending_) return teardown_refusal(err);
    if (process_poisoned()) {
        if (err) *err = "KFD runtime is poisoned: a queue DESTROY failed earlier in this process; restart the process";
        return false;
    }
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
    if (teardown_pending_) return teardown_refusal(nullptr);
    if (process_poisoned()) return false;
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

// A failed DESTROY says nothing reliable about who owns the queue now. Keep the record (queue_active, queue_id),
// latch the process, and leave every free and close to kernel process teardown. Never cleared in-process.
void Device::quarantine(const char* type, size_t gpu_idx, uint32_t queue_id, int err) {
    // Parallel rank-MRI waiters may time out on the same Device together.
    __atomic_store_n(&poisoned_, true, __ATOMIC_RELAXED);
    g_kfd_poisoned.store(true, std::memory_order_release);
    std::fprintf(stderr,
                 "[vegajet::kfd] QUARANTINE rank=%zu type=%s queue_id=%u errno=%d: device memory left to process teardown\n",
                 gpu_idx, type, queue_id, err);
}

// Fail-closed, read-only, all-rank idle proof. Only host memory is read: no ioctl, no wait, no lock, no publish.
// A queue is idle only when every field needed to prove it is present AND says so; anything unprovable is busy.
// Packets enqueued but never published are invisible to the CP and do not count.
bool Device::queues_idle_preflight(bool latch) {
    bool idle = true;
    auto busy = [&](const char* type, size_t rank, uint32_t id) {
        idle = false;
        if (latch) quarantine(type, rank, id, EBUSY);
    };
    for (size_t i = 0; i < sdma_.size(); ++i) {
        const auto& q = sdma_[i];
        if (!q.queue_active) continue;
        if (!q.write_ptr || !q.read_ptr) { busy("SDMA", i, q.queue_id); continue; }   // partial initialization
        const uint64_t wptr = __atomic_load_n(q.write_ptr, __ATOMIC_ACQUIRE);
        const uint64_t rptr = __atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE);
        bool ok = wptr == q.write_cursor && rptr == q.write_cursor;
        if (ok && q.fence_seq != 0) {   // the last submitted fence must have landed
            if (!q.fence_buf.host_ptr) ok = false;
            else {
                const uint32_t last = (q.fence_slot + kSdmaFenceSlots - 1u) % kSdmaFenceSlots;
                ok = __atomic_load_n(static_cast<volatile uint32_t*>(q.fence_buf.host_ptr) + last, __ATOMIC_ACQUIRE) ==
                     static_cast<uint32_t>(q.fence_seq);
            }
        }
        if (!ok) busy("SDMA", i, q.queue_id);
    }
    for (size_t i = 0; i < queues_.size(); ++i) {
        const auto& q = queues_[i];
        if (!q.queue_active) continue;
        if (!q.completion_sig || !q.write_ptr || !q.read_ptr) { busy("AQL", i, q.queue_id); continue; }   // partial init
        const uint64_t wptr = __atomic_load_n(q.write_ptr, __ATOMIC_ACQUIRE);
        const uint64_t rptr = __atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE);
        // completion barrier retired, nothing published after it, and the CP has not read past what was written
        if (__atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE) != 0 || wptr != q.kernarg_fence_end || rptr > wptr)
            busy("AQL", i, q.queue_id);
    }
    return idle;
}

bool Device::release_aql_queue_hw(size_t gpu_idx) {
    if (process_poisoned()) return false;
    auto& q = queues_[gpu_idx];
    if (q.doorbell_map) {
        munmap(q.doorbell_map, q.doorbell_map_size);
        q.doorbell_map = nullptr;
        q.doorbell     = nullptr;
    }
    if (q.queue_active && kfd_fd_ >= 0) {
        kfd_ioctl_destroy_queue_args dargs{};
        dargs.queue_id = q.queue_id;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_DESTROY_QUEUE, &dargs) != 0) {
            quarantine("AQL", gpu_idx, q.queue_id, errno);   // any errno: ownership is not inferred
            return false;
        }
        q.queue_id     = 0;
        q.queue_active = false;
    }
    return true;
}

bool Device::destroy_aql_queue(size_t gpu_idx) {
    if (!release_aql_queue_hw(gpu_idx)) return false;
    auto& q = queues_[gpu_idx];
    bool ok = true;   // false = some BO is quarantined: the record and its aliases stay as they are
    for (KfdBuffer* qb : {&q.kernarg_buf, &q.rw_ptr_buf, &q.cwsr_buf, &q.eop_buf, &q.ring_buf, &q.hdp_buf}) bo_adopt_descriptor(*qb, lifetime_nonce_);
    ok = release_buffer(q.kernarg_buf) && ok;
    q.hdp_flush = nullptr;
    q.kernarg_probe = nullptr;
    q.ring_probe = nullptr;
    q.ring_dirty = false;
    q.kernarg_dirty = false;
    ok = release_buffer(q.hdp_buf) && ok;
    ok = release_buffer(q.rw_ptr_buf) && ok;
    ok = release_buffer(q.cwsr_buf) && ok;
    ok = release_buffer(q.eop_buf) && ok;
    ok = release_buffer(q.ring_buf) && ok;
    return ok;
}

// SDMA copy engine page granularity for addressing checks (4 KiB, or 64 KiB on a large-page host).
namespace {
uint64_t sdma_page_bytes() {
    const long page = ::sysconf(_SC_PAGESIZE);
    return page > 0 ? static_cast<uint64_t>(page) : 4096ULL;
}
} // namespace

bool Device::create_sdma_queue(size_t gpu_idx) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    auto fail = [&](const char* why, const std::string& what = {}) {
        if (gpu_idx < sdma_errors_.size())
            sdma_errors_[gpu_idx] = "GPU " + std::to_string(gpu_idx) + ": " + why + (what.empty() ? "" : " (" + what + ")");
        destroy_sdma_queue(gpu_idx);
        return false;
    };
    if (process_poisoned()) {
        if (gpu_idx < sdma_errors_.size()) sdma_errors_[gpu_idx] = "KFD runtime is poisoned (queue DESTROY failed earlier)";
        return false;
    }
    if (gpu_idx >= devices_.size() || kfd_fd_ < 0) return fail("SDMA queue requested before the runtime opened");
    if (sdma_.size() != devices_.size()) return fail("SDMA queue table not initialized");
    // Never overwrite a live record: its queue and buffers would be orphaned. No fail(): that would tear it down.
    if (sdma_[gpu_idx].queue_active) return false;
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
        const long slot = bo_reserve();
        if (slot < 0) { munmap(p, bytes); return false; }
        std::memset(p, 0, bytes);
        if (mlock(p, bytes) != 0) { bo_abort(slot); munmap(p, bytes); return false; }
        kfd_ioctl_alloc_memory_of_gpu_args args{};
        args.va_addr     = va;
        args.size        = bytes;
        args.mmap_offset = va;
        args.gpu_id      = devices_[gpu_idx].gpu_id;
        args.flags       = KFD_IOC_ALLOC_MEM_FLAGS_USERPTR | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE |
                           KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE | KFD_IOC_ALLOC_MEM_FLAGS_COHERENT |
                           KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &args) != 0) {
            bo_abort(slot);
            munmap(p, bytes);
            return false;
        }
        bo_commit(slot, args.handle, args.va_addr, bytes, p, bytes, false, lifetime_nonce());
        out = KfdBuffer{};
        out.va           = args.va_addr;
        out.size         = bytes;
        out.handle       = args.handle; out.set_lifetime_nonce(lifetime_nonce());
        out.host_ptr     = p;
        out.owner_gpu_id = args.gpu_id;
        out.flags        = args.flags;
        out.is_userptr   = false;
        if (!map_to_gpu(out, devices_[gpu_idx].gpu_id)) { (void) release_buffer(out); return false; }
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
    // Mapped on all cards: with map_all_gpus=false only device 0 may use it, and rank 1 or 2 faults (MEASURED 2026-12-23).
    if (!alloc_userptr_pinned(4ULL * 1024ULL * 1024ULL, q.bounce_buf, true)) return fail("SDMA bounce buffer allocation failed");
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

bool Device::release_sdma_queue_hw(size_t gpu_idx) {
    if (gpu_idx >= sdma_.size()) return true;
    if (process_poisoned()) return false;
    auto& q = sdma_[gpu_idx];
    if (q.doorbell_map) {
        munmap(q.doorbell_map, q.doorbell_map_size);
        q.doorbell_map = nullptr;
        q.doorbell = nullptr;
    }
    if (q.queue_active && kfd_fd_ >= 0) {
        kfd_ioctl_destroy_queue_args dargs{};
        dargs.queue_id = q.queue_id;
        if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_DESTROY_QUEUE, &dargs) != 0) {
            quarantine("SDMA", gpu_idx, q.queue_id, errno);
            return false;
        }
        q.queue_id = 0;
        q.queue_active = false;
    }
    return true;
}

bool Device::destroy_sdma_queue(size_t gpu_idx) {
    if (gpu_idx >= sdma_.size()) return true;
    if (!release_sdma_queue_hw(gpu_idx)) return false;
    auto& q = sdma_[gpu_idx];
    for (KfdBuffer* qb : {&q.bounce_buf, &q.fence_buf, &q.rw_ptr_buf, &q.ring_buf}) bo_adopt_descriptor(*qb, lifetime_nonce_);
    bool ok = release_buffer(q.bounce_buf);
    ok = release_buffer(q.fence_buf) && ok;
    ok = release_buffer(q.rw_ptr_buf) && ok;
    ok = release_buffer(q.ring_buf) && ok;
    if (!ok) return false;   // quarantined: keep the aliases into pages that are still registered
    q.bounce_host = nullptr;
    q.bounce_page_h2d.clear();
    q.write_ptr = nullptr;
    q.read_ptr = nullptr;
    return true;
}

void Device::shutdown() {
    active_compute_ranks_ = 0;
    // Every early return below leaves the Device half-shut: refuse new work until a shutdown() runs to the end.
    teardown_pending_ = true;
    // Poisoned (now or earlier): touch nothing. No DESTROY, free, munmap of a BO or close; the kernel tears the
    // process down in order. Records stay as they are so ownership stays visible.
    if (process_poisoned()) return;
    // Phase 0: prove every rank idle before any DESTROY. One busy or unprovable rank leaves the whole device to
    // process teardown: nothing is destroyed, freed, unmapped or closed, and the process stays poisoned.
    if (!queues_idle_preflight(true)) return;
    // Phase 1: stop every queue before any memory is released. The first failed DESTROY stops everything,
    // so later ranks are not destroyed and nothing is freed.
    for (size_t i = 0; i < sdma_.size(); ++i)
        if (!release_sdma_queue_hw(i)) return;
    for (size_t i = 0; i < queues_.size(); ++i)
        if (!release_aql_queue_hw(i)) return;
    // From here every release can be refused. A refusal (latched or not: a stale/mismatched descriptor is refused without
    // a latch) stops each phase WITHOUT clear() and without close(): records, fds and mappings stay for process teardown
    // (registry holds the BOs). J4: the unlatched refusals are detected through the refusal counter.
    const auto refusals_at_start = release_refusal_count();
    auto refused = [&] { return process_poisoned() || release_refusal_count() != refusals_at_start; };
    for (size_t i = 0; i < sdma_.size(); ++i) destroy_sdma_queue(i);
    if (refused()) return;
    sdma_.clear();
    sdma_errors_.clear();
    for (size_t i = 0; i < queues_.size(); ++i) destroy_aql_queue(i);
    if (refused()) return;
    queues_.clear();
    for (auto& m : loaded_modules_) {
        for (auto& cb : m.code_buffers) (void) release_buffer(cb);
    }
    if (refused()) return;
    loaded_modules_.clear();
    for (auto& cb : code_buffers_) (void) release_buffer(cb);
    if (refused()) return;
    code_buffers_.clear();
    kernels_.clear();
    last_hsaco_dir_.clear();
    reload_generation_ = 0;
    for (auto& b : p2p_flag_slices_) (void) release_buffer(b);
    for (auto& b : p2p_payload_slices_) (void) release_buffer(b);
    if (refused()) return;
    p2p_flag_slices_.clear();
    p2p_payload_slices_.clear();
    if (mailbox_flag_buf_.handle) (void) release_buffer(mailbox_flag_buf_);
    if (mailbox_payload_buf_.handle) (void) release_buffer(mailbox_payload_buf_);
    (void) release_buffer(host_pinned_arena_);
    if (kapatch_table_.handle) (void) release_buffer(kapatch_table_);
    for (auto& b : raw_token_buffers_) (void) release_buffer(b);
    if (refused()) return;
    for (auto& a : vram_arenas_) {
        for (auto& cb : a.chunks) (void) release_buffer(cb);
        if (refused()) return;
        a.chunks.clear();
        if (a.slab.handle) (void) release_buffer(a.slab);
        if (refused()) return;
    }
    vram_arenas_.clear();
    for (auto& g : devices_) {
        if (g.drm_fd >= 0) { ::close(g.drm_fd); g.drm_fd = -1; }
    }
    devices_.clear();
    if (kfd_fd_ >= 0) { ::close(kfd_fd_); kfd_fd_ = -1; }
    if (dlog_fd_ >= 0) { ::close(dlog_fd_); dlog_fd_ = -1; }
    open_ = false;
    teardown_pending_ = false;
}

std::vector<std::string> Device::loaded_module_names() const {
    std::vector<std::string> names;
    names.reserve(loaded_modules_.size());
    for (const auto& m : loaded_modules_) names.push_back(m.name);
    std::sort(names.begin(), names.end());
    return names;
}

bool Device::load_code_object(const std::string& path, std::string* err) {
    if (teardown_pending_) return teardown_refusal(err);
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
            for (size_t j = 0; j < g; ++j) (void) release_buffer(staged_bufs[j]);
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
    if (teardown_pending_) return teardown_refusal(err);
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
            for (size_t j = 0; j < g; ++j) (void) release_buffer(staged_bufs[j]);
            return false;
        }
    }
    std::vector<std::string> new_names;
    if (!staged_k.empty()) {
        new_names.reserve(staged_k[0].size());
        for (const auto& [kn, _] : staged_k[0]) new_names.push_back(kn);
    }
    // Hot-swap under resident weights: every old kernel name must still be exported by the new code object before
    // any cached kernel_object pointer is touched. Fail closed (release the staged BOs, map nothing) otherwise.
    if (existing) {
        for (size_t g = 0; g < ng; ++g) {
            for (const auto& old_kn : existing->kernel_names) {
                if (!staged_k[g].count(old_kn)) {
                    for (size_t j = 0; j < ng; ++j) (void) release_buffer(staged_bufs[j]);
                    if (err) *err = "hot-swap refused: module '" + stem + "' no longer exports kernel '" + old_kn + "'";
                    return false;
                }
            }
        }
    }
    if (existing) {
        for (size_t g = 0; g < ng; ++g) {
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
    // Update existing LoadedKernel entries IN PLACE (never erase/reinsert) so any external cached LoadedKernel*
    // pointer (DS4.1 raw replay seed/copy kernels, DSpark replay bindings) stays valid and observes the new
    // kd_gpu_va/kernarg_size immediately; new symbols are inserted. Then drop every cached DS4.1 prebaked AQL
    // ring: token/raw prebaked (`prebaked`), batched verify (`verify_prebaked_chunks`), and DSpark single-replay
    // (`prebaked`) templates, together with their cached kernel_object pointers. The next generate() rebuilds
    // packet templates from the new kernel_object VAs without reloading weights.
    for (size_t g = 0; g < ng; ++g) {
        for (const auto& [kn, lk] : staged_k[g]) {
            auto it = kernels_[g].find(kn);
            if (it != kernels_[g].end()) it->second = lk;
            else kernels_[g].emplace(kn, lk);
        }
    }
    for (auto& q : queues_) q.invalidate_reloaded_code();
    ++reload_generation_;
    return true;
}

bool Device::reload_all_hsacos(std::string* err) {
    if (teardown_pending_) return teardown_refusal(err);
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
    ++dispatch_epoch_;
}

void Device::mark_dispatch_epoch() {
    if (record_dispatches_) close_dispatch_epoch();
}

bool Device::swap_code_dir(const std::string& dir, std::vector<std::string>* swapped, std::string* err) {
    if (teardown_pending_) return teardown_refusal(err);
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
        std::vector<std::string> prev_paths;
        for (auto& m : loaded_modules_)
            if (m.name == name) { prev_paths.push_back(m.path); m.path = next; }
        if (!reload_hsaco(name, err)) {
            size_t pi = 0;
            for (auto& m : loaded_modules_)
                if (m.name == name && pi < prev_paths.size()) m.path = prev_paths[pi++];
            return false;
        }
        if (swapped) swapped->push_back(name);
    }
    run_epochs_.clear();  // the next arm is judged on its own runs
    return true;
}

bool Device::load_hsaco_dir(const std::string& hsaco_dir, std::string* err) {
    if (teardown_pending_) return teardown_refusal(err);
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
        // Large-M prefill kernel suite (core/fast_prefill_suite.hpp, VJ_FAST_PREFILL) plus the batched BAR0
        // AllReduce object. Loaded and gated when present; the engine resolves the kernels by name at setup and keeps
        // every M = 1 path when an object is absent. The AllReduce one belongs to VJ_BAR0_AR_BATCH, whose dispatch
        // lives in vm_engine.cpp (batch_arb_va) and not in the suite -- without this entry its try_k() never resolves
        // and the lever is silently inert.
        "vj_prefill_gemm_q8.hsaco",
        "vj_mla_flash_prefill.hsaco",
        "vj_prefill_moe_q3_grouped.hsaco",
        "vj_prefill_moe_q3_turbo.hsaco",
        // W76 DS41 prefill turbo: bit-identical tiled W4A4 trunk GEMM + int8 indexer score (VJ_DS41_PREFILL_TURBO).
        "vj_prefill_turbo.hsaco",
        "vj_vm_moe_iq_grouped.hsaco",
        "vj_vm_bar0_ar_batch.hsaco",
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
        // bailingmoe3 straight-line dense-projection phases (VmEngine binds them by symbol; loaded when built).
        "vj_ling_straight.hsaco",
    };
    const std::string moe_obj = vegajet::moe_dot8::object_for(vegajet::moe_dot8::swiglu_limit());
    for (const char* f0 : optional) {
        // vj_moe_dot8 / vj_moe_dot8_swl10 export the same symbols: load the one the model's SwiGLU limit selects.
        const char* f = std::strcmp(f0, vegajet::moe_dot8::kDefaultObject) == 0 ? moe_obj.c_str() : f0;
        const fs::path p = fs::path(dir) / f;
        std::error_code ec;
        if (fs::exists(p, ec)) {
            if (!load_code_object(p.string(), err)) return false;
        }
    }
    // VEGAJET_DENSE_W4=1 opt-in Ling dense W4 twins (ops/kernels/vj_ling_dense_w4.hip): core/vm_ling_dispatch.cpp
    // selects the four vj_ling_{kda_pre,kda_post,ffn_pre,ffn_post}_w4 symbols only when the lever is armed, so an
    // unset/default run never maps this code object. Loaded when built; a missing object fails at VmEngine::create
    // if the lever is actually used, never at run time.
    const char* dense_w4 = std::getenv("VEGAJET_DENSE_W4");
    if (dense_w4 && std::strcmp(dense_w4, "1") == 0) {
        for (const char* f : {"vj_ling_dense_w4.hsaco", "vj_ling_mla_w4.hsaco"}) {
            const fs::path p = fs::path(dir) / f;
            std::error_code ec;
            if (fs::exists(p, ec) && !load_code_object(p.string(), err)) return false;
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
    if (teardown_pending_) return teardown_refusal(err);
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
    if (teardown_pending_) return teardown_refusal(err);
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

    // SHA-256 HSACO manifest preflight on EVERY launch (not only --warm-arms): refuses corrupt or
    // stale code objects and prints the accepted (resolved_path, sha256) pair on startup.
    {
        const auto man = preflight_guards::verify_hsaco_manifest_bytes(hsaco_path, elf.data(), elf.size());
        if (!man.ok) {
            if (err) *err = "FATAL: hsaco manifest preflight: " + man.why;
            return false;
        }
        std::fprintf(stderr, "[vegajet::kfd] hsaco manifest ok: %s\n", man.pair().c_str());
    }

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
    // VJ_CODE_VRAM=1: kernel code in card memory (L2-cacheable). In GTT every instruction-cache miss crosses PCIe, and
    // each launch of a different kernel starts with a cold instruction cache.
    static const bool code_vram = [] { const char* e = std::getenv("VJ_CODE_VRAM"); return e && std::strcmp(e, "1") == 0; }();
    cargs.flags   = (code_vram ? KFD_IOC_ALLOC_MEM_FLAGS_VRAM | KFD_IOC_ALLOC_MEM_FLAGS_PUBLIC | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE
                               : KFD_IOC_ALLOC_MEM_FLAGS_GTT) |
                    KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_EXECUTABLE;
    const long cslot = bo_reserve();
    if (cslot < 0) { if (err) *err = "GTT code alloc refused: ownership registry full for " + hsaco_path; return false; }
    if (kfd_ioctl(kfd_fd_, AMDKFD_IOC_ALLOC_MEMORY_OF_GPU, &cargs) != 0) {
        bo_abort(cslot);
        if (err) *err = "GTT code alloc failed for " + hsaco_path;
        return false;
    }
    bo_commit(cslot, cargs.handle, cargs.va_addr, image_size, nullptr, 0, false, lifetime_nonce());
    KfdBuffer cbuf{};
    cbuf.va           = cargs.va_addr;
    cbuf.size         = image_size;
    cbuf.handle       = cargs.handle; cbuf.set_lifetime_nonce(lifetime_nonce());
    cbuf.owner_gpu_id = cargs.gpu_id;
    cbuf.flags        = cargs.flags;
    void* mapped = mmap(nullptr, image_size, PROT_READ | PROT_WRITE, MAP_SHARED,
                        devices_[gpu_idx].drm_fd, static_cast<off_t>(cargs.mmap_offset));
    if (mapped == MAP_FAILED) { (void) release_buffer(cbuf); if (err) *err = "mmap(code GTT) failed"; return false; }
    cbuf.host_ptr = mapped;
    bo_set_host(cbuf.handle, mapped, image_size);
    if (!map_to_gpu(cbuf, devices_[gpu_idx].gpu_id)) { (void) release_buffer(cbuf); if (err) *err = "map_to_gpus(code) failed"; return false; }

    std::memset(cbuf.host_ptr, 0, image_size);
    for (uint16_t i = 0; i < ehdr->e_phnum; ++i) {
        if (phdrs[i].p_type != PT_LOAD) continue;
        std::memcpy(reinterpret_cast<uint8_t*>(cbuf.host_ptr) + (phdrs[i].p_vaddr - min_vaddr),
                    elf.data() + phdrs[i].p_offset, phdrs[i].p_filesz);
    }
    if (code_vram) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        __builtin_ia32_sfence();
        if (queues_[gpu_idx].hdp_flush) *queues_[gpu_idx].hdp_flush = 1u;
        for (uint16_t i = 0; i < ehdr->e_phnum; ++i) {  // read back over the bus: posted writes are out, content is right
            if (phdrs[i].p_type != PT_LOAD) continue;
            if (std::memcmp(reinterpret_cast<uint8_t*>(cbuf.host_ptr) + (phdrs[i].p_vaddr - min_vaddr),
                            elf.data() + phdrs[i].p_offset, phdrs[i].p_filesz) != 0) {
                (void) release_buffer(cbuf);
                if (err) *err = "code object in card memory reads back different: " + hsaco_path;
                return false;
            }
        }
        static std::atomic<unsigned> told{0};
        if (!told.fetch_add(1)) std::fprintf(stderr, "[vegajet::kfd] VJ_CODE_VRAM=1: kernel code in card memory\n");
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
                (void) release_buffer(cbuf);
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
        (void) release_buffer(cbuf);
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

// The prepare callback uses the normal enqueue ABI. Park its headers even on
// host-kernarg queues: a CP polling an old doorbell must see only INVALID until
// every peer has a complete, validated window. No state shared across owners.
static thread_local KfdAqlQueue* preparing_group_queue = nullptr;
static thread_local size_t preparing_group_limit = 0;

bool Device::enqueue_kernel(size_t gpu_idx, const LoadedKernel& kernel,
                             uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                             uint32_t block_x, uint32_t block_y, uint32_t block_z,
                             const void* kernargs, size_t kernarg_bytes,
                             bool barrier, uint32_t dynamic_lds_bytes) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    if (process_poisoned() || gpu_idx >= active_compute_ranks_) return false;
    if (record_dispatches_) dispatched_names_.insert(kernel.name);
    if (dlog_fd_ >= 0)
        dprintf(dlog_fd_, "E rank=%zu seq=%llu kernel=%s grid=%ux%ux%u block=%ux%ux%u kernarg=%zu barrier=%d\n", gpu_idx,
                static_cast<unsigned long long>(++dlog_seq_), kernel.name.c_str(), grid_x, grid_y, grid_z, block_x, block_y, block_z,
                kernarg_bytes, barrier ? 1 : 0);
    // Host preflight guards (core/vj_preflight_guards.hpp): fail closed before touching the ring.
    if (const auto g = preflight_guards::check_workitem_grid(grid_x, grid_y, grid_z, block_x, block_y, block_z); !g.ok) {
        std::fprintf(stderr, "[vegajet::kfd] rank %zu kernel %s: %s\n", gpu_idx, kernel.name.c_str(), g.why.c_str());
        return false;
    }
    auto& q = queues_[gpu_idx];
    if (preparing_group_queue && (preparing_group_queue != &q || q.staged_packets >= preparing_group_limit))
        return false;
    if (const auto g = preflight_guards::check_staged_packet_room(q.staged_packets, q.ring_packets); !g.ok) {
        std::fprintf(stderr, "[vegajet::kfd] rank %zu kernel %s: %s\n", gpu_idx, kernel.name.c_str(), g.why.c_str());
        return false;
    }
    const size_t hidden_off = align_up(kernarg_bytes, 8ULL);
    const size_t total_ka   = std::max<size_t>(hidden_off + 256, kernel.kernarg_size);
    if (total_ka > 1024) return false;

    if (q.kernarg_slot >= 2048u) {
        std::fprintf(stderr, "[vegajet::kfd] rank %zu exhausted %u kernarg slots: read=%llu fence_end=%llu next=%llu\n",
                     gpu_idx, q.kernarg_slot, static_cast<unsigned long long>(__atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE)),
                     static_cast<unsigned long long>(q.kernarg_fence_end), static_cast<unsigned long long>(q.next_write_idx));
        return false; // never wait for a peer whose dispatch has not yet been enqueued
    }
    const uint32_t kslot = q.kernarg_slot++;
    q.invalidate_prebaked_slots(kslot, 1);
    uint8_t* ka_dst_host = reinterpret_cast<uint8_t*>(q.kernarg_host) + static_cast<size_t>(kslot) * 1024ULL;
    const uint64_t ka_dst_va = q.kernarg_va + static_cast<uint64_t>(kslot) * 1024ULL;

    // Bytes [kernarg_bytes, total_ka) (zero padding + implicit args) depend only on this key. When the slot already
    // holds them (same launch shape as the last token that used this slot), skip the memset + implicit-args rewrite
    // and copy only the explicit bytes. VJ_KA_TEMPLATE=0 restores the full rewrite for A/B runs.
    static const bool ka_template = [] {
        const char* e = std::getenv("VJ_KA_TEMPLATE");
        return !(e && std::strcmp(e, "0") == 0);
    }();
    KfdAqlQueue::KernargSlotKey key;
    key.grid_x = grid_x; key.grid_y = grid_y; key.grid_z = grid_z;
    key.block_x = block_x; key.block_y = block_y; key.block_z = block_z;
    key.explicit_bytes = static_cast<uint32_t>(kernarg_bytes);
    key.total_bytes = static_cast<uint32_t>(total_ka);
    KfdAqlQueue::KernargSlotKey* slot_key = kslot < q.kernarg_keys.size() ? &q.kernarg_keys[kslot] : nullptr;
    if (ka_template && slot_key && *slot_key == key) {
        if (kernargs && kernarg_bytes > 0) std::memcpy(ka_dst_host, kernargs, kernarg_bytes);
        else if (kernarg_bytes > 0) std::memset(ka_dst_host, 0, kernarg_bytes);
    } else {
        if (slot_key) *slot_key = KfdAqlQueue::KernargSlotKey{};  // invalid while the slot is being rewritten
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
        if (slot_key) *slot_key = key;
    }
    if (q.kernarg_vram) {   // WC bytes in flight to VRAM: the next publish flushes before any header becomes valid
        q.kernarg_dirty = true;
        q.kernarg_probe = ka_dst_host;
    }

    // Ledger D2 / hard rule 3: never stage more than ring_packets - reserve packets in one un-flushed window.
    // FlushAndWait (default) publishes what is staged and waits for the CP to fetch it; error mode refuses the
    // packet instead; off restores the pre-guard behaviour (A/B only). The aql_wait_space call below stays: it
    // bounds the ring against read_ptr, this bounds one submission against the ring.
    const AqlGuardMode gmode = aql_ring_guard_mode();
    for (uint32_t attempt = 0;; ++attempt) {
        const GuardAction act = aql_guard_apply(gmode, q.ring_guard.on_enqueue());
        if (act == GuardAction::Allow) break;
        if (act == GuardAction::Reject || attempt != 0) {
            aql_ring_guard_report(gpu_idx, q.ring_guard, act);
            return false;   // ring untouched: no idx, no slot, no header
        }
        ++q.forced_flushes;   // same counter aql_wait_space uses for a publish forced by ring pressure
        q.ring_guard.note_forced_flush();
        const bool drained = aql_guard_flush_and_drain(q, gpu_idx, 5000000ULL);
        aql_ring_guard_report(gpu_idx, q.ring_guard, act);   // forced_flushes counts this flush
        if (!drained) return false;
        q.ring_guard.reset_on_publish();
    }

    if (!aql_wait_space(q, 2u, 5000000ULL)) return false;

    const bool first_in_window = q.staged_packets == 0;
    const uint64_t idx  = q.next_write_idx++;
    ++q.staged_packets;
    const uint32_t slot = static_cast<uint32_t>(idx % q.ring_packets);
    auto* pkt = reinterpret_cast<AqlDispatchPacket*>(q.ring_buf.host_ptr) + slot;
    // AMDA invalidate-header-before-payload order: never let a stale valid header precede new payload bytes.
    if (q.ring_vram) aql_publish_header(&pkt->header, kPacketTypeInvalid);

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
    if (q.ring_vram) {
        q.ring_dirty = true;
        q.ring_probe = reinterpret_cast<volatile const uint8_t*>(pkt) + 2;
    }

    const uint16_t acquire = aql_effective_acquire(disp_acquire_, first_in_window, q.kernarg_vram);
    const uint16_t hdr = make_aql_header(kPacketTypeKernelDispatch, barrier, acquire, disp_release_);
    if ((q.kernarg_vram || q.ring_vram || preparing_group_queue == &q) &&
        q.deferred_hdr.size() == q.ring_packets)
        q.deferred_hdr[slot] = hdr;  // aql_publish_packets or group commit
    else aql_publish_header(&pkt->header, hdr);
    return true;
}

namespace {
// Separate hot loop: GCC can otherwise lower the 62-byte copy to a short
// rep movsb inside the large generic submitter. Split once at ring wrap.
template<bool Deferred>
[[gnu::noinline]] void replay_host_ring(AqlDispatchPacket* ring, uint32_t capacity, uint32_t slot,
                                        const AqlDispatchPacket* src, uint32_t left, uint16_t* parked) {
    while (left) {
        const uint32_t run = std::min(left, capacity - slot);
        for (auto* dst = ring + slot; dst != ring + slot + run; ++dst, ++src) {
            aql_publish_header(&dst->header, kPacketTypeInvalid);
            std::memcpy(reinterpret_cast<uint8_t*>(dst) + 2, reinterpret_cast<const uint8_t*>(src) + 2, 62);
            if constexpr (Deferred) parked[dst - ring] = src->header;
            else aql_publish_header(&dst->header, src->header);
        }
        left -= run;
        slot = 0;
    }
}

// Keep the cold copy loop out of the large submitter too: avoid short rep movsl
// for each spec and implicit block. The grid and 1 KiB slot bounds are checked
// for the entire batch before this runs. All three remainders are therefore zero.
[[gnu::noinline]] void bake_slots(KfdAqlQueue& q, AqlPrebakedState& np,
                                  const std::vector<AqlPrebakedDispatch>& launches,
                                  bool stream, bool virgin) {
    struct AmdhsaImplicitKernargsV5 {
        uint32_t block_count_x, block_count_y, block_count_z;
        uint16_t group_size_x, group_size_y, group_size_z;
        uint16_t remainder_x, remainder_y, remainder_z;
        uint8_t reserved0[16];
        uint64_t global_offset_x, global_offset_y, global_offset_z;
        uint16_t grid_dims;
        uint8_t reserved1[6];
    };
    static_assert(sizeof(AmdhsaImplicitKernargsV5) == 72);
    alignas(64) uint8_t image[1024];
    np.spec = launches;
    size_t soff = 0;
    for (size_t i = 0; i < launches.size(); ++i) {
        const auto& l = launches[i];
        // Retain identity only for declared raw sources; never dereference a cached pointer.
        if (!l.raw_words.bits) np.spec[i].kernargs = nullptr;
        const uint32_t slot = np.base_slot + static_cast<uint32_t>(i);
        auto* host = static_cast<uint8_t*>(q.kernarg_host) + slot * 1024ULL;
        const uint64_t va = q.kernarg_va + slot * 1024ULL;
        const uint32_t eb = np.explicit_bytes[i];
        const uint32_t tb = np.total_bytes[i];
        const size_t hidden = align_up(eb, 8ULL);
        const size_t bytes = stream && virgin ? hidden + sizeof(AmdhsaImplicitKernargsV5) : tb;
        // Construct in cacheable memory, then write WC memory in one forward pass.
        uint8_t* dst = stream ? image : host;
        std::memset(dst, 0, bytes);
        if (l.kernargs && eb) {
            std::memcpy(dst, l.kernargs, eb);
            std::memcpy(np.shadow.data() + soff, l.kernargs, eb);
        }
        AmdhsaImplicitKernargsV5 imp{};
        imp.block_count_x = l.grid_x / l.block_x;
        imp.block_count_y = l.grid_y / l.block_y;
        imp.block_count_z = l.grid_z / l.block_z;
        imp.group_size_x = static_cast<uint16_t>(l.block_x);
        imp.group_size_y = static_cast<uint16_t>(l.block_y);
        imp.group_size_z = static_cast<uint16_t>(l.block_z);
        imp.grid_dims = 3u;
        std::memcpy(dst + hidden, &imp, sizeof(imp));
        if (stream) std::memcpy(host, image, bytes);
        if (slot < q.kernarg_keys.size()) q.kernarg_keys[slot] = KfdAqlQueue::KernargSlotKey{};
        auto& pkt = np.packets[i]; // value-initialized: reserved words and signal stay zero
        pkt.setup = 3;
        pkt.workgroup_size_x = imp.group_size_x;
        pkt.workgroup_size_y = imp.group_size_y;
        pkt.workgroup_size_z = imp.group_size_z;
        pkt.grid_size_x = l.grid_x;
        pkt.grid_size_y = l.grid_y;
        pkt.grid_size_z = l.grid_z;
        pkt.private_segment_size = l.kernel->private_segment_fixed_size;
        pkt.group_segment_size = l.kernel->group_segment_fixed_size + l.dynamic_lds_bytes;
        pkt.kernel_object = l.kernel->kd_gpu_va;
        pkt.kernarg_address = va;
        np.slot_va[i] = va;
        np.shadow_off[i] = static_cast<uint32_t>(soff);
        soff += eb;
    }
}

bool prebaked_spec_equal(const std::vector<AqlPrebakedDispatch>& a, const std::vector<AqlPrebakedDispatch>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i)
        if (!(a[i] == b[i])) return false;
    return true;
}
// Verify replay: the kernarg bytes change every step (positions, epochs), so the launch signature compares
// everything EXCEPT the host kernarg pointer. Raw dirty plans additionally bind
// their source identity: a different producer must bake and validate anew.
bool prebaked_spec_shape_equal(const std::vector<AqlPrebakedDispatch>& a,
                               const std::vector<AqlPrebakedDispatch>& b) {
    if (a.size() != b.size()) return false;
    for (size_t i = 0; i < a.size(); ++i) {
        const auto& x = a[i];
        const auto& y = b[i];
        const bool same_kernel =
            x.kernel == y.kernel ||
            (x.kernel && y.kernel && x.kernel->kd_gpu_va == y.kernel->kd_gpu_va &&
             x.kernel->group_segment_fixed_size == y.kernel->group_segment_fixed_size &&
             x.kernel->private_segment_fixed_size == y.kernel->private_segment_fixed_size &&
             x.kernel->kernarg_size == y.kernel->kernarg_size);
        if (!same_kernel || x.grid_x != y.grid_x || x.grid_y != y.grid_y || x.grid_z != y.grid_z ||
            x.block_x != y.block_x || x.block_y != y.block_y || x.block_z != y.block_z ||
            x.kernarg_bytes != y.kernarg_bytes || x.dynamic_lds_bytes != y.dynamic_lds_bytes ||
            x.barrier != y.barrier || x.system_collective != y.system_collective || x.bar0_uc != y.bar0_uc ||
            x.raw_words.bits != y.raw_words.bits || (x.raw_words.bits && x.kernargs != y.kernargs))
            return false;
    }
    return true;
}
}  // namespace

PrebakedStatus Device::submit_prebaked_impl(size_t gpu_idx, const std::vector<AqlPrebakedDispatch>& launches,
                                            std::string* why, bool publish_now, AqlPrebakedState& pb,
                                            bool strict_verify_fences, bool raw_fast_fences, bool require_env,
                                            bool reserve_high_slots, bool* reused, uint32_t base_override,
                                            bool proposal_bar0_agent, const VerifySpecs& certified, VerifyWindow window) {
    const auto fail = [&](const char* w) {
        if (why) *why = w;
        return PrebakedStatus::Error;
    };
    const auto fallback = [&](const char* w) {
        if (why) *why = w;
        return PrebakedStatus::Fallback;
    };
    if (require_env && !aql_prebaked_enabled()) return fallback("pre-baked replay disabled");
    if (teardown_pending_) {
        (void)teardown_refusal(why);
        return PrebakedStatus::Error;
    }
    if (process_poisoned()) return fail("prebaked: KFD runtime is poisoned");
    if (Device::drain_requested()) {
        if (queues_idle_preflight(false)) {
            std::fprintf(stderr, "[vegajet::kfd] stop signal: all queues idle, exiting\n");
            std::_Exit(130);
        }
    }
    if (gpu_idx >= active_compute_ranks_ || gpu_idx >= queues_.size()) return fail("prebaked: bad rank");
    auto& q = queues_[gpu_idx];
    if (dlog_fd_ >= 0) return fallback("VEGAJET_DISPATCH_LOG requires the per-enqueue path");
    if (!q.ring_buf.host_ptr || !q.read_ptr || !q.write_ptr || !q.doorbell || !q.completion_sig || !q.kernarg_host ||
        !q.ring_packets || q.ring_packets != 2048u)
        return fail("prebaked: queue not initialised");
    const size_t n = launches.size();
    if (!n) return fail("prebaked: empty step");
    // Certified windows share all parent slots. Never patch even an unsubmitted
    // suffix until the previous slice's completion barrier has retired.
    if (certified && __atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE) != 0)
        return fail("prebaked: cannot update an outstanding verify table");
    namespace pg = vegajet::preflight_guards;
    const uint64_t chunk_cap = strict_verify_fences ? pg::kAqlVerifyChunkCapPackets : pg::kAqlChunkCapPackets;
    if (const auto g = pg::check_aql_chunked_packet_count(n, 1u, pg::kAqlRingPackets, chunk_cap); !g.ok) {
        if (why) *why = g.why;
        return PrebakedStatus::Error;
    }
    pg::AqlChunkPlan plan;
    if (const auto g = pg::plan_aql_chunks(n, plan, chunk_cap); !g.ok) {
        if (why) *why = g.why;
        return PrebakedStatus::Error;
    }
    // The verify fast path is a single-ring replay: the caller splits at kAqlVerifyChunkCapPackets before calling us.
    if (reserve_high_slots && plan.chunks != 1u) return fallback("cached pre-baked replay needs a single chunk");
    // VJ_DS41_DSPARK_FAST_DRAFT=1: the three DSpark draft stages are ONE pre-baked replay; a second chunk would
    // introduce a host wait/roundtrip between stages. Fail closed before touching the ring.
    if (ds41_dspark_fast_draft::env_on() && plan.chunks != 1u)
        return fail("prebaked: VJ_DS41_DSPARK_FAST_DRAFT requires a single pre-baked chunk (dispatches < 1536)");
    if (!publish_now && plan.chunks != 1u) return fallback("deferred pre-baked replay needs a single chunk");
    // Deferred submission cannot publish or wait here. Its next packet may wait for a peer that is still unstaged.
    if (!publish_now) {
        const uint64_t outstanding = q.next_write_idx - __atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE);
        if (outstanding >= q.ring_packets - (n + 2u) || q.staged_packets + n > q.ring_packets - 1u ||
            q.ring_guard.pending + n > q.ring_guard.limit)
            return fail("prebaked: insufficient room for deferred submission");
        if (__atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE) != 0)
            return fail("prebaked: cannot rearm an outstanding batch signal");
    }
    constexpr uint32_t kKernargSlots = KfdAqlQueue::kLegacyKernargSlots;  // legacy ring slots (q.kernarg_slot)
    const uint32_t pool_slots = std::max<uint32_t>(q.kernarg_slots_total, kKernargSlots);
    uint32_t want_base = 0;
    if (reserve_high_slots) {
        if (n > pool_slots || n > q.ring_packets) return fallback("verify pre-baked exceeds kernarg slots");
        want_base = base_override != UINT32_MAX ? base_override : q.ring_packets - static_cast<uint32_t>(n);
        if (want_base > pool_slots - n) return fallback("verify pre-baked base exceeds kernarg slots");
        // If legacy non-prebaked packets are staged in-flight above want_base, fall back safely; otherwise
        // when the queue is idle we can safely use high slots and invalidate any overlapping M=1 prebaked cache.
        if (q.staged_packets != 0 && q.kernarg_slot > want_base) return fallback("verify high slots overlap staged legacy packets");
    } else {
        if (q.kernarg_slot + n > kKernargSlots) {
            if (q.staged_packets == 0 && n <= kKernargSlots) q.kernarg_slot = 0;
            else return fail("prebaked: kernarg slots exhausted");
        }
        want_base = q.kernarg_slot;
    }
    const uint8_t fence_policy = raw_fast_fences ? 2u
                               : strict_verify_fences ? (proposal_bar0_agent ? 3u : 1u) : 0u;
    const bool reuse = pb.valid && pb.fence_policy == fence_policy && pb.base_slot == want_base && pb.spec.size() == n &&
                       pb.verify_specs == certified &&
                       (certified || ((strict_verify_fences || raw_fast_fences) ? prebaked_spec_shape_equal(pb.spec, launches)
                                                                               : prebaked_spec_equal(pb.spec, launches)));
    if (reused) *reused = reuse;
    if (!reuse) {
        std::vector<uint32_t> totals(n), explicit_b(n);
        size_t shadow_total = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto& l = launches[i];
            if (!l.kernel) return fail("prebaked: null kernel");
            if (const auto g = pg::check_workitem_grid(l.grid_x, l.grid_y, l.grid_z, l.block_x, l.block_y, l.block_z);
                !g.ok) {
                if (why) *why = g.why;
                return PrebakedStatus::Error;
            }
            if (l.kernarg_bytes > 1024u) return fail("prebaked: explicit kernargs exceed slot size");
            const size_t hidden_off = align_up(l.kernarg_bytes, 8ULL);
            const size_t total_ka = std::max<size_t>(hidden_off + 256u, l.kernel->kernarg_size);
            if (total_ka > 1024u) return fail("prebaked: kernargs including implicit arguments exceed slot size");
            totals[i] = static_cast<uint32_t>(total_ka);
            explicit_b[i] = l.kernarg_bytes;
            shadow_total += l.kernarg_bytes;
        }

        // Both normal and verify prebakes write the same physical kernarg pool.
        // A stale shadow after an overlapping write would skip unchanged words
        // (including pointers) and leave another launch's implicit block in place.
        q.invalidate_prebaked_slots(want_base, n, &pb);
        AqlPrebakedState np;
        np.fence_policy = fence_policy;
        np.base_slot = want_base;
        np.packets.resize(n);
        np.slot_va.resize(n);
        np.explicit_bytes = std::move(explicit_b);
        np.total_bytes = std::move(totals);
        np.shadow_off.resize(n);
        np.shadow.assign(shadow_total, uint8_t{0});
        // Reserve before writing, even for non-verify bakes or a later failed submit.
        // Only the never-used high slots can omit the already-zero implicit tail.
        const bool virgin = want_base >= kKernargSlots && uint64_t(want_base) + n <= q.zero_template_end;
        if (uint64_t(want_base) + n > kKernargSlots)
            q.zero_template_end = std::min(q.zero_template_end, want_base);
        const bool stream = ds41_fast_submit_enabled() && q.kernarg_vram && strict_verify_fences;
        bake_slots(q, np, launches, stream, virgin);
        // VJ_AQL_FENCE_REPORT=1: one line per (re)baked raw/verify template with the header policy actually baked,
        // so an A/B never again measures a fence toggle the active path does not read (W70: the raw fast replay
        // ignores VJ_AQL_ACQ_NONE / VJ_AQL_RELEASE_NONE / VJ_AQL_ACQ_NONE_BAR0).
        static const bool fence_report = [] {
            const char* e = std::getenv("VJ_AQL_FENCE_REPORT");
            return e && std::strcmp(e, "1") == 0;
        }();
        if (raw_fast_fences && AqlFenceOptions::from_env().enabled()) {
            static bool warned = false;
            if (!warned) {
                warned = true;
                std::fprintf(stderr, "[vegajet::kfd] WARNING: VJ_AQL_RELEASE_NONE/ACQ_NONE/ACQ_NONE_BAR0 are ignored by the "
                                     "raw fast replay fence policy (assign_aql_raw_fast_fences)\n");
            }
        }
        for (size_t off = 0; off < n; off += plan.chunk_cap) {
            AqlFenceScopeCounts fc{};
            size_t barrier_free = 0;
            const size_t cn = std::min<size_t>(n - off, plan.chunk_cap);
            auto headers = raw_fast_fences
                ? prebaked_raw_fast_headers(launches.data() + off, cn, fence_report ? &fc : nullptr,
                                            q.kernarg_vram == 2, aql_raw_bar0_agent_enabled(),
                                            fence_report ? &barrier_free : nullptr)
                : prebaked_dispatch_headers(
                      launches.data() + off, std::min<size_t>(n - off, plan.chunk_cap), strict_verify_fences,
                      !strict_verify_fences && aql_strict_agent_enabled(), fence_report ? &fc : nullptr,
                      q.kernarg_vram == 2,
                      strict_verify_fences && (proposal_bar0_agent || aql_verify_bar0_agent_enabled()));
            if (strict_verify_fences && !raw_fast_fences && ds41moe::enabled())
                ds41moe::relax(launches.data() + off, headers);
            // barrier == 2: this kernel waits on counters in card memory (VJ_DS41_MOE_FLOW). Raw replay only; every other
            // path keeps the barrier bit, which is always correct for it. Cross-card kernels fence inside the kernel.
            if (raw_fast_fences)
                for (size_t i = 1; i < headers.size(); ++i)
                    if (launches[off + i].barrier == 2) { headers[i] &= static_cast<uint16_t>(~(1u << 8)); ++barrier_free; }
            for (size_t i = 0; i < headers.size(); ++i) np.packets[off + i].header = headers[i];
            if (fence_report) {
                if (!raw_fast_fences)
                    for (size_t i = 0; i < headers.size(); ++i) barrier_free += ((headers[i] >> 8) & 1u) == 0u;
                size_t uc = 0;
                for (size_t i = 0; i < cn; ++i) uc += launches[off + i].bar0_uc != 0;
                std::fprintf(stderr, "[vegajet::kfd] fence-report rank=%zu %s base=%u off=%zu packets=%zu barrier0=%zu "
                             "acq S/A/N=%zu/%zu/%zu rel S/A/N=%zu/%zu/%zu bar0_uc=%zu bar0_agent=%d +1 BARRIER_AND S/S\n",
                             gpu_idx, raw_fast_fences ? "raw" : (strict_verify_fences ? "verify" : "batch"), want_base,
                             static_cast<size_t>(off), fc.packets, barrier_free, fc.system_acquire, fc.agent_acquire,
                             fc.none_acquire, fc.system_release, fc.agent_release, fc.none_release, uc,
                             int((raw_fast_fences && aql_raw_bar0_agent_enabled()) ||
                                 (strict_verify_fences && (proposal_bar0_agent || aql_verify_bar0_agent_enabled()))));
            }
        }
        if (raw_fast_fences && aql_dirty_word_patch_enabled()) bake_raw_words(q, np, launches);
        if (certified) {
            np.verify_specs = certified;
            np.verify_words = bake_kernarg_words(np, launches);
        }
        pb = std::move(np);
        pb.valid = true;
        if (!reserve_high_slots) q.kernarg_slot = static_cast<uint32_t>(pb.base_slot + n);
        if (q.kernarg_vram) {
            q.kernarg_dirty = true;
            q.kernarg_probe = reinterpret_cast<volatile const uint8_t*>(
                reinterpret_cast<uint8_t*>(q.kernarg_host) + static_cast<size_t>(pb.base_slot) * 1024ULL);
        }
    } else if (pb.packet_id || pb.verify_words) {
        patch_kernarg_words(q, pb, launches, window.begin == 0);
    } else {
        // Fast in-place update: patch only the changed 4-byte words (position / epoch / cache_policy) into each
        // fixed kernarg slot; unchanged words and the whole implicit block are never rewritten.
        bool probe_set = false;
        for (size_t i = 0; i < n; ++i) {
            const uint32_t eb = pb.explicit_bytes[i];
            if (!eb) continue;
            const uint8_t* cur = static_cast<const uint8_t*>(launches[i].kernargs);
            uint8_t* sh = pb.shadow.data() + pb.shadow_off[i];
            uint8_t* slot_host = reinterpret_cast<uint8_t*>(q.kernarg_host) +
                                 static_cast<size_t>(pb.base_slot + i) * 1024ULL;
            if (!cur) {
                for (uint32_t j = 0; j < eb; ++j)
                    if (sh[j] != 0) {
                        sh[j] = 0;
                        slot_host[j] = 0;
                        if (q.kernarg_vram) {
                            q.kernarg_dirty = true;
                            if (!probe_set) { q.kernarg_probe = slot_host + j; probe_set = true; }
                        }
                    }
                continue;
            }
            if (std::memcmp(sh, cur, eb) == 0) continue;
            uint32_t j = 0;
            for (; j + 4u <= eb; j += 4u) {
                uint32_t a, b;
                std::memcpy(&a, sh + j, 4);
                std::memcpy(&b, cur + j, 4);
                if (a == b) continue;
                std::memcpy(sh + j, &b, 4);
                std::memcpy(slot_host + j, &b, 4);
                if (q.kernarg_vram) {
                    q.kernarg_dirty = true;
                    if (!probe_set) { q.kernarg_probe = slot_host + j; probe_set = true; }
                }
            }
            for (; j < eb; ++j)
                if (sh[j] != cur[j]) {
                    sh[j] = cur[j];
                    slot_host[j] = cur[j];
                    if (q.kernarg_vram) {
                        q.kernarg_dirty = true;
                        if (!probe_set) { q.kernarg_probe = slot_host + j; probe_set = true; }
                    }
                }
        }
        if (!reserve_high_slots) q.kernarg_slot = static_cast<uint32_t>(pb.base_slot + n);
    }

    // Strict verify headers depend only on this dispatch and its predecessor. A slice
    // changes only packet zero. Recompute that boundary with the normal policy (including
    // the NC SYSTEM acquire); never modify the full template or any later header.
    AqlDispatchPacket first{};
    if (window.begin) {
        first = pb.packets[window.begin];
        const auto& spec = launches[window.begin];
        uint8_t barrier = spec.barrier;
        uint16_t acquire, release;
        assign_aql_verify_fences(1, &barrier, &spec.system_collective, &acquire, &release,
                                 &spec.bar0_uc, aql_verify_bar0_agent_enabled());
        first.header = make_aql_header(kPacketTypeKernelDispatch, barrier,
                                       aql_effective_acquire(acquire, true, q.kernarg_vram), release);
    }
    const size_t end = window.count ? window.begin + window.count : n;
    // Replay: chunked ring-cap aware batch copy, single write-pointer store / single doorbell per chunk.
    for (uint64_t off = window.begin; off < end; off += plan.chunk_cap) {
        const uint32_t cn = static_cast<uint32_t>(std::min<uint64_t>(plan.chunk_cap, end - off));
        if (const auto g = pg::check_aql_chunk_packet_count(cn, plan.chunk_cap); !g.ok) {
            if (why) *why = g.why;
            return PrebakedStatus::Error;
        }
        if (!aql_wait_space(q, cn + 2u, 5000000ULL)) return fail("prebaked: aql_wait_space failed");
        if (q.staged_packets + cn > q.ring_packets - 1u || q.ring_guard.pending + cn > q.ring_guard.limit) {
            if (aql_ring_guard_mode() == AqlGuardMode::Error) return fail("prebaked: AQL ring guard window full");
            ++q.forced_flushes;
            q.ring_guard.note_forced_flush();
            if (!aql_guard_flush_and_drain(q, gpu_idx, 5000000ULL))
                return fail("prebaked: forced ring-guard flush/drain failed");
        }
        if (__atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE) != 0)
            return fail("prebaked: cannot rearm an outstanding batch signal");
        // Recording is set-valued per epoch. Never count future slices: only skip a
        // contiguous prefix already staged this epoch. Gaps merely repeat set inserts.
        const bool fast_ring = ds41_fast_submit_enabled() && !pb.packet_id && !q.ring_vram;
        if (fast_ring && record_dispatches_) {
            if (pb.recorded_epoch != dispatch_epoch_) pb.recorded_prefix = 0;
            if (off + cn > pb.recorded_prefix) {
                // The same loaded symbol typically occurs at every layer. Suppress
                // exact pointer repeats only within this call; collisions cost a set lookup.
                const LoadedKernel* seen[64]{};
                for (size_t i = std::max<size_t>(off, pb.recorded_prefix); i < off + cn; ++i) {
                    const auto* kernel = pb.spec[i].kernel;
                    auto& last = seen[(reinterpret_cast<uintptr_t>(kernel) >> 4) & 63u];
                    if (last == kernel) continue;
                    dispatched_names_.insert(kernel->name);
                    last = kernel;
                }
            }
            if (off <= pb.recorded_prefix) pb.recorded_prefix = std::max<size_t>(pb.recorded_prefix, off + cn);
            pb.recorded_epoch = dispatch_epoch_;
        }
        __atomic_store_n(&q.completion_sig->value, 1LL, __ATOMIC_RELEASE);
        const bool defer_hdr = (q.kernarg_vram || q.ring_vram || preparing_group_queue == &q) &&
                               q.deferred_hdr.size() == q.ring_packets;
        auto* ring = reinterpret_cast<AqlDispatchPacket*>(q.ring_buf.host_ptr);
        // Intervening legacy/verify writes or a group rollback break ownership.
        if (pb.packet_id && q.raw_expected_write != q.next_write_idx)
            std::fill(q.raw_slot_ids.begin(), q.raw_slot_ids.end(), 0);
        if (q.ring_vram && cn) {
            q.ring_dirty = true;
            q.ring_probe = reinterpret_cast<volatile const uint8_t*>(ring + (q.next_write_idx % q.ring_packets)) + 2;
        }
        if (fast_ring) {
            // Deferred GTT: only park headers. aql_publish_packets still orders the
            // WC/HDP readback before releasing any dispatch or completion header.
            const auto copy = defer_hdr ? replay_host_ring<true> : replay_host_ring<false>;
            const uint32_t head = window.begin ? 1u : 0u;
            if (head) copy(ring, q.ring_packets, q.next_write_idx % q.ring_packets, &first, 1, q.deferred_hdr.data());
            if (cn > head) copy(ring, q.ring_packets, (q.next_write_idx + head) % q.ring_packets,
                                pb.packets.data() + off + head, cn - head, q.deferred_hdr.data());
            q.next_write_idx += cn;
        } else for (uint32_t k = 0; k < cn; ++k) {
            const uint64_t li = off + k;
            const AqlDispatchPacket& tmpl = window.begin && !k ? first : pb.packets[static_cast<size_t>(li)];
            const uint64_t idx = q.next_write_idx++;
            const uint32_t slot = static_cast<uint32_t>(idx % q.ring_packets);
            auto* pkt = ring + slot;
            // AMDA invalidate-header-before-payload order: never let a stale valid header precede new payload bytes.
            __atomic_store_n(&pkt->header, kPacketTypeInvalid, __ATOMIC_RELEASE);
            if (__builtin_expect(pb.packet_id != 0, false)) raw_payload(q, pb, li, slot, pkt);
            else std::memcpy(reinterpret_cast<uint8_t*>(pkt) + 2, reinterpret_cast<const uint8_t*>(&tmpl) + 2, 62);
            if (defer_hdr) q.deferred_hdr[slot] = tmpl.header;
            else aql_publish_header(&pkt->header, tmpl.header);
            if (record_dispatches_) dispatched_names_.insert(pb.spec[static_cast<size_t>(li)].kernel->name);
        }
        // VJ_DS41_VERIFY_PACKET_CHECK=1: read every packet back from the ring the card fetches from and compare it
        // with the certified table; print the index-scoring grids whenever they change.
        static const bool packet_check = [] {
            const char* e = std::getenv("VJ_DS41_VERIFY_PACKET_CHECK");
            return e && std::strcmp(e, "1") == 0;
        }();
        if (packet_check && certified) {
            static uint64_t checked = 0, wrong = 0;
            static std::map<std::array<size_t, 3>, std::vector<uint32_t>> last;
            std::vector<uint32_t> score;
            for (uint32_t k = 0; k < cn; ++k) {
                const auto& l = launches[static_cast<size_t>(off + k)];
                const volatile AqlDispatchPacket& p = ring[(q.next_write_idx - cn + k) % q.ring_packets];
                ++checked;
                wrong += p.grid_size_x != l.grid_x || p.grid_size_y != l.grid_y || p.grid_size_z != l.grid_z ||
                         p.workgroup_size_x != l.block_x || p.kernel_object != pb.packets[static_cast<size_t>(off + k)].kernel_object;
                if (l.kernel->name.find("idx_score") != std::string::npos) score.push_back(uint32_t(p.grid_size_x));
            }
            auto& prev = last[{gpu_idx, n, static_cast<size_t>(off)}];
            if (wrong || (!score.empty() && prev != score)) {
                std::string g;
                for (uint32_t x : score) g += " " + std::to_string(x);
                std::fprintf(stderr, "[packet-check] card=%zu packets=%zu from=%zu grids=%s | rebaked=%d checked=%llu wrong=%llu\n",
                             gpu_idx, n, static_cast<size_t>(off), g.c_str(), int(!reuse),
                             static_cast<unsigned long long>(checked), static_cast<unsigned long long>(wrong));
                prev = score;
            }
        }
        q.staged_packets += cn;
        q.ring_guard.on_enqueue_bulk(cn);
        const uint64_t bidx = q.next_write_idx++;
        const uint32_t bslot = static_cast<uint32_t>(bidx % q.ring_packets);
        if (pb.packet_id) {
            q.raw_slot_ids[bslot] = 0;
            q.raw_expected_write = q.next_write_idx;
        }
        auto* raw = reinterpret_cast<uint64_t*>(ring + bslot);
        auto* raw16 = reinterpret_cast<uint16_t*>(raw);
        aql_publish_header(&raw16[0], kPacketTypeInvalid);
        raw16[1] = raw16[2] = raw16[3] = 0;
        for (int k = 1; k < 7; ++k) raw[k] = 0;
        raw[7] = q.rw_ptr_buf.va + 0x200;
        const uint16_t bhdr = prebaked_completion_header();
        if (defer_hdr) q.deferred_hdr[bslot] = bhdr;
        else aql_publish_header(&raw16[0], bhdr);
        q.kernarg_fence_end = q.next_write_idx;
        if (!publish_now) return PrebakedStatus::Submitted;
        if (!aql_publish_packets(q)) return fail("prebaked: aql_publish_packets failed");
        if (off + cn < end) {
            if (!wait_chunk_complete(gpu_idx)) return fail("prebaked: wait_chunk_complete failed");
            if (!reserve_high_slots) q.kernarg_slot = static_cast<uint32_t>(pb.base_slot + n);
        }
    }
    return PrebakedStatus::Submitted;
}

PrebakedStatus Device::submit_prebaked(size_t gpu_idx, const std::vector<AqlPrebakedDispatch>& launches,
                                       std::string* why, bool publish_now, bool* reused,
                                       bool strict_fences, bool bar0_agent) {
    if (reused) *reused = false;
    if (gpu_idx >= active_compute_ranks_ || gpu_idx >= queues_.size()) {
        if (why) *why = "prebaked: bad rank";
        return PrebakedStatus::Error;
    }
    return submit_prebaked_impl(gpu_idx, launches, why, publish_now, queues_[gpu_idx].prebaked,
                                strict_fences, /*raw_fast_fences=*/false, /*require_env=*/true,
                                /*reserve_high_slots=*/false, reused, UINT32_MAX, bar0_agent);
}

PrebakedStatus Device::submit_verify_prebaked(size_t gpu_idx, const std::vector<AqlPrebakedDispatch>& launches,
                                             std::string* why, bool* reused, uint64_t cache_key,
                                             const VerifySpecs& certified, VerifyWindow window) {
    if (reused) *reused = false;
    const bool bound = certified && ds41_fast_submit_enabled() && certified.get() == &launches;
    if ((window.begin || window.count) &&
        (!bound || !window.count || window.begin > launches.size() || window.count > launches.size() - window.begin ||
         launches.size() > preflight_guards::kAqlVerifyChunkCapPackets)) {
        if (why) *why = "invalid or uncertified verify window";
        return PrebakedStatus::Error;
    }
    static const bool disabled = [] {
        const char* e = std::getenv("VJ_VERIFY_FAST_AQL");
        return e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0 || std::strcmp(e, "false") == 0);
    }();
    if (disabled || gpu_idx >= queues_.size()) {
        if (why) *why = disabled ? "VJ_VERIFY_FAST_AQL disabled" : "verify rank has no queue";
        return PrebakedStatus::Fallback;
    }
    if (bound)
        return submit_cached_prebaked(gpu_idx, launches, why, reused, cache_key, true, 1u, true, certified, window);
    return submit_cached_prebaked(gpu_idx, launches, why, reused, cache_key, /*verify=*/true);
}

// submit_group owns an empty legacy window, so dispatch i has slot i. Use a
// transient bake: GPU-written words must NEVER survive as a clean host shadow.
bool Device::stage_kapatch_chain(size_t rank, const std::vector<AqlPrebakedDispatch>& specs) {
    if (rank >= queues_.size() || specs.size() < 4 || preparing_group_limit != specs.size() ||
        preparing_group_queue != &queues_[rank] || drain_requested()) return false;
    auto& q = queues_[rank];
    if (q.kernarg_slot || q.staged_packets || q.deferred_hdr.size() != q.ring_packets) return false;
    const uint32_t slot = static_cast<uint32_t>(specs.size() - 1);
    const auto target = q.next_write_idx + slot;
    const auto& g = specs[slot - 2];
    const auto& retire = specs[slot - 1];
    const auto& v = specs[slot];
    const auto* noop = get_kernel(rank, "vj_ds41_kapatch_noop");
    if (!noop || !g.kernel || !retire.kernel || !v.kernel || !g.kernargs || !v.kernargs ||
        g.kernel != get_kernel(rank, "vj_ds41_kapatch") || retire.kernel != get_kernel(rank, "vj_ds41_kapatch_retire") ||
        v.kernel != get_kernel(rank, "vj_ds41_kapatch_verify") || retire.kernargs != g.kernargs ||
        g.kernarg_bytes != sizeof(kapatch::KapatchArgs) || retire.kernarg_bytes != g.kernarg_bytes ||
        v.kernarg_bytes != sizeof(kapatch::VerifySeed)) return false;
    const auto& a = *static_cast<const kapatch::KapatchArgs*>(g.kernargs);
    if (a.flags != kapatch::kChainFlags || !kapatch::is_valid_kapatch_params(a) || !a.status_va ||
        a.noop_kernel_object != noop->kd_gpu_va || a.verify_pkt_va != next_ring_packet_va(rank, slot) ||
        a.verify_kernarg_va != kernarg_slot_va(rank, slot) || a.baked_verify_m != v.grid_y) return false;
    AqlPrebakedState image;
    if (submit_prebaked_impl(rank, specs, nullptr, /*publish_now=*/false, image,
                             true, false, false, false) != PrebakedStatus::Submitted) return false;
    return park_kapatch_target(q, target, image, specs.size());
}

PrebakedStatus Device::stage_raw_prebaked(size_t gpu_idx, const std::vector<AqlPrebakedDispatch>& launches,
                                         std::string* why, bool* reused, uint64_t cache_key) {
    if (reused) *reused = false;
    if (gpu_idx >= queues_.size() || preparing_group_queue != &queues_[gpu_idx] ||
        preparing_group_limit != launches.size()) return PrebakedStatus::Error;
    return submit_cached_prebaked(gpu_idx, launches, why, reused, cache_key, /*verify=*/false);
}

PrebakedStatus Device::submit_proposal_prebaked(size_t gpu_idx, const std::vector<AqlPrebakedDispatch>& launches,
                                               std::string* why, bool publish_now, bool* reused, uint64_t cache_key) {
    if (reused) *reused = false;
    static const bool disabled = [] {
        const char* e = std::getenv("VJ_DSPARK_TEMPLATE_CACHE");
        return e && (std::strcmp(e, "0") == 0 || std::strcmp(e, "off") == 0);
    }();
    if (disabled || gpu_idx >= active_compute_ranks_ || gpu_idx >= queues_.size()) {
        if (why) *why = disabled ? "VJ_DSPARK_TEMPLATE_CACHE disabled" : "proposal rank has no queue";
        return PrebakedStatus::Fallback;
    }
    // Only the template region keeps a proposal template out of the legacy ring (no overlap with q.kernarg_slot);
    // the legacy 2048-slot layout keeps the old shared q.prebaked route.
    if (queues_[gpu_idx].template_slot_floor() == 0u) {
        if (why) *why = "DSpark template cache needs the kernarg template region (VJ_AQL_TEMPLATE_SLOTS > 0)";
        return PrebakedStatus::Fallback;
    }
    return submit_cached_prebaked(gpu_idx, launches, why, reused, cache_key, /*verify=*/true, /*kind=*/2u, publish_now);
}

size_t Device::cached_prebaked_entries(size_t gpu_idx, int kind) const {
    if (gpu_idx >= queues_.size()) return 0;
    size_t n = 0;
    for (const auto& e : queues_[gpu_idx].verify_prebaked_chunks)
        if (e.state.valid && (kind < 0 || e.kind == static_cast<uint8_t>(kind))) ++n;
    return n;
}

uint64_t Device::next_ring_packet_va(size_t gpu_idx, uint64_t offset) const {
    if (gpu_idx >= queues_.size()) return 0;
    const auto& q = queues_[gpu_idx];
    return aql_ring_slot_gpu_va(q, q.next_write_idx + offset);
}

uint64_t Device::kernarg_slot_va(size_t gpu_idx, uint32_t slot) const {
    if (gpu_idx >= queues_.size()) return 0;
    const auto& q = queues_[gpu_idx];
    if (q.kernarg_va == 0ull || slot >= q.kernarg_slots_total) return 0;
    return q.kernarg_va + static_cast<uint64_t>(slot) * 1024ULL;
}

PrebakedStatus Device::submit_cached_prebaked(size_t gpu_idx, const std::vector<AqlPrebakedDispatch>& launches,
                                             std::string* why, bool* reused, uint64_t cache_key, bool verify,
                                             uint8_t kind, bool publish_now, const VerifySpecs& certified, VerifyWindow window) {
    const size_t n = launches.size();
    if (!n) {
        if (why) *why = "prebaked: empty step";
        return PrebakedStatus::Fallback;
    }
    if (kind == 0xff) kind = verify ? 1u : 0u;
    // Raw slices keep their deferred group publish; verify always publishes; a DSpark proposal follows the caller.
    const bool publish = kind == 1u ? true : kind == 0u ? false : publish_now;
    const bool strict = kind != 0u;
    const bool proposal_agent = kind == 2u;
    auto& q = queues_[gpu_idx];
    auto& cache = q.verify_prebaked_chunks;
    // Placement window: the template region [floor, top) when present, else the top of the shared legacy pool.
    const uint32_t kKernargSlots = std::max<uint32_t>(q.kernarg_slots_total, KfdAqlQueue::kLegacyKernargSlots);
    const uint32_t floor_slot = q.template_slot_floor();
    const size_t max_entries = floor_slot ? 64u : 16u;
    const uint64_t clock = ++q.verify_prebaked_clock;
    auto find_idx = [&]() -> size_t {
        for (size_t i = 0; i < cache.size(); ++i)
            if (cache[i].key == cache_key && cache[i].kind == kind) return i;
        return SIZE_MAX;
    };
    auto evict_lru = [&](size_t keep_idx) -> bool {
        size_t best = SIZE_MAX;
        uint64_t best_use = UINT64_MAX;
        for (size_t i = 0; i < cache.size(); ++i) {
            if (i == keep_idx || !cache[i].state.valid) continue;
            if (cache[i].last_use < best_use) { best_use = cache[i].last_use; best = i; }
        }
        if (best == SIZE_MAX) return false;
        cache.erase(cache.begin() + static_cast<std::ptrdiff_t>(best));
        return true;
    };
    for (;;) {
        const size_t idx = find_idx();
        if (idx != SIZE_MAX && cache[idx].state.valid && cache[idx].state.spec.size() == n) {
            cache[idx].last_use = clock;
            return submit_prebaked_impl(gpu_idx, launches, why, publish, cache[idx].state,
                                        /*strict_verify_fences=*/strict, /*raw_fast_fences=*/!strict,
                                        /*require_env=*/false, /*reserve_high_slots=*/true, reused,
                                        cache[idx].state.base_slot, proposal_agent, certified, window);
        }
        if (idx != SIZE_MAX) cache.erase(cache.begin() + static_cast<std::ptrdiff_t>(idx));
        if (n > kKernargSlots - floor_slot) {
            if (why) *why = "verify pre-baked exceeds kernarg slots";
            return PrebakedStatus::Fallback;
        }
        // Pack independent chunk caches downward from the top of the template region without overlap.
        uint32_t cand = kKernargSlots - static_cast<uint32_t>(n);
        bool placed = false;
        for (int guard = 0; guard < 256; ++guard) {
            const KfdAqlQueue::VerifyPrebakedEntry* ov = nullptr;
            for (const auto& e : cache) {
                if (!e.state.valid) continue;
                const uint32_t b = e.state.base_slot;
                const uint32_t sz = static_cast<uint32_t>(e.state.spec.size());
                if (b < cand + n && cand < b + sz) {
                    if (!ov || b < ov->state.base_slot) ov = &e;
                }
            }
            if (!ov) { placed = true; break; }
            const uint32_t ob = ov->state.base_slot;
            if (ob < floor_slot + n) {
                if (!evict_lru(SIZE_MAX)) break;
                cand = kKernargSlots - static_cast<uint32_t>(n);
                continue;
            }
            cand = ob - static_cast<uint32_t>(n);
        }
        if (!placed) {
            if (why) *why = "verify pre-baked chunk cache has no free high kernarg slots";
            return PrebakedStatus::Fallback;
        }
        if (cache.size() >= max_entries) {
            // Drop the oldest invalid entry first, otherwise the LRU valid entry.
            size_t victim = SIZE_MAX;
            uint64_t oldest = UINT64_MAX;
            for (size_t i = 0; i < cache.size(); ++i)
                if (!cache[i].state.valid && cache[i].last_use < oldest) {
                    oldest = cache[i].last_use; victim = i;
                }
            if (victim == SIZE_MAX) {
                for (size_t i = 0; i < cache.size(); ++i)
                    if (cache[i].last_use < oldest) { oldest = cache[i].last_use; victim = i; }
            }
            if (victim != SIZE_MAX) cache.erase(cache.begin() + static_cast<std::ptrdiff_t>(victim));
        }
        KfdAqlQueue::VerifyPrebakedEntry entry;
        entry.key = cache_key;
        entry.verify = strict;
        entry.kind = kind;
        entry.last_use = clock;
        entry.state.valid = false;
        entry.state.base_slot = cand;
        cache.push_back(std::move(entry));
        const size_t new_idx = cache.size() - 1u;
        const auto st = submit_prebaked_impl(gpu_idx, launches, why, publish, cache[new_idx].state,
                                             /*strict_verify_fences=*/strict, /*raw_fast_fences=*/!strict,
                                             /*require_env=*/false, /*reserve_high_slots=*/true, reused, cand,
                                             proposal_agent, certified, window);
        if (st == PrebakedStatus::Fallback || st == PrebakedStatus::Error) {
            cache.pop_back();
            return st;
        }
        cache[new_idx].state.valid = true;
        cache[new_idx].last_use = clock;
        return st;
    }
}

bool Device::publish_prebaked(size_t gpu_idx) {
    if (teardown_pending_ || process_poisoned() || gpu_idx >= active_compute_ranks_ || gpu_idx >= queues_.size())
        return false;
    auto& q = queues_[gpu_idx];
    if (!aql_publish_packets(q)) return false;
    q.kernarg_fence_end = q.next_write_idx;
    return true;
}

void Device::invalidate_prebaked(size_t gpu_idx) {
    if (gpu_idx < queues_.size()) {
        queues_[gpu_idx].prebaked.valid = false;
        for (auto& e : queues_[gpu_idx].verify_prebaked_chunks) e.state.valid = false;
    }
}

bool Device::submit_group(const uint32_t* ranks, size_t n, size_t count,
                          const std::function<bool(size_t)>& stage, bool prebaked) {
    if (!n || n > kMaxGpus || !count || count > 2048 || teardown_pending_ || process_poisoned()) return false;
    // Single queue owner. Copies have already drained. Reserve the entire window,
    // including the completion barrier and wait_space slack, so neither the ring
    // guard nor enqueue_kernel can force a doorbell during prepare.
    for (size_t i = 0; i < n; ++i) {
        if (ranks[i] >= queues_.size() || ranks[i] >= active_compute_ranks_) return false;
        for (size_t j = 0; j < i; ++j) if (ranks[i] == ranks[j]) return false;
        auto& q = queues_[ranks[i]];
        if (!q.queue_active || !q.read_ptr || !q.write_ptr || !q.doorbell || !q.completion_sig ||
            __atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE) || q.staged_packets || q.kernarg_slot ||
            q.ring_guard.pending || count > q.ring_guard.limit || q.ring_packets <= count + 2 ||
            __atomic_load_n(q.write_ptr, __ATOMIC_ACQUIRE) != q.next_write_idx ||
            q.next_write_idx - __atomic_load_n(q.read_ptr, __ATOMIC_ACQUIRE) >= q.ring_packets - count - 2)
            return false;
        if (q.deferred_hdr.size() != q.ring_packets) q.deferred_hdr.assign(q.ring_packets, 0);
    }
    uint64_t saved_fence[kMaxGpus];
    for (size_t i = 0; i < n; ++i) {
        auto& q = queues_[ranks[i]];
        saved_fence[i] = q.kernarg_fence_end;
        q.deferred_begin = q.next_write_idx;
        preparing_group_queue = &q;
        preparing_group_limit = count;
        bool prepared = false;
        try {
            prepared = stage(i) && q.staged_packets == count &&
                       (prebaked ? __atomic_load_n(&q.completion_sig->value, __ATOMIC_ACQUIRE) == 1
                                 : prepare_batch(ranks[i]));
        } catch (...) {
            // Allocation failures in the packet builder must roll back prior ranks too.
            prepared = false;
        }
        preparing_group_queue = nullptr;
        preparing_group_limit = 0;
        if (prepared) continue;
        // No doorbell was written. Invalidate the unpublished dispatches and
        // barriers before permitting a subsequent token to reuse their slots.
        for (size_t j = 0; j <= i; ++j) {
            auto& p = queues_[ranks[j]];
            const auto start = __atomic_load_n(p.write_ptr, __ATOMIC_ACQUIRE);
            while (p.next_write_idx != start) {
                const auto slot = --p.next_write_idx % p.ring_packets;
                auto* packets = reinterpret_cast<AqlDispatchPacket*>(p.ring_buf.host_ptr);
                aql_publish_header(&packets[slot].header, kPacketTypeInvalid);
                if (slot < p.deferred_hdr.size()) p.deferred_hdr[slot] = 0;
            }
            std::fill(p.raw_slot_ids.begin(), p.raw_slot_ids.end(), 0);
            p.kernarg_fence_end = saved_fence[j];
            p.kernarg_slot = p.staged_packets = 0;
            p.ring_guard.reset_on_publish();
            __atomic_store_n(&p.completion_sig->value, 0LL, __ATOMIC_RELEASE);
        }
        return false;
    }
    // aql_publish_packets only rejects null write_ptr/doorbell, checked above. It releases every parked header
    // and performs the VRAM flush (if any) before write_ptr/doorbell.
    // No fallible work or signal/drain check between peer doorbells.
    for (size_t i = 0; i < n; ++i) {
        auto& q = queues_[ranks[i]];
        (void)aql_publish_packets(q);
        q.kernarg_fence_end = q.next_write_idx;
    }
    return true;
}

bool Device::submit_batch(size_t gpu_idx) {
    if (!prepare_batch(gpu_idx)) return false;
    auto& q = queues_[gpu_idx];
    if (!aql_publish_packets(q)) return false;
    q.kernarg_fence_end = q.next_write_idx;
    return true;
}

bool Device::prepare_batch(size_t gpu_idx) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    if (process_poisoned()) return false;
    if (Device::drain_requested()) {
        // Exit only at a step boundary: with TP=2 a rank-0 batch already in flight spins on peer flags that only
        // rank 1's batch writes, so exiting mid-step would leave waves resident. Defer until every queue is idle.
        // Unlike teardown, a busy peer here must be allowed to finish the current step.
        if (queues_idle_preflight(false)) {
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
    if (q.ring_vram) aql_publish_header(&raw16[0], kPacketTypeInvalid);
    raw16[1] = 0; raw16[2] = 0; raw16[3] = 0;
    for (int i = 1; i < 7; ++i) raw[i] = 0;
    raw[7] = q.rw_ptr_buf.va + 0x200;
    if (q.ring_vram) {
        q.ring_dirty = true;
        q.ring_probe = reinterpret_cast<volatile const uint8_t*>(raw16) + 2;
    }

    const uint16_t hdr = make_aql_header(kPacketTypeBarrierAnd, true, kFenceScopeSystem, kFenceScopeSystem);
    if ((q.ring_vram || preparing_group_queue == &q) && q.deferred_hdr.size() == q.ring_packets)
        q.deferred_hdr[slot] = hdr;
    else aql_publish_header(&raw16[0], hdr);
    return true;
}

void Device::ring_doorbell(size_t gpu_idx) {
    if (teardown_pending_) return;   // half-shut Device: no new work until shutdown() completes
    if (process_poisoned() || gpu_idx >= active_compute_ranks_) return;
    auto& q = queues_[gpu_idx];
    (void)aql_publish_packets(q);
}

bool Device::dispatch_async(size_t gpu_idx, const LoadedKernel& kernel,
                             uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                             uint32_t block_x, uint32_t block_y, uint32_t block_z,
                             const void* kernargs, size_t kernarg_bytes,
                             uint32_t dynamic_lds_bytes) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    if (!enqueue_kernel(gpu_idx, kernel, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                        kernargs, kernarg_bytes, true, dynamic_lds_bytes)) return false;
    return submit_batch(gpu_idx);
}

bool Device::wait_group_rank(size_t gpu_idx) {
    return wait_idle_impl(gpu_idx, kWaitTimeoutUs, "group", true);
}

bool Device::wait_idle(size_t gpu_idx, uint64_t timeout_us) {
    return wait_idle_impl(gpu_idx, timeout_us, "completion", false);
}

bool Device::wait_idle_impl(size_t gpu_idx, uint64_t timeout_us, const char* phase, bool group) {
    auto failed = [&] {
        report_queue_failure(*this, active_compute_ranks_, gpu_idx, phase, [&] {
            if (gpu_idx < queues_.size())
                quarantine(group ? "AQL group" : "AQL", gpu_idx, queues_[gpu_idx].queue_id, EBUSY);
        });
        return false;
    };
    if (!open_ || gpu_idx >= queues_.size() || queues_[gpu_idx].activation_failed) return failed();
    auto& q = queues_[gpu_idx];
    if (!q.queue_active) return true;
    if (!q.read_ptr || !q.write_ptr || !aql_wait_completion(q, timeout_us)) return failed();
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

bool Device::wait_chunk_complete(size_t gpu_idx, uint64_t timeout_us, const char* phase) {
    if (!wait_idle_impl(gpu_idx, timeout_us, phase, false)) return false;
    auto& q = queues_[gpu_idx];
    if (!q.queue_active) return true;
    // Completion retired the batch barrier; now prove the CP fetched every packet of this chunk before the next
    // chunk writes its first slot. aql_guard_flush_and_drain publishes a no-op after submit_batch (wptr == next)
    // and bounds the wait on read_ptr reaching next_write_idx.
    return aql_guard_flush_and_drain(q, gpu_idx, timeout_us, phase);
}

bool Device::dispatch_sync(size_t gpu_idx, const LoadedKernel& kernel,
                            uint32_t grid_x, uint32_t grid_y, uint32_t grid_z,
                            uint32_t block_x, uint32_t block_y, uint32_t block_z,
                            const void* kernargs, size_t kernarg_bytes,
                            uint32_t dynamic_lds_bytes) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    if (!dispatch_async(gpu_idx, kernel, grid_x, grid_y, grid_z, block_x, block_y, block_z,
                        kernargs, kernarg_bytes, dynamic_lds_bytes)) return false;
    return wait_idle(gpu_idx);
}

bool Device::upload_to_vram(size_t gpu_idx, uint64_t dst_vram_va, const void* src, size_t bytes) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    if (const auto g = preflight_guards::check_kfd_va(dst_vram_va, bytes, "upload_to_vram"); !g.ok) {
        std::fprintf(stderr, "[vegajet::kfd] %s\n", g.why.c_str());
        return false;
    }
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

bool Device::upload_ranges_to_vram(size_t gpu_idx, const HostUploadRange* ranges, size_t n) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    if (!ranges && n) return false;
    if (n == 0) return true;
    if (n == 1) return upload_to_vram(gpu_idx, ranges[0].dst_va, ranges[0].src, ranges[0].bytes);
    const auto* k = get_kernel(gpu_idx, "kfd_memcpy_u32");
    if (!k || gpu_idx >= num_gpus()) return false;
    const size_t ng = std::max<size_t>(num_gpus(), 1);
    const size_t per_gpu = (host_pinned_arena_.size / ng) & ~4095ULL;
    const size_t chunk_cap = std::min<size_t>(per_gpu, 4ULL * 1024ULL * 1024ULL);
    if (chunk_cap == 0) return false;
    size_t total = 0;
    bool fits = true;
    for (size_t i = 0; i < n; ++i) {
        const auto& r = ranges[i];
        if (!r.bytes) continue;
        if (!r.src || !preflight_guards::check_kfd_va(r.dst_va, r.bytes, "upload_ranges_to_vram").ok) {
            std::fprintf(stderr, "[vegajet::kfd] upload_ranges_to_vram: invalid range %zu\n", i);
            return false;
        }
        const size_t step = (r.bytes + 15u) & ~size_t(15u);
        if (step > chunk_cap - total) { fits = false; break; }
        total += step;
    }
    if (!fits) {
        for (size_t i = 0; i < n; ++i)
            if (ranges[i].bytes && !upload_to_vram(gpu_idx, ranges[i].dst_va, ranges[i].src, ranges[i].bytes))
                return false;
        return true;
    }
    const size_t base_off = gpu_idx * per_gpu;
    auto* hp = reinterpret_cast<uint8_t*>(host_pinned_arena_.host_ptr) + base_off;
    const uint64_t hva = host_pinned_arena_.va + base_off;
    size_t off = 0;
    bool any = false, failed = false;
    for (size_t i = 0; i < n && !failed; ++i) {
        const auto& r = ranges[i];
        if (!r.bytes) continue;
        std::memcpy(hp + off, r.src, r.bytes);
        struct { uint64_t dst, src, n_u32; } ka{r.dst_va, hva + off, (r.bytes + 3u) / 4u};
        const uint32_t grid = static_cast<uint32_t>(((ka.n_u32 + 255u) / 256u) * 256u);
        if (!enqueue_kernel(gpu_idx, *k, grid, 1, 1, 256, 1, 1, &ka, sizeof(ka), /*barrier=*/false))
            failed = true;
        off += (r.bytes + 15u) & ~size_t(15u);
        any = true;
    }
    bool ok = !failed;
    if (any) {
        if (!submit_batch(gpu_idx)) ok = false;
        if (!wait_idle(gpu_idx)) ok = false;
    }
    return ok;
}

bool Device::download_from_vram(size_t gpu_idx, void* dst, uint64_t src_vram_va, size_t bytes) {
    if (teardown_pending_) return teardown_refusal(nullptr);
    if (const auto g = preflight_guards::check_kfd_va(src_vram_va, bytes, "download_from_vram"); !g.ok) {
        std::fprintf(stderr, "[vegajet::kfd] %s\n", g.why.c_str());
        return false;
    }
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
                         void* dst_host, std::string* err, uint64_t timeout_us) {
    if (teardown_pending_) return teardown_refusal(err);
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
            if (static_cast<uint64_t>(us) >= timeout_us) {
                std::fprintf(stderr, "VJSDMA: GPU %zu SDMA fence timeout after %llu us (wptr %llu rptr %llu); quarantining the queue\n",
                             gpu_idx, static_cast<unsigned long long>(timeout_us),
                             static_cast<unsigned long long>(cursor), static_cast<unsigned long long>(*q.read_ptr));
                // The engine is not idle, so DESTROY and recreate are both unsafe: quarantine, do not reset in-process.
                if (gpu_idx < sdma_errors_.size()) sdma_errors_[gpu_idx] = "SDMA fence timeout; queue quarantined";
                quarantine("SDMA", gpu_idx, q.queue_id, ETIMEDOUT);
                return fail("SDMA fence timeout after " + std::to_string(timeout_us) + " us (queue quarantined)");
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
    return sdma_copy_timed(gpu_idx, dst_va, src_va, bytes, err, kSdmaTimeoutUs);
}

bool Device::sdma_warmup_word(size_t gpu_idx, uint64_t dst_va, uint64_t src_va) {
    if (!dst_va || !src_va || ((dst_va | src_va) & 3)) return false;
    return sdma_copy_timed(gpu_idx, dst_va, src_va, 4, nullptr, 10000000ULL);
}

bool Device::sdma_copy_timed(size_t gpu_idx, uint64_t dst_va, uint64_t src_va, uint64_t bytes,
                             std::string* err, uint64_t timeout_us) {
    if (teardown_pending_) return teardown_refusal(err);
    if (process_poisoned()) {
        if (err) *err = "KFD runtime is poisoned: a queue DESTROY failed earlier in this process; restart the process";
        return false;
    }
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
        if (!sdma_squash(gpu_idx, dst_va + done, src_va + done, n, nullptr, nullptr, err, timeout_us)) return false;
        done += n;
    }
    return true;
}

bool Device::sdma_upload(size_t gpu_idx, uint64_t dst_va, const void* src, uint64_t bytes, std::string* err) {
    if (teardown_pending_) return teardown_refusal(err);
    if (const auto g = preflight_guards::check_kfd_va(dst_va, bytes, "sdma_upload"); !g.ok) {
        if (err) *err = g.why;
        return false;
    }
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
    if (teardown_pending_) return teardown_refusal(err);
    if (const auto g = preflight_guards::check_kfd_va(src_va, bytes, "sdma_download"); !g.ok) {
        if (err) *err = g.why;
        return false;
    }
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
