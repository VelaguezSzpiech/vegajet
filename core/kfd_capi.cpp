// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/kfd.h"
#include "core/kfd_device.hpp"
#include "core/gpu_select.hpp"
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <unordered_set>
#include <vector>

struct vj_kfd_buffer {
    vegajet::kfd::KfdBuffer storage;
    uint32_t kind = 0;
    std::unordered_set<uint32_t> mapped;
    uint64_t charge = 0; // page-rounded VRAM bytes held in the process ledger (0 for host memory)
    uint64_t phys = 0;   // physical identity key the charge belongs to
};
struct vj_kfd_queue {
    uint32_t index = 0;
    bool pending = false;
    bool submitted = false;
};
struct vj_kfd_context {
    vegajet::kfd::Device device;
    std::vector<vegajet::kfd::DeviceInfo> topology;
    std::unordered_set<vj_kfd_buffer*> buffers;
    std::unordered_set<vj_kfd_queue*> queues;
    bool ready = false;
    bool closing = false;
    // Process-ledger charges for this context's arena + mailbox, held until teardown is verified.
    bool overhead_held = false;
    std::vector<uint64_t> phys_keys;
    std::vector<uint64_t> overhead;
};

#ifdef VJ_KFD_MOCK_INSPECT_LEASES
// Only the fake device can prove a previously uncertain allocation is safe to release.
vj_kfd_buffer* mock_only_lease(vj_kfd_context* c) {
    return c->buffers.size() == 1 ? *c->buffers.begin() : nullptr;
}
#endif

#ifdef VJ_KFD_MOCK_INSPECT_LEASES
bool mock_only_remaining(vj_kfd_context* c, uint32_t index, uint64_t* out);
bool mock_only_ledger_poisoned();
#endif
namespace {
// ---- Process-wide VRAM ledger, keyed by physical identity (PCI domain:location), never by context/index. ----
// Conservative subset: it accounts for what this C API itself creates (per-context arena + P2P mailbox, 1 GiB
// reserve once per physical device, and vj_kfd_alloc VRAM). Capacity is the topology TOTAL, not free memory;
// other processes, EOP pages and observed peaks are NOT accounted. Any inconsistency poisons the ledger.
constexpr uint64_t kPage = 4096, kArenaAlign = 0x200000, kGiBytes = 1ULL << 30;
constexpr double kArenaGiB = 2.0 / 1024.0; // must stay equal to the Device::init argument in ready()
constexpr uint64_t kReserveBytes = kGiBytes;
constexpr uint64_t kMailboxBytes = (16ULL << 20) + (16ULL << 10);
constexpr size_t kMaxMailboxGpus = 4;

struct PhysEntry {
    uint64_t total = 0, remaining = 0;
};
struct Ledger {
    std::mutex mu;
    std::map<uint64_t, PhysEntry> phys;
    bool poisoned = false;
};
Ledger& ledger() {
    static Ledger l;
    return l;
}
uint64_t phys_key(const vegajet::kfd::DeviceInfo& d) {
    return (uint64_t(d.domain) << 32) | d.location_id;
}
uint64_t arena_bytes() {
    const double g = kArenaGiB < 31.0 ? kArenaGiB : 31.0;
    const uint64_t raw = static_cast<uint64_t>(g * 1024.0 * 1024.0 * 1024.0);
    return (raw + kArenaAlign - 1) / kArenaAlign * kArenaAlign;
}
// Empty string = identity certain and unaliased. Location 0, zero capacity, duplicate location/gpu_id/bdf/unique_id
// are all "uncertain" and refused.
std::string identity_problem(const std::vector<vegajet::kfd::DeviceInfo>& t) {
    if (t.empty()) return "no devices";
    for (size_t i = 0; i < t.size(); ++i) {
        if (!t[i].location_id) return "physical identity unknown (PCI location 0)";
        if (!t[i].vram_bytes) return "physical VRAM capacity unknown";
        for (size_t j = 0; j < i; ++j) {
            if (phys_key(t[i]) == phys_key(t[j])) return "physical GPU alias: shared PCI location";
            if (t[i].gpu_id == t[j].gpu_id) return "ambiguous gpu_id shared by distinct locations";
            if (!t[i].bdf.empty() && t[i].bdf == t[j].bdf) return "physical GPU alias: shared PCI address";
            if (t[i].unique_id && t[i].unique_id == t[j].unique_id) return "physical GPU alias: shared unique id";
        }
    }
    return {};
}
bool mailbox_charged(const std::vector<vegajet::kfd::DeviceInfo>& t) {
    if (t.size() < 2 || t.size() > kMaxMailboxGpus) return false;
    for (const auto& d : t)
        if (!d.p2p_links_count) return false;
    return true;
}
// Charge arena + mailbox for every device of a context, all-or-nothing. Registers physical entries on first sight.
std::string ledger_acquire(vj_kfd_context* c);
// Checked per-buffer charge/refund; false = refuse (insufficient, unknown identity, or ledger poisoned).
bool ledger_charge(uint64_t key, uint64_t bytes, bool* insufficient);
void ledger_refund(uint64_t key, uint64_t bytes);
void ledger_refund_overhead(vj_kfd_context* c);

thread_local char error_text[512] = {};
vj_kfd_status fail(vj_kfd_status code, const char* text) noexcept {
    std::snprintf(error_text, sizeof(error_text), "%s", text);
    return code;
}
template <class F> vj_kfd_status boundary(F&& fn) noexcept {
    error_text[0] = '\0';
    try {
        return fn();
    } catch (const std::bad_alloc&) {
        return fail(VJ_KFD_OUT_OF_MEMORY, "host allocation failed");
    } catch (...) {
        return fail(VJ_KFD_INTERNAL_ERROR, "unexpected device runtime exception");
    }
}
bool pending(const vj_kfd_context* c) {
    for (const auto* q : c->queues)
        if (q->pending) return true;
    return false;
}
vj_kfd_status index_ok(vj_kfd_context* c, uint32_t index) {
    if (!c) return fail(VJ_KFD_INVALID_ARGUMENT, "null context");
    if (!vegajet::kfd::Device::compiled_with_gpu())
        return fail(VJ_KFD_UNAVAILABLE, "CPU-only KFD stub: device operations unavailable");
    if (index >= c->topology.size()) return fail(VJ_KFD_INVALID_ARGUMENT, "device index out of range");
    return VJ_KFD_OK;
}
vj_kfd_status ready(vj_kfd_context* c) {
    if (c->closing || vegajet::kfd::Device::process_poisoned())
        return fail(VJ_KFD_IO_ERROR, "KFD context cannot resume after uncertain teardown");
    if (c->ready) return VJ_KFD_OK;
    std::string why;
    // Charge arena + mailbox by physical identity BEFORE the device creates them.
    if (c->overhead_held) return fail(VJ_KFD_IO_ERROR, "context arena charge retained after uncertain teardown");
    if (auto bad = ledger_acquire(c); !bad.empty()) return fail(VJ_KFD_OUT_OF_MEMORY, bad.c_str());
    using Dev = vegajet::kfd::Device;
    const auto before = Dev::release_refusal_count();
    auto abort_ctx = [&](vj_kfd_status code, const char* text) {
        c->device.shutdown();
        // Refund only when teardown is verified; otherwise the charge is retained and the context is dead.
        if (!Dev::process_poisoned() && Dev::teardown_verified(before)) ledger_refund_overhead(c);
        else c->closing = true;
        return fail(code, text);
    };
    // Small device-only arena; the engine's existing init defaults are unchanged.
    if (!c->device.init(kArenaGiB, 4, &why)) return abort_ctx(VJ_KFD_IO_ERROR, why.c_str());
    const auto& actual = c->device.devices();
    bool same = actual.size() == c->topology.size() && mailbox_charged(actual) == mailbox_charged(c->topology);
    for (size_t i = 0; same && i < actual.size(); ++i) {
        const auto& expected = c->topology[i];
        const auto& found = actual[i];
        same = found.gpu_id == expected.gpu_id && phys_key(found) == phys_key(expected) &&
               found.unique_id == expected.unique_id && found.bdf == expected.bdf &&
               found.vram_bytes == expected.vram_bytes;
    }
    if (!same) return abort_ctx(VJ_KFD_UNAVAILABLE, "topology or GPU selection changed; create a new context");
    c->ready = true;
    return VJ_KFD_OK;
}
std::string ledger_acquire(vj_kfd_context* c) {
    const auto& t = c->topology;
    if (auto why = identity_problem(t); !why.empty()) return why;
    std::vector<uint64_t> keys, over;
    const uint64_t mail = mailbox_charged(t) ? kMailboxBytes : 0;
    for (const auto& d : t) {
        keys.push_back(phys_key(d));
        over.push_back(arena_bytes() + mail);
    }
    auto& L = ledger();
    std::lock_guard<std::mutex> g(L.mu);
    if (L.poisoned) return "VRAM ledger poisoned by inconsistent accounting";
    // Pass 1: validate without mutating (capacity must be consistent across contexts sharing a physical device).
    for (size_t i = 0; i < t.size(); ++i) {
        auto it = L.phys.find(keys[i]);
        if (it != L.phys.end()) {
            if (it->second.total != t[i].vram_bytes) return "conflicting capacity for one physical device";
            if (over[i] > it->second.remaining) return "insufficient VRAM for context arena";
        } else if (t[i].vram_bytes <= kReserveBytes || over[i] > t[i].vram_bytes - kReserveBytes)
            return "insufficient VRAM for context arena";
    }
    // Complete all potentially throwing insertions before debiting any card.
    for (size_t i = 0; i < t.size(); ++i)
        L.phys.try_emplace(keys[i], PhysEntry{t[i].vram_bytes, t[i].vram_bytes - kReserveBytes});
    for (size_t i = 0; i < t.size(); ++i) L.phys.at(keys[i]).remaining -= over[i];
    c->phys_keys = std::move(keys);
    c->overhead = std::move(over);
    c->overhead_held = true;
    return {};
}
bool ledger_charge(uint64_t key, uint64_t bytes, bool* insufficient) {
    auto& L = ledger();
    std::lock_guard<std::mutex> g(L.mu);
    *insufficient = false;
    auto it = L.phys.find(key);
    if (L.poisoned || it == L.phys.end()) return false;
    if (bytes > it->second.remaining) return *insufficient = true, false;
    it->second.remaining -= bytes;
    return true;
}
void ledger_refund(uint64_t key, uint64_t bytes) {
    auto& L = ledger();
    std::lock_guard<std::mutex> g(L.mu);
    auto it = L.phys.find(key);
    // Refund beyond what was charged means the books are wrong: poison instead of clamping.
    if (it == L.phys.end() || bytes > it->second.total - it->second.remaining) {
        L.poisoned = true;
        return;
    }
    it->second.remaining += bytes;
}
void ledger_refund_overhead(vj_kfd_context* c) {
    if (!c->overhead_held) return;
    for (size_t i = 0; i < c->phys_keys.size(); ++i) ledger_refund(c->phys_keys[i], c->overhead[i]);
    c->overhead_held = false;
}
bool owns(vj_kfd_context* c, vj_kfd_buffer* b) {
    return c && c->buffers.count(b);
}
bool owns(vj_kfd_context* c, vj_kfd_queue* q) {
    return c && c->queues.count(q);
}
} // namespace

uint32_t vj_kfd_abi_version(void) noexcept {
    return VJ_KFD_ABI_VERSION;
}
const char* vj_kfd_last_error(void) noexcept {
    return error_text;
}
vj_kfd_status vj_kfd_init(vj_kfd_context** out) noexcept {
    if (out) *out = nullptr;
    return boundary([&]() -> vj_kfd_status {
        if (!out) return fail(VJ_KFD_INVALID_ARGUMENT, "null context output");
        auto c = std::make_unique<vj_kfd_context>();
        if (vegajet::kfd::Device::compiled_with_gpu()) {
            c->topology = vegajet::kfd::Device::scan_gfx906_topology();
            std::string why;
            if (!vegajet::gpusel::filter_from_env(c->topology, &why)) return fail(VJ_KFD_INVALID_ARGUMENT, why.c_str());
        }
        *out = c.release();
        return VJ_KFD_OK;
    });
}
vj_kfd_status vj_kfd_shutdown(vj_kfd_context* c) noexcept {
    return boundary([&]() -> vj_kfd_status {
        if (!c) return fail(VJ_KFD_INVALID_ARGUMENT, "null context");
        if (!c->buffers.empty() || !c->queues.empty())
            return fail(VJ_KFD_BUSY, "free buffers and destroy queues first");
        // Check before deleting the wrapper: its destructor cannot return a teardown error.
        using Device = vegajet::kfd::Device;
        c->closing = true;
        if (Device::process_poisoned())
            return fail(VJ_KFD_IO_ERROR, "KFD process quarantined; context retained");
        const auto before = Device::release_refusal_count();
        c->device.shutdown();
        if (!Device::teardown_verified(before))
            return fail(VJ_KFD_IO_ERROR, "KFD teardown unverified; context retained");
        ledger_refund_overhead(c); // verified teardown only
        delete c;
        return VJ_KFD_OK;
    });
}
vj_kfd_status vj_kfd_devices(vj_kfd_context* c, vj_kfd_device_info* infos, uint32_t capacity,
                             uint32_t* count) noexcept {
    return boundary([&]() -> vj_kfd_status {
        if (!c || !count || (!infos && capacity)) return fail(VJ_KFD_INVALID_ARGUMENT, "invalid device list arguments");
        *count = static_cast<uint32_t>(c->topology.size());
        if (!infos && !capacity) return VJ_KFD_OK;
        if (capacity < *count) return fail(VJ_KFD_INVALID_ARGUMENT, "device list capacity too small");
        for (uint32_t i = 0; i < *count; ++i)
            if (infos[i].struct_size < sizeof(*infos))
                return fail(VJ_KFD_INVALID_ARGUMENT, "device info struct_size too small");
        for (uint32_t i = 0; i < *count; ++i) {
            const auto& d = c->topology[i];
            infos[i].device_index = i;
            infos[i].gpu_id = d.gpu_id;
            infos[i].simd_count = d.simd_count;
            infos[i].vram_bytes = d.vram_bytes;
        }
        return VJ_KFD_OK;
    });
}
vj_kfd_status vj_kfd_alloc(vj_kfd_context* c, uint32_t index, uint64_t bytes, uint32_t kind,
                           vj_kfd_buffer** out) noexcept {
    if (out) *out = nullptr;
    return boundary([&]() -> vj_kfd_status {
        // Reject lengths that cannot fit a host object or safe VA/page arithmetic.
        constexpr uint64_t max_bytes = static_cast<uint64_t>(std::numeric_limits<ptrdiff_t>::max()) - 0x200000ULL;
        if (!c || !out || !bytes || bytes > max_bytes ||
            (kind != VJ_KFD_MEMORY_VRAM && kind != VJ_KFD_MEMORY_HOST_PINNED))
            return fail(VJ_KFD_INVALID_ARGUMENT, "invalid allocation arguments");
        auto rc = index_ok(c, index);
        if (rc != VJ_KFD_OK) return rc;
        if ((rc = ready(c)) != VJ_KFD_OK) return rc;
        auto b = std::make_unique<vj_kfd_buffer>();
        b->kind = kind;
        // Preallocate wrapper bookkeeping before acquiring the KFD BO.
        b->mapped.insert(index);
        const uint64_t rounded = (bytes + 4095) & ~uint64_t(4095);
        if (kind == VJ_KFD_MEMORY_VRAM) {
            // Checked, page-rounded charge against the physical device BEFORE any allocator call.
            bool insufficient = false;
            const uint64_t key = phys_key(c->topology[index]);
            if (!ledger_charge(key, rounded, &insufficient))
                return fail(insufficient ? VJ_KFD_OUT_OF_MEMORY : VJ_KFD_UNAVAILABLE,
                            insufficient ? "VRAM request exceeds remaining physical budget"
                                         : "VRAM accounting unavailable; refusing allocation");
            b->charge = rounded;
            b->phys = key;
        }
        try {
            c->buffers.insert(b.get());
        } catch (...) {
            // No allocator has run yet, so this reservation is safe to return.
            if (b->charge) ledger_refund(b->phys, b->charge);
            throw;
        }
        bool ok = false;
        try {
            // USERPTR maps every selected device (the device helper owns on GPU 0).
            if (kind == VJ_KFD_MEMORY_HOST_PINNED) {
                for (uint32_t i = 0; i < c->topology.size(); ++i)
                    b->mapped.insert(i);
                ok = c->device.alloc_userptr_pinned(rounded, b->storage, true);
            } else
                ok = c->device.alloc_vram(index, rounded, 0, b->storage, false);
        } catch (...) {
            if (!c->device.release_buffer(b->storage)) (void) b.release();   // ownership uncertain: keep wrapper, lease, charge
            else {
                c->buffers.erase(b.get());
                if (b->charge) ledger_refund(b->phys, b->charge);
            }
            throw;
        }
        if (!ok) {
            // false = clean failure only when the release is verified; otherwise the wrapper (and its lease in
            // c->buffers, which keeps vj_kfd_shutdown BUSY) is intentionally retained, never freed.
            if (!c->device.release_buffer(b->storage)) {
                (void) b.release();
                return fail(VJ_KFD_IO_ERROR, "KFD buffer allocation failed; buffer ownership uncertain and retained");
            }
            c->buffers.erase(b.get());
            if (b->charge) ledger_refund(b->phys, b->charge);
            return fail(VJ_KFD_IO_ERROR, "KFD buffer allocation failed");
        }
        *out = b.release();
        return VJ_KFD_OK;
    });
}
vj_kfd_status vj_kfd_map(vj_kfd_context* c, vj_kfd_buffer* b, uint32_t index) noexcept {
    return boundary([&]() -> vj_kfd_status {
        if (!owns(c, b)) return fail(VJ_KFD_INVALID_ARGUMENT, "foreign or null buffer");
        auto rc = index_ok(c, index);
        if (rc != VJ_KFD_OK) return rc;
        if (pending(c)) return fail(VJ_KFD_BUSY, "outstanding queue work");
        if (b->mapped.count(index)) return VJ_KFD_OK;
        b->mapped.insert(index);
        try {
            if (c->device.map_to_gpu(b->storage, c->topology[index].gpu_id)) return VJ_KFD_OK;
        } catch (...) {
            b->mapped.erase(index);
            throw;
        }
        b->mapped.erase(index);
        return fail(VJ_KFD_IO_ERROR, "KFD buffer mapping failed");
    });
}
vj_kfd_status vj_kfd_get_buffer_info(vj_kfd_context* c, vj_kfd_buffer* b, vj_kfd_buffer_info* info) noexcept {
    return boundary([&]() -> vj_kfd_status {
        if (!owns(c, b) || !info || info->struct_size < sizeof(*info))
            return fail(VJ_KFD_INVALID_ARGUMENT, "invalid buffer info arguments");
        info->memory_kind = b->kind;
        info->address = b->storage.va;
        info->bytes = b->storage.size;
        info->host_address = b->kind == VJ_KFD_MEMORY_HOST_PINNED ? b->storage.host_ptr : nullptr;
        return VJ_KFD_OK;
    });
}
vj_kfd_status vj_kfd_free(vj_kfd_context* c, vj_kfd_buffer* b) noexcept {
    return boundary([&]() -> vj_kfd_status {
        if (!owns(c, b)) return fail(VJ_KFD_INVALID_ARGUMENT, "foreign or null buffer");
        if (pending(c)) return fail(VJ_KFD_BUSY, "outstanding queue work");
        if (!c->device.release_buffer(b->storage))
            return fail(VJ_KFD_IO_ERROR, "KFD buffer release refused; ownership uncertain, buffer retained");
        c->buffers.erase(b);
        if (b->charge) ledger_refund(b->phys, b->charge); // only after a verified release
        delete b;
        return VJ_KFD_OK;
    });
}
vj_kfd_status vj_kfd_queue_create(vj_kfd_context* c, uint32_t index, vj_kfd_queue** out) noexcept {
    if (out) *out = nullptr;
    return boundary([&]() -> vj_kfd_status {
        if (!out) return fail(VJ_KFD_INVALID_ARGUMENT, "null queue output");
        auto rc = index_ok(c, index);
        if (rc != VJ_KFD_OK) return rc;
        for (const auto* q : c->queues)
            if (q->index == index) return fail(VJ_KFD_BUSY, "device queue already leased");
        if ((rc = ready(c)) != VJ_KFD_OK) return rc;
        auto q = std::make_unique<vj_kfd_queue>();
        q->index = index;
        c->queues.insert(q.get());
        *out = q.release();
        return VJ_KFD_OK;
    });
}
vj_kfd_status vj_kfd_queue_destroy(vj_kfd_context* c, vj_kfd_queue* q) noexcept {
    return boundary([&]() -> vj_kfd_status {
        if (!owns(c, q)) return fail(VJ_KFD_INVALID_ARGUMENT, "foreign or null queue");
        if (q->pending) return fail(VJ_KFD_BUSY, "wait for queue completion first");
        c->queues.erase(q);
        delete q;
        return VJ_KFD_OK;
    });
}
vj_kfd_status vj_kfd_load_code_object(vj_kfd_context* c, uint32_t index, const char* path) noexcept {
    return boundary([&]() -> vj_kfd_status {
        if (!path || !path[0]) return fail(VJ_KFD_INVALID_ARGUMENT, "empty code object path");
        auto rc = index_ok(c, index);
        if (rc != VJ_KFD_OK) return rc;
        if (pending(c)) return fail(VJ_KFD_BUSY, "outstanding queue work");
        if ((rc = ready(c)) != VJ_KFD_OK) return rc;
        std::string why;
        if (!c->device.load_hsaco(index, path, &why)) return fail(VJ_KFD_IO_ERROR, why.c_str());
        return VJ_KFD_OK;
    });
}
vj_kfd_status vj_kfd_launch(vj_kfd_context* c, vj_kfd_queue* q, const vj_kfd_dispatch* d) noexcept {
    return boundary([&]() -> vj_kfd_status {
        if (!owns(c, q) || !d || d->struct_size < sizeof(*d) || d->reserved || !d->kernel_name || !d->kernel_name[0] ||
            (!d->kernarg && d->kernarg_bytes) || d->kernarg_bytes > 256)
            return fail(VJ_KFD_INVALID_ARGUMENT, "invalid dispatch arguments");
        uint64_t threads = 1;
        for (size_t i = 0; i < 3; ++i) {
            if (!d->grid[i] || !d->block[i] || d->block[i] > 1024)
                return fail(VJ_KFD_INVALID_ARGUMENT, "invalid dispatch dimensions");
            threads *= d->block[i];
        }
        if (threads > 1024) return fail(VJ_KFD_INVALID_ARGUMENT, "workgroup exceeds 1024 threads");
        if (q->pending) return fail(VJ_KFD_BUSY, "queue already has outstanding work");
        const auto* kernel = c->device.get_kernel(q->index, d->kernel_name);
        if (!kernel) return fail(VJ_KFD_NOT_FOUND, "kernel not loaded");
        if ((kernel->max_flat_workgroup_size && threads > kernel->max_flat_workgroup_size) ||
            uint64_t(kernel->group_segment_fixed_size) + d->dynamic_lds_bytes > 65536)
            return fail(VJ_KFD_INVALID_ARGUMENT, "dispatch exceeds kernel resource limits");
        if (!c->device.enqueue_kernel(q->index, *kernel, d->grid[0], d->grid[1], d->grid[2], d->block[0], d->block[1],
                                      d->block[2], d->kernarg, d->kernarg_bytes, true, d->dynamic_lds_bytes))
            return fail(VJ_KFD_IO_ERROR, "KFD enqueue failed");
        q->pending = true; // retain borrowed storage even if the barrier submission fails
        q->submitted = c->device.submit_batch(q->index);
        if (!q->submitted) return fail(VJ_KFD_IO_ERROR, "dispatch staged; retry wait before releasing storage");
        return VJ_KFD_OK;
    });
}
vj_kfd_status vj_kfd_wait(vj_kfd_context* c, vj_kfd_queue* q, uint64_t timeout_ns) noexcept {
    return boundary([&]() -> vj_kfd_status {
        if (!owns(c, q)) return fail(VJ_KFD_INVALID_ARGUMENT, "foreign or null queue");
        if (!q->pending) return VJ_KFD_OK;
        if (!q->submitted) {
            q->submitted = c->device.submit_batch(q->index);
            if (!q->submitted) return fail(VJ_KFD_IO_ERROR, "dispatch still staged; retry wait");
        }
        const uint64_t us = timeout_ns / 1000 + (timeout_ns % 1000 != 0);
        if (!c->device.wait_idle(q->index, us)) return fail(VJ_KFD_TIMEOUT, "queue wait timed out (not cancelled)");
        q->pending = false;
        return VJ_KFD_OK;
    });
}

#ifdef VJ_KFD_MOCK_INSPECT_LEASES
bool mock_only_remaining(vj_kfd_context* c, uint32_t index, uint64_t* out) {
    auto& L = ledger();
    std::lock_guard<std::mutex> g(L.mu);
    if (!c || index >= c->topology.size()) return false;
    auto it = L.phys.find(phys_key(c->topology[index]));
    if (it == L.phys.end()) return false;
    *out = it->second.remaining;
    return true;
}
bool mock_only_ledger_poisoned() { return ledger().poisoned; }
#endif
