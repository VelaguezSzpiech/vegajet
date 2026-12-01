// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/kfd.h"
#include "core/kfd_device.hpp"
#include "core/gpu_select.hpp"
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <unordered_set>

struct vj_kfd_buffer {
    vegajet::kfd::KfdBuffer storage;
    uint32_t kind = 0;
    std::unordered_set<uint32_t> mapped;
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
};

namespace {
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
    if (c->ready) return VJ_KFD_OK;
    std::string why;
    // Small device-only arena; the engine's existing init defaults are unchanged.
    if (!c->device.init(2.0 / 1024.0, 4, &why)) {
        c->device.shutdown();
        return fail(VJ_KFD_IO_ERROR, why.c_str());
    }
    const auto& actual = c->device.devices();
    bool same = actual.size() == c->topology.size();
    if (same)
        for (size_t i = 0; i < actual.size(); ++i)
            if (actual[i].gpu_id != c->topology[i].gpu_id) same = false;
    if (!same) {
        c->device.shutdown();
        return fail(VJ_KFD_UNAVAILABLE, "topology or GPU selection changed; create a new context");
    }
    c->ready = true;
    return VJ_KFD_OK;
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
        c->buffers.insert(b.get());
        const uint64_t rounded = (bytes + 4095) & ~uint64_t(4095);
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
            c->device.free_buffer(b->storage);
            c->buffers.erase(b.get());
            throw;
        }
        if (!ok) {
            c->device.free_buffer(b->storage);
            c->buffers.erase(b.get());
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
            if (c->device.map_to_gpus(b->storage, {c->topology[index].gpu_id})) return VJ_KFD_OK;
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
        c->device.free_buffer(b->storage);
        c->buffers.erase(b);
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
