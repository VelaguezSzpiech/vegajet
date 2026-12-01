/* SPDX-License-Identifier: AGPL-3.0-only */
#ifndef VEGAJET_KFD_H
#define VEGAJET_KFD_H
#include <stddef.h>
#include <stdint.h>

#if defined(__GNUC__) || defined(__clang__)
#define VJ_KFD_API __attribute__((visibility("default")))
#else
#define VJ_KFD_API
#endif
#ifdef __cplusplus
#define VJ_KFD_NOEXCEPT noexcept
extern "C" {
#else
#define VJ_KFD_NOEXCEPT
#endif

/* sdk-v1 device ABI. Only these C symbols are public; C++ headers are internal.
 * All calls on a context and its children must be externally serialized.
 * Handles must be live, library-issued pointers, never copied or forged.
 * init/devices read topology only (no device nodes); device work opens lazily.
 * CPU stub: init succeeds, devices returns zero, device work returns UNAVAILABLE.
 * Success clears last_error. Errors never throw; last_error is borrowed TLS text
 * valid until the next status-returning call on this thread.
 * Every descriptor starts with struct_size: set it to sizeof(the descriptor).
 * Larger structs are accepted (unknown trailing bytes ignored/untouched), smaller
 * structs rejected. Enum/error values and layouts below are append-only in v1.
 */
#define VJ_KFD_ABI_VERSION 1u
typedef int32_t vj_kfd_status;
enum {
    VJ_KFD_OK = 0, VJ_KFD_INVALID_ARGUMENT = 1, VJ_KFD_UNAVAILABLE = 2,
    VJ_KFD_OUT_OF_MEMORY = 3, VJ_KFD_IO_ERROR = 4, VJ_KFD_BUSY = 5,
    VJ_KFD_TIMEOUT = 6, VJ_KFD_NOT_FOUND = 7, VJ_KFD_INTERNAL_ERROR = 8
};
enum { VJ_KFD_MEMORY_VRAM = 0, VJ_KFD_MEMORY_HOST_PINNED = 1 };
typedef struct vj_kfd_context vj_kfd_context;
typedef struct vj_kfd_buffer vj_kfd_buffer;
typedef struct vj_kfd_queue vj_kfd_queue;

typedef struct vj_kfd_device_info {
    uint32_t struct_size;
    uint32_t device_index; /* ordinal in this context, NOT a KFD id or rank */
    uint32_t gpu_id;
    uint32_t simd_count;
    uint64_t vram_bytes;
} vj_kfd_device_info;
typedef struct vj_kfd_buffer_info {
    uint32_t struct_size;
    uint32_t memory_kind;
    uint64_t address; /* borrowed GPU VA, valid until free */
    uint64_t bytes; /* accessible size, rounded up to pages */
    void *host_address; /* borrowed for HOST_PINNED only, NULL for VRAM */
} vj_kfd_buffer_info;
typedef struct vj_kfd_dispatch {
    uint32_t struct_size;
    uint32_t reserved; /* must be zero */
    const char *kernel_name; /* borrowed NUL-terminated name, copied during launch */
    const void *kernarg; /* borrowed only during launch; storage it references is
                           borrowed until successful wait, including after timeout */
    uint32_t kernarg_bytes;
    uint32_t grid[3]; /* work items, not work groups */
    uint32_t block[3];
    uint32_t dynamic_lds_bytes;
} vj_kfd_dispatch;

VJ_KFD_API uint32_t vj_kfd_abi_version(void) VJ_KFD_NOEXCEPT;
/* out is cleared on failure; caller owns the returned context. */
VJ_KFD_API vj_kfd_status vj_kfd_init(vj_kfd_context **out) VJ_KFD_NOEXCEPT;
/* Refuses live children (BUSY); context stays valid on failure. */
VJ_KFD_API vj_kfd_status vj_kfd_shutdown(vj_kfd_context *ctx) VJ_KFD_NOEXCEPT;
/* Count-only: infos=NULL, capacity=0. Otherwise capacity >= *count is required;
 * on insufficient capacity count is set and infos is untouched. Each entry must
 * have struct_size set. Enumeration is a fixed snapshot for this context. */
VJ_KFD_API vj_kfd_status vj_kfd_devices(vj_kfd_context *ctx,
    vj_kfd_device_info *infos, uint32_t capacity, uint32_t *count) VJ_KFD_NOEXCEPT;
/* Allocations are owned handles, initially mapped to device_index. */
VJ_KFD_API vj_kfd_status vj_kfd_alloc(vj_kfd_context *ctx, uint32_t device_index,
    uint64_t bytes, uint32_t memory_kind, vj_kfd_buffer **out) VJ_KFD_NOEXCEPT;
/* Add a device mapping, idempotent. No host mapping is created for VRAM. */
VJ_KFD_API vj_kfd_status vj_kfd_map(vj_kfd_context *ctx, vj_kfd_buffer *buffer,
    uint32_t device_index) VJ_KFD_NOEXCEPT;
VJ_KFD_API vj_kfd_status vj_kfd_get_buffer_info(vj_kfd_context *ctx,
    vj_kfd_buffer *buffer, vj_kfd_buffer_info *info) VJ_KFD_NOEXCEPT;
/* map/free refuse outstanding work on ANY queue (BUSY). */
VJ_KFD_API vj_kfd_status vj_kfd_free(vj_kfd_context *ctx, vj_kfd_buffer *buffer) VJ_KFD_NOEXCEPT;
/* One queue lease per device. Destruction requires a successful terminal wait. */
VJ_KFD_API vj_kfd_status vj_kfd_queue_create(vj_kfd_context *ctx,
    uint32_t device_index, vj_kfd_queue **out) VJ_KFD_NOEXCEPT;
VJ_KFD_API vj_kfd_status vj_kfd_queue_destroy(vj_kfd_context *ctx,
    vj_kfd_queue *queue) VJ_KFD_NOEXCEPT;
/* path borrowed during call; module/kernel storage owned by ctx until shutdown.
 * Refuses outstanding work; loader enforces the existing no-spill gate. */
VJ_KFD_API vj_kfd_status vj_kfd_load_code_object(vj_kfd_context *ctx,
    uint32_t device_index, const char *path) VJ_KFD_NOEXCEPT;
/* One in-flight dispatch per queue. No engine ops/IR/plan interface is exported.
 * If barrier submission returns IO_ERROR after staging, storage remains borrowed:
 * retry wait (which retries submission) before releasing buffers or the queue. */
VJ_KFD_API vj_kfd_status vj_kfd_launch(vj_kfd_context *ctx, vj_kfd_queue *queue,
    const vj_kfd_dispatch *dispatch) VJ_KFD_NOEXCEPT;
/* timeout_ns=0 polls. TIMEOUT does NOT cancel or release borrowed storage;
 * repeat wait until OK before freeing buffers/queue. An idle wait returns OK.
 * Runtime wait granularity is microseconds (nonzero values round up). */
VJ_KFD_API vj_kfd_status vj_kfd_wait(vj_kfd_context *ctx, vj_kfd_queue *queue,
    uint64_t timeout_ns) VJ_KFD_NOEXCEPT;
VJ_KFD_API const char *vj_kfd_last_error(void) VJ_KFD_NOEXCEPT;
#ifdef __cplusplus
}
#endif
#endif
