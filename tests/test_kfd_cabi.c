/* SPDX-License-Identifier: AGPL-3.0-only */
/* A real C compiler and linker, with no vegajet_core, ops or ROCm dependency. */
#include "vegajet/kfd.h"
#include <assert.h>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

_Static_assert(sizeof(vj_kfd_status) == 4, "status ABI");
_Static_assert(offsetof(vj_kfd_device_info, struct_size) == 0, "device info prefix");
_Static_assert(offsetof(vj_kfd_buffer_info, struct_size) == 0, "buffer info prefix");
_Static_assert(offsetof(vj_kfd_dispatch, struct_size) == 0, "dispatch prefix");
#if UINTPTR_MAX == UINT64_MAX
_Static_assert(sizeof(vj_kfd_device_info) == 24, "device info v1 size");
_Static_assert(sizeof(vj_kfd_buffer_info) == 32, "buffer info v1 size");
_Static_assert(sizeof(vj_kfd_dispatch) == 56, "dispatch v1 size");
_Static_assert(offsetof(vj_kfd_dispatch, kernarg) == 16, "dispatch pointer offset");
_Static_assert(offsetof(vj_kfd_dispatch, grid) == 28, "dispatch grid offset");
#endif
static void bad(vj_kfd_status rc) {
    assert(rc == VJ_KFD_INVALID_ARGUMENT);
    assert(strlen(vj_kfd_last_error()) > 0);
}
int main(void) {
    vj_kfd_context *ctx = NULL, *other = NULL;
    vj_kfd_buffer *buffer = (vj_kfd_buffer *)(uintptr_t)1;
    vj_kfd_queue *queue = (vj_kfd_queue *)(uintptr_t)1;
    vj_kfd_buffer_info info = {0};
    vj_kfd_dispatch dispatch = {0};
    vj_kfd_device_info devices = {0};
    uint32_t count = 99;
    assert(vj_kfd_abi_version() == VJ_KFD_ABI_VERSION);
    bad(vj_kfd_init(NULL));
    assert(vj_kfd_init(&ctx) == VJ_KFD_OK && ctx);
    assert(vj_kfd_last_error()[0] == '\0');
    assert(vj_kfd_init(&other) == VJ_KFD_OK && other != ctx);
    assert(vj_kfd_devices(ctx, NULL, 0, &count) == VJ_KFD_OK && count == 0);
    bad(vj_kfd_devices(NULL, NULL, 0, &count));
    bad(vj_kfd_devices(ctx, NULL, 1, &count));
    bad(vj_kfd_devices(ctx, &devices, 1, NULL));
    assert(vj_kfd_devices(ctx, &devices, 1, &count) == VJ_KFD_OK && count == 0);
    assert(vj_kfd_alloc(ctx, 0, 4096, VJ_KFD_MEMORY_VRAM, &buffer) == VJ_KFD_UNAVAILABLE);
    assert(buffer == NULL);
    bad(vj_kfd_alloc(ctx, 0, 0, VJ_KFD_MEMORY_VRAM, &buffer));
    bad(vj_kfd_alloc(ctx, 0, UINT64_MAX, VJ_KFD_MEMORY_VRAM, &buffer));
    bad(vj_kfd_alloc(ctx, 0, UINT64_MAX - 4095, VJ_KFD_MEMORY_VRAM, &buffer));
    bad(vj_kfd_alloc(ctx, 0, 4096, 99, &buffer));
    bad(vj_kfd_alloc(ctx, 0, 4096, VJ_KFD_MEMORY_VRAM, NULL));
    assert(vj_kfd_alloc(ctx, 0, 4096, VJ_KFD_MEMORY_HOST_PINNED, &buffer) == VJ_KFD_UNAVAILABLE);
    assert(buffer == NULL);
    bad(vj_kfd_map(ctx, buffer, 0));
    bad(vj_kfd_free(ctx, buffer));
    bad(vj_kfd_get_buffer_info(ctx, buffer, &info));
    assert(vj_kfd_queue_create(ctx, 0, &queue) == VJ_KFD_UNAVAILABLE && queue == NULL);
    bad(vj_kfd_queue_create(ctx, 0, NULL));
    bad(vj_kfd_queue_create(NULL, 0, &queue));
    bad(vj_kfd_queue_destroy(ctx, queue));
    assert(vj_kfd_load_code_object(ctx, 0, "nonexistent.hsaco") == VJ_KFD_UNAVAILABLE);
    bad(vj_kfd_load_code_object(ctx, 0, NULL));
    bad(vj_kfd_load_code_object(ctx, 0, ""));
    bad(vj_kfd_launch(ctx, queue, &dispatch));
    bad(vj_kfd_launch(ctx, queue, NULL));
    bad(vj_kfd_wait(ctx, queue, 0));
    bad(vj_kfd_wait(NULL, queue, UINT64_MAX));
    bad(vj_kfd_shutdown(NULL));
    assert(vj_kfd_shutdown(other) == VJ_KFD_OK);
    assert(vj_kfd_shutdown(ctx) == VJ_KFD_OK);
    assert(vj_kfd_last_error()[0] == '\0');
    puts("PASS kfd C ABI: layouts, validation, CPU stub, ownership outputs");
    return 0;
}
