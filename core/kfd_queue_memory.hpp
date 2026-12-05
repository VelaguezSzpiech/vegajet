// SPDX-License-Identifier: AGPL-3.0-only
// Allocation flags for KFD queue memory (AQL / SDMA ring, rptr/wptr/signal page, kernarg ring, SDMA fence page).
// Queue memory is a kernel-owned GTT BO mmapped at a 2 MiB-isolated reserved VA, never anonymous USERPTR memory:
// every CPF page fault seen at process start (no-retry, PTE not valid) hit the former userptr rptr/wptr page of the
// compute queue; with GTT BOs the GPU PTEs never depend on Linux MM / MMU-notifier revalidation.
// VEGAJET_QUEUE_USERPTR=1 restores the legacy path for A/B only. Header-only so CPU tests can check the flags.
#pragma once

#include <linux/kfd_ioctl.h>

#include <cstdint>
#include <cstdlib>

namespace vegajet::kfd {

inline uint32_t queue_bo_flags(uint32_t extra) {
    return KFD_IOC_ALLOC_MEM_FLAGS_GTT | KFD_IOC_ALLOC_MEM_FLAGS_WRITABLE | KFD_IOC_ALLOC_MEM_FLAGS_NO_SUBSTITUTE |
           KFD_IOC_ALLOC_MEM_FLAGS_COHERENT | KFD_IOC_ALLOC_MEM_FLAGS_UNCACHED | extra;
}

inline bool queue_flags_userptr(uint32_t flags) { return (flags & KFD_IOC_ALLOC_MEM_FLAGS_USERPTR) != 0; }

// Reads the environment every call (the Device caches it once per process).
inline bool queue_userptr_requested() {
    const char* e = std::getenv("VEGAJET_QUEUE_USERPTR");
    return e && e[0] == '1';
}

}  // namespace vegajet::kfd
