#pragma once
#include "vj_vm_desc.hpp"

namespace vegajet::vm {
// Scalar reference and device loop share the indexing, including the slot-0 HC broadcast.
#if defined(__HIPCC__)
__host__ __device__
#endif
#if defined(__HIP_DEVICE_COMPILE__)
#define VJ_DSP_GLOBAL __attribute__((address_space(1)))
#else
#define VJ_DSP_GLOBAL
#endif
inline void dspark_lookup(const VjVmOpDesc& op, uint32_t first, uint32_t stride) {
    auto table = reinterpret_cast<const float VJ_DSP_GLOBAL*>(op.ptr0);
    const uint32_t seed = *reinterpret_cast<const uint32_t VJ_DSP_GLOBAL*>(op.ptr1);
    auto dst = reinterpret_cast<float VJ_DSP_GLOBAL*>(op.ptr2);
    for (uint32_t i = first; i < op.rows * op.cols; i += stride) {
        const uint32_t id = i / op.cols < op.ptr3 ? seed : uint32_t(op.ptr4);
        dst[i] = id < op.aux0 ? table[uint64_t(id) * op.cols + i % op.cols] : 0.0f;
    }
}
#undef VJ_DSP_GLOBAL
}  // namespace vegajet::vm
