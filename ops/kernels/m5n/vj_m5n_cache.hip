// SPDX-License-Identifier: AGPL-3.0-only
// Copies inside card memory for the prompt cache: checkpoints of the recurrent state and pages of attention rows.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "ops/kernels/m5n/vj_m5n_cache_abi.hpp"

namespace vegajet::m5n {
namespace {

using Words = int __attribute__((ext_vector_type(4)));

__device__ __forceinline__ __amdgpu_buffer_rsrc_t rsrc(uint64_t p) {
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(p), static_cast<short>(0), 0x7fffffff, 0x00027000);
}
__device__ __forceinline__ void move(__amdgpu_buffer_rsrc_t to, __amdgpu_buffer_rsrc_t from, uint32_t at) {
    __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(Words, __builtin_amdgcn_raw_buffer_load_b128(from, at, 0, 0)), to, at, 0, 0);
}

}  // namespace

extern "C" __global__ __launch_bounds__(256) void vj_m5n_state_copy(const StateCopyKA a) {
    const uint32_t at = blockIdx.x * kCacheCopyGroup + threadIdx.x * 16u;
    if (at < a.bytes) move(rsrc(a.dst), rsrc(a.src), at);
}

extern "C" __global__ __launch_bounds__(256) void vj_m5n_page_copy(const PageCopyKA a) {
    const __amdgpu_buffer_rsrc_t table = rsrc(a.table);
    const uint32_t in_chat = __builtin_amdgcn_raw_buffer_load_b32(table, blockIdx.x * 8u, 0, 0);
    const uint32_t in_pool = __builtin_amdgcn_raw_buffer_load_b32(table, blockIdx.x * 8u + 4u, 0, 0);
    const uint64_t chat = a.chat + static_cast<uint64_t>(in_chat) * a.page_bytes;
    const uint64_t pool = a.pool + static_cast<uint64_t>(in_pool) * a.page_bytes;
    const __amdgpu_buffer_rsrc_t to = rsrc(a.save ? pool : chat), from = rsrc(a.save ? chat : pool);
    for (uint32_t at = threadIdx.x * 16u; at < a.page_bytes; at += kCacheCopyGroup) move(to, from, at);
}

}  // namespace vegajet::m5n
