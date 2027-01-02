// SPDX-License-Identifier: AGPL-3.0-only
// Compile with the same shim/compiler as the planned EQ2 code object.
#include <hip/hip_runtime.h>
extern "C" __global__ void eq2_contract(const unsigned* bits, const unsigned* class_mask, unsigned* out) {
    // All six indices vary. A thread/workgroup alias means collisions or bounds
    // failures rather than looking "green" because we only launched one block.
    const unsigned lane = threadIdx.x + 8u * (threadIdx.y + 4u * threadIdx.z);
    const unsigned group = blockIdx.x + 2u * (blockIdx.y + 3u * blockIdx.z);
    const unsigned i = lane + 64u * group;
    unsigned long long matched;
    asm volatile("v_cmp_class_f16 %0, %1, %2" : "=s"(matched) : "v"(bits[i]), "v"(class_mask[i]));
    out[i] = (group << 16) | (lane << 1) | ((matched >> lane) & 1u);
}
