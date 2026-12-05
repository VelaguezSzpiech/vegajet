// SPDX-License-Identifier: AGPL-3.0-only
// Expert-indexed GemvIqPacked for routed experts kept lossless at their disk bits (VJ_IQ_PACKED): one kernel per GGML
// type, so each carries exactly one decoder. The super-kernels refuse this shape -- four rebased planes next to six
// decoder instantiations cost 52 B of scratch there (ops/kernels/vj_universal_vm.hip, gemv_iq_packed) -- and the
// engine (core/vm_engine.cpp) launches vj_vm_moe_iq_<type> for each Kernel::MoeIq launch, by the bound tensor's type.
//
// Launch: num_ops == 1, the op is GemvIqPacked with Flag::ExpertIndexed; ptr0 -> IqGemvDesc (planes = expert 0's slab,
// x FP32, y FP32 [k][rows]), ptr1 -> VjExpertIqGemvDesc (ids u32[k] as MoeRouterTopK writes them, the three per-expert
// plane strides, x_stride bytes per selected expert: 0 = shared x for gate / up, rows of the activation for down).
// rows == 0 or cols == 0 (this rank holds no slice) is no work. Any other shape, a type that is not this kernel's, a
// missing stride or an id >= experts sets status bit 0 and writes nothing.
#include <hip/hip_runtime.h>
#include <stdint.h>

#include "vj_vm_desc.hpp"
#include "ops/kernels/vj_vm_math.hpp"

using namespace vegajet::vm;
namespace vmm = vegajet::vmmath;

namespace {

constexpr uint32_t kThreads = 256;

__device__ __forceinline__ float wave_sum(float x) {
    x += __shfl_xor(x, 32, 64); x += __shfl_xor(x, 16, 64);
    x += __shfl_xor(x, 8, 64);  x += __shfl_xor(x, 4, 64);
    x += __shfl_xor(x, 2, 64);  x += __shfl_xor(x, 1, 64);
    return x;
}

__device__ __forceinline__ void refuse(uint32_t* status, uint32_t tid) {
    if (tid == 0 && status) atomicOr(status, 1u);
}

// One wave per (selected expert, row); lanes stride the columns and decode each weight from the expert's planes.
template <uint32_t T>
__device__ void moe_iq(const VjVmOpDesc* program, uint32_t num_ops, uint32_t* status) {
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    if (num_ops != 1) { refuse(status, tid); return; }
    const VjVmOpDesc& op = program[0];
    if (op.opcode != GemvIqPacked || !(op.flags & ExpertIndexed)) { refuse(status, tid); return; }
    const auto& g = *reinterpret_cast<const IqGemvDesc*>(op.ptr0);
    if (g.rows == 0u || g.cols == 0u) return;
    const auto& e = *reinterpret_cast<const VjExpertIqGemvDesc*>(op.ptr1);
    vmm::IqDims D{};
    vmm::iq_dims(T, D);
    const uint32_t E = D.block_elems;
    if (g.type != T || g.cols % E != 0u || e.k == 0u || e.scale_stride == 0u || e.index_stride == 0u ||
        (D.plane_bytes[vmm::kSign] != 0u && e.sign_stride == 0u)) {
        refuse(status, tid);
        return;
    }
    const auto* ids = reinterpret_cast<const uint32_t*>(e.ids);
    for (uint32_t j = 0; j < e.k; ++j)
        if (ids[j] >= e.experts) { refuse(status, tid); return; }
    // the wave index is uniform: as a scalar, the (expert, row) walk and the rebased plane pointers live in SGPRs,
    // which keeps the decoder within the 48-VGPR stream class without a private segment
    const uint32_t lane = tid & 63u, nb = g.cols / E, wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint64_t total = uint64_t(e.k) * g.rows;
    for (uint64_t gr = uint64_t(wg) * 4u + wave; gr < total; gr += uint64_t(nwg) * 4u) {
        const uint32_t j = static_cast<uint32_t>(gr / g.rows), r = static_cast<uint32_t>(gr % g.rows);
        const uint64_t id = ids[j];
        const vmm::IqBlocks B{{reinterpret_cast<const uint8_t*>(g.scale_plane + id * e.scale_stride),
                               reinterpret_cast<const uint8_t*>(g.sign_plane + id * e.sign_stride),
                               reinterpret_cast<const uint8_t*>(g.index_plane + id * e.index_stride)},
                              T, D};
        const auto* x = reinterpret_cast<const float*>(g.x + uint64_t(j) * e.x_stride);
        const uint64_t first = uint64_t(r) * nb;
        float acc = 0.0f;
#pragma unroll 1
        for (uint32_t k = lane; k < g.cols; k += 64u) acc = fmaf(vmm::iq_weight(B, T, first + k / E, k % E), x[k], acc);
        acc = wave_sum(acc);
        if (lane == 0u) reinterpret_cast<float*>(g.y)[uint64_t(j) * g.rows + r] = acc;
    }
}

}  // namespace

// Waves per SIMD: 5 (the 48-VGPR stream class) where the decoder fits; the IQ2_XXS / IQ3_XXS / IQ2_S / IQ4_XS
// decoders spill to scratch at 48 VGPRs, so they run at 4 (64 VGPRs, 0 B scratch) under a ratchet waiver in
// ops/kernels/hsaco_gates.txt until a hand-tuned decoder fits the class.
#define VJ_MOE_IQ_KERNEL(T, WAVES)                                                                                   \
    extern "C" __global__ __launch_bounds__(kThreads, WAVES) void vj_vm_moe_iq_##T(                                  \
        const VjVmOpDesc* __restrict__ program, uint32_t num_ops, uint32_t cache_policy, uint32_t* __restrict__ status) { \
        (void)cache_policy;                                                                                          \
        moe_iq<T##u>(program, num_ops, status);                                                                      \
    }
VJ_MOE_IQ_KERNEL(16, 4)  // IQ2_XXS
VJ_MOE_IQ_KERNEL(18, 4)  // IQ3_XXS
VJ_MOE_IQ_KERNEL(20, 5)  // IQ4_NL
VJ_MOE_IQ_KERNEL(22, 4)  // IQ2_S
VJ_MOE_IQ_KERNEL(23, 4)  // IQ4_XS
VJ_MOE_IQ_KERNEL(42, 5)  // Q2_0
#undef VJ_MOE_IQ_KERNEL