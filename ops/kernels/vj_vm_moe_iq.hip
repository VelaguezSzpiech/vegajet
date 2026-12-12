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

// Weights k0..k0+3 of block `blk` (k0 % 4 == 0), each exactly as vmm::iq_weight computes it, sharing one metadata
// decode across the four (same 8-weight group). Defined for IQ2_XXS and IQ2_S; other types keep the per-element loop.
template <uint32_t T>
__device__ __forceinline__ void block_weights4(const vmm::IqBlocks& B, uint64_t blk, uint32_t k0, float* w) {
    namespace iqt = vegajet::ggml_tables;
    if constexpr (T == 16u) {  // IQ2_XXS
        const float d = vmm::half_to_float(B.u16(blk, 0));
        const uint32_t ib = k0 / 32, l = (k0 % 32) / 8, j0 = k0 % 8;
        const uint32_t a1 = B.u32(blk, 2 + 8 * ib + 4);
        const uint32_t gi = B.byte(blk, 2 + 8 * ib + l);
        // Keep the index byte in the converged metadata load group. Otherwise
        // gfx906 can sink it into the even-only load and add a serial VM wait.
        asm volatile("" : : "v"(gi));
        const float db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        const uint8_t signs = iqt::ksigns_iq2xs[(a1 >> (7 * l)) & 127];
        // Full IQ16 chunk: adjacent lanes share blk, ib and l; only j0 differs (0 or 4).
        // The even lane loads both halves; the odd lane starts with zero. After
        // reconvergence, pair-swap [1,0,3,2] supplies the odd lane's high dword.
        const uint64_t grid = j0 == 0u ? iqt::iq2xxs_grid[gi] : 0u;
        const uint32_t peer_hi = __builtin_amdgcn_mov_dpp(grid >> 32, 0xb1, 0xf, 0xf, true);
        const uint32_t half = static_cast<uint32_t>(grid) | peer_hi;
#pragma unroll
        for (uint32_t t = 0; t < 4u; ++t) {
            const uint32_t jj = j0 + t;
            const uint8_t gv = static_cast<uint8_t>(half >> (8 * t));
            w[t] = db * static_cast<float>(gv) * ((signs & iqt::kmask_iq2xs[jj]) ? -1.0f : 1.0f);
        }
    } else if constexpr (T == 22u) {  // IQ2_S
        const float d = vmm::half_to_float(B.u16(blk, 0));
        const uint32_t ib = k0 / 32, l = (k0 % 32) / 8, j0 = k0 % 8;
        const uint8_t sc = B.byte(blk, 74 + ib);
        const float db = d * (0.5f + static_cast<float>(l < 2 ? (sc & 0xf) : (sc >> 4))) * 0.25f;
        const uint8_t qh = B.byte(blk, 66 + ib);
        const uint32_t idx = B.byte(blk, 2 + 4 * ib + l) | ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 0x300u);
        const uint8_t signs = B.byte(blk, 34 + 4 * ib + l);
        const uint64_t grid = iqt::iq2s_grid[idx];
#pragma unroll
        for (uint32_t t = 0; t < 4u; ++t) {
            const uint32_t jj = j0 + t;
            const uint8_t gv = static_cast<uint8_t>(grid >> (8 * jj));
            w[t] = db * static_cast<float>(gv) * ((signs & iqt::kmask_iq2xs[jj]) ? -1.0f : 1.0f);
        }
    } else {
        (void)B; (void)blk; (void)k0; (void)w;  // unused: other types never take the chunked path
    }
}

// One wave per (selected expert, row); lanes stride the columns and decode each weight from the expert's planes.
template <uint32_t T>
__device__ void moe_iq(const VjVmOpDesc* program, uint32_t num_ops, uint32_t* status) {
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    __shared__ float s_strip[kThreads / 64u][256];  // one decoded 256-column chunk per wave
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
        // 256-column chunks: the wave decodes the chunk once (lane l takes weights 4l..4l+3, one shared metadata
        // decode) into its LDS strip, then each lane reads back k = c + lane + 64 i in the original order. Same
        // weight values (block_weights4 repeats iq_weight's expressions), same fmaf sequence, same wave_sum: the
        // output is bit-identical to the per-element loop, which still covers a tail that is not a whole chunk.
        float* strip = s_strip[wave];
        // only the types block_weights4 shares a decode for; the others keep the per-element loop (and registers)
        constexpr bool kChunked = T == 16u || T == 22u;
        const uint32_t whole = (kChunked && E <= 256u && 256u % E == 0u) ? g.cols - g.cols % 256u : 0u;
#pragma unroll 1
        for (uint32_t c = 0; kChunked && c < whole; c += 256u) {
            const uint32_t k0 = c + 4u * lane;
            float w[4];
            block_weights4<T>(B, first + k0 / E, k0 % E, w);
            __builtin_amdgcn_wave_barrier();  // the previous chunk's reads are done before the strip is rewritten
            strip[4u * lane + 0u] = w[0]; strip[4u * lane + 1u] = w[1];
            strip[4u * lane + 2u] = w[2]; strip[4u * lane + 3u] = w[3];
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup");
#pragma unroll
            for (uint32_t i = 0; i < 4u; ++i) acc = fmaf(strip[lane + 64u * i], x[c + lane + 64u * i], acc);
        }
#pragma unroll 1
        for (uint32_t k = whole + lane; k < g.cols; k += 64u) acc = fmaf(vmm::iq_weight(B, T, first + k / E, k % E), x[k], acc);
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