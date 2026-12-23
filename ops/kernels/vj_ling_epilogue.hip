// SPDX-License-Identifier: AGPL-3.0-only
// Fused straight-line epilogue kernels for gfx906 (MI50) decode: shape-generic, 0 flat ops, 0 scratch.
//
//   vj_epilogue_swiglu_q8    fuses SwiGLU(gate, up)  [ + SiluClampPost ] -> Q8_1   (blk.0/blk.1 dense FFN,
//                                                                                  40x shared-expert SwiGLU)
//   vj_epilogue_mla_gate_q8  fuses PW-22  O * sigmoid(gt) -> Q8_1                  (7 MLA blocks)
//
// Both entry points replace the bytecode pair  ActMulF32  +  QuantizeF32  that the Pass-4c / Pass-Ling-2
// X-Ray shows as 1.59 ms ActMul + 0.97 ms Norm/Q inside `vj_universal_vm`, plus the MLA gate multiply that
// rides inside `vj_vm_mla_block` (7x). They are shape-generic: any rows x cols (cols rounded up to 32 with
// zero padding in the tail block, exactly like quantize_f32), any gate broadcast mode for the MLA fold.
//
// Q8_1 convention (identical to vj_universal_vm.hip quantize_f32 / quant_block, non-sub4 path):
//   per 32-element block:  scale = max|v| / 127 ;  q = clamp(rint(v / scale), -127, 127)
//   q is int8 row-major [rows][cols], sc is fp32 [rows][cols/32].
//
// Layout: 256 threads/work-group = 8 subgroups of 32 lanes; one subgroup owns one (row, block-of-32) tile,
// one warp-shuffle reduction for the block max, no LDS, no scratch, no flat_ops. Target <= 40 VGPR (6 waves).
#if !defined(VJ_CPU_EMU)
#include <hip/hip_runtime.h>
#define VJ_EP_DEV __device__ __forceinline__
#define VJ_EP_KERNEL extern "C" __global__
#else
#include <cmath>
#include <cstdint>
#define VJ_EP_DEV static inline
#define VJ_EP_KERNEL static inline
#endif

#include <stdint.h>

namespace vjep {

enum : uint32_t {
    kFlagGeGlu        = 1u << 0,   // gated GELU instead of SiLU (mirrors VjVmOp ActMul flags)
    kFlagSwigluClamp  = 1u << 1,   // clamp g,u to +-limit before the activation
    kFlagSiluClampPost= 1u << 2,   // min(silu(g), limit) * clamp(u, -limit, limit)   (bailingmoe3)
    kFlagGatePerRow   = 1u << 3,   // MLA fold: gt is [rows] (index row) instead of [rows][cols]
};

struct SwiGluArgs {
    const float* gate;    //   0  [rows][cols]
    const float* up;      //   8  [rows][cols]
    int8_t*      q;       //  16  [rows][cols]   Q8_1 payload
    float*       sc;      //  24  [rows][cols/32] Q8_1 block scales
    uint32_t     rows;    //  32
    uint32_t     cols;    //  36  (multiple of 32)
    uint32_t     flags;   //  40
    float        limit;   //  44  SiluClampPost / SwigluClamp limit (0 = off)
};                        //  48
static_assert(sizeof(SwiGluArgs) % 8 == 0, "SwiGluArgs ABI");

struct MlaGateArgs {
    const float* o;       //   0  [rows][cols]  PW-22 output
    const float* gt;      //   8  [rows][cols] or [rows] (kFlagGatePerRow)
    int8_t*      q;       //  16  [rows][cols]
    float*       sc;      //  24  [rows][cols/32]
    uint32_t     rows;    //  32
    uint32_t     cols;    //  36  (multiple of 32)
    uint32_t     flags;   //  40  (kFlagGatePerRow)
    uint32_t     pad;     //  44
};                        //  48
static_assert(sizeof(MlaGateArgs) % 8 == 0, "MlaGateArgs ABI");

constexpr uint32_t kThreads = 256u;
constexpr uint32_t kSubs    = 8u;   // 32-lane subgroups per work-group

// ---------------------------------------------------------------- scalar math (shared CPU/GPU) -----------
VJ_EP_DEV float ep_expf(float x) {
#if defined(VJ_CPU_EMU)
    return expf(x);
#else
    return __expf(x);
#endif
}

VJ_EP_DEV float ep_sigmoid(float g) { return 1.0f / (1.0f + ep_expf(-g)); }

// SwiGLU(gate, up) exactly as vj_universal_vm.hip act_mul_q8 computes `v` before quant_block.
VJ_EP_DEV float ep_swiglu(float g, float u, uint32_t flags, float L) {
    if (flags & kFlagSwigluClamp) { g = fminf(g, L); u = fmaxf(-L, fminf(u, L)); }
    float act = (flags & kFlagGeGlu)
        ? 0.5f * g * (1.0f + tanhf(0.7978845608f * (g + 0.044715f * g * g * g)))
        : g / (1.0f + ep_expf(-g));
    if (flags & kFlagSiluClampPost) {
        act = fminf(act, L);
        u   = fmaxf(-L, fminf(u, L));
    }
    return act * u;
}

// Canonical Q8_1 block quantisation (quantize_f32 non-sub4 path).
VJ_EP_DEV void ep_quant_block_scalar(float v, float mx, int8_t* qslot, float* scslot) {
    const float scale   = mx / 127.0f;
    const float inverse = mx > 0.0f ? 127.0f / mx : 0.0f;
    const float scaled  = (inverse == inverse && inverse < 3.4e38f) ? v * inverse : (v / mx) * 127.0f;
    int32_t qi = (int32_t)rintf(scaled);
    qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
    if (qslot) *qslot = (int8_t)qi;
    if (scslot) *scslot = scale;
}

// ---------------------------------------------------------------- warp max (no LDS, no flat) -------------
#if !defined(VJ_CPU_EMU)
VJ_EP_DEV float ep_max32(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffull, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffull, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffull, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffull, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffffffffffull, v, 1));
    return v;
}
#endif

// ---------------------------------------------------------------- 1. SwiGLU -> Q8_1 ---------------------
VJ_EP_KERNEL void vj_epilogue_swiglu_q8(const SwiGluArgs a) {
#if !defined(VJ_CPU_EMU)
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub_id = tid >> 5, lane = tid & 31u;
    const uint32_t cols = a.cols, nb = cols >> 5;
    const uint32_t nblk = a.rows * nb;

    for (uint32_t b = wg * kSubs + sub_id; b < nblk; b += nwg * kSubs) {
        const uint32_t row = b / nb, blk = b - row * nb;
        const uint32_t i = row * cols + blk * 32u + lane;
        const float v = (blk * 32u + lane < cols)
            ? ep_swiglu(a.gate[i], a.up[i], a.flags, a.limit)
            : 0.0f;
        const float mx = ep_max32(fabsf(v));
        ep_quant_block_scalar(v, mx, a.q + i, a.sc + b);
    }
#endif
}

// ---------------------------------------------------------------- 2. MLA gate fold -> Q8_1 --------------
VJ_EP_KERNEL void vj_epilogue_mla_gate_q8(const MlaGateArgs a) {
#if !defined(VJ_CPU_EMU)
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, nwg = gridDim.x;
    const uint32_t sub_id = tid >> 5, lane = tid & 31u;
    const uint32_t cols = a.cols, nb = cols >> 5;
    const uint32_t nblk = a.rows * nb;

    for (uint32_t b = wg * kSubs + sub_id; b < nblk; b += nwg * kSubs) {
        const uint32_t row = b / nb, blk = b - row * nb;
        const uint32_t c = blk * 32u + lane;
        const uint32_t i = row * cols + c;
        float v = 0.0f;
        if (c < cols) {
            const float g = (a.flags & kFlagGatePerRow) ? a.gt[row] : a.gt[i];
            v = a.o[i] * ep_sigmoid(g);
        }
        const float mx = ep_max32(fabsf(v));
        ep_quant_block_scalar(v, mx, a.q + i, a.sc + b);
    }
#endif
}

// ---------------------------------------------------------------- CPU emulation of the two grids --------
#if defined(VJ_CPU_EMU)
// Mirrors the device grid exactly: 32-lane subgroup, block max over the subgroup, same quantiser.
inline void vj_epilogue_swiglu_q8_cpu(const SwiGluArgs& a, uint32_t nwg = 1u) {
    const uint32_t cols = a.cols, nb = cols >> 5, nblk = a.rows * nb;
    for (uint32_t b = 0; b < nblk; ++b) {
        const uint32_t row = b / nb, blk = b - row * nb;
        const uint32_t i = row * cols + blk * 32u;
        float mx = 0.0f;
        for (uint32_t l = 0; l < 32u; ++l) mx = fmaxf(mx, fabsf(ep_swiglu(a.gate[i + l], a.up[i + l], a.flags, a.limit)));
        for (uint32_t l = 0; l < 32u; ++l)
            ep_quant_block_scalar(ep_swiglu(a.gate[i + l], a.up[i + l], a.flags, a.limit), mx, a.q + i + l, l ? nullptr : a.sc + b);
    }
    (void)nwg;
}
inline void vj_epilogue_mla_gate_q8_cpu(const MlaGateArgs& a, uint32_t nwg = 1u) {
    const uint32_t cols = a.cols, nb = cols >> 5, nblk = a.rows * nb;
    for (uint32_t b = 0; b < nblk; ++b) {
        const uint32_t row = b / nb, blk = b - row * nb;
        const uint32_t i = row * cols + blk * 32u;
        float mx = 0.0f;
        for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t c = blk * 32u + l;
            const float g = (a.flags & kFlagGatePerRow) ? a.gt[row] : a.gt[row * cols + c];
            mx = fmaxf(mx, fabsf(a.o[row * cols + c] * ep_sigmoid(g)));
        }
        for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t c = blk * 32u + l;
            const float g = (a.flags & kFlagGatePerRow) ? a.gt[row] : a.gt[i + l];
            const float v = a.o[i + l] * ep_sigmoid(g);
            ep_quant_block_scalar(v, mx, a.q + i + l, l ? nullptr : a.sc + b);
        }
    }
    (void)nwg;
}
#endif

}  // namespace vjep

// Grid helpers (host side, used by the dispatch packers in core/vm_ling_dispatch.cpp).
inline uint32_t vj_epilogue_grid(uint32_t rows, uint32_t cols) {
    const uint32_t nblk = rows * (cols >> 5);
    return (nblk + vjep::kSubs - 1u) / vjep::kSubs;
}
