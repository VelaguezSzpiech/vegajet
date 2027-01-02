// SPDX-License-Identifier: AGPL-3.0-only
// vj_hy41_split_first2 without the shared gate/up product: this card's rows of router and routed_down, summed and sent (same arguments, same bits, same cells).
// A group there goes down its 8 rows one after the other with three waves; at 2.8 MB a launch that chain takes longer than the bytes (5.1 of 8.9 us even with
// infinitely fast memory, simulated). Here VJ_OWN_P parts of three waves share the 8 rows. The shared product runs beside the choice (vj_hy41_split_pick_glu).
#ifndef VJ_OWN_P
#define VJ_OWN_P 2u
#endif
#ifndef VJ_HY_VGPR
#define VJ_HY_VGPR 40
#endif
#include "ops/kernels/hy41/vj_hy41_walk.hiph"
#include "core/hy41_split_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
namespace {
constexpr uint32_t kOwnRows = kSplitBlockRows, kOwnDeep = kOwnRows / VJ_OWN_P;
static_assert(kOwnRows == 8u && kOwnDeep * VJ_OWN_P == kOwnRows);
__device__ __forceinline__ float sum12(const float* q) { float v = 0.f; UN for (uint32_t b = 0; b < 12u; ++b) v += q[b]; return v; }
// Two segments, addresses, tag: one trip to memory.
__device__ __forceinline__ SplitFirstKA own_args(const SplitFirstKA& k) {
#ifdef HY41_EMU
    return k;
#else
    typedef uint32_t S8 __attribute__((ext_vector_type(8)));
    typedef uint32_t S4 __attribute__((ext_vector_type(4)));
    static_assert(offsetof(SplitFirstKA, nseg) == 0xc0 && offsetof(SplitFirstKA, tx) == 0xc8 && sizeof(Q8Seg) == 48u && offsetof(SplitFirstKA, tag) < 0xe0);
    SRegs16 a, b; S8 c; S4 d;
    asm volatile("s_load_dwordx16 %0, %4, 0x0\n\ts_load_dwordx16 %1, %4, 0x40\n\ts_load_dwordx8 %2, %4, 0xc0\n\ts_load_dwordx4 %3, %4, 0x80\n\ts_waitcnt lgkmcnt(0)" : "=&s"(a), "=&s"(b), "=&s"(c), "=&s"(d) : "s"(__builtin_amdgcn_kernarg_segment_ptr()));
    SplitFirstKA r; auto* o = reinterpret_cast<uint8_t*>(&r);
    __builtin_memcpy(o, &a, 64), __builtin_memcpy(o + 0x40, &b, 64), __builtin_memcpy(o + 0x80, &d, 16), __builtin_memcpy(o + 0xc0, &c, sizeof(SplitFirstKA) - 0xc0);
    return r;
#endif
}
__device__ __forceinline__ void own(const SplitFirstKA& ka) {
    const SplitFirstKA a = own_args(ka);
    __shared__ float part[kOwnRows * 12u];
    const uint32_t g = q8s::uniform(blockIdx.x), tid = threadIdx.x, p = q8s::uniform((tid >> 6) * 11u >> 5), e0 = a.s[0].wg_end;    // wave / 3
    const uint32_t e1 = a.s[1].wg_end;
    const bool in1 = g >= e0, glu = g >= e1;
    const auto of = [&](auto x, auto y, auto z) { return glu ? z : in1 ? y : x; };               // from registers, field by field
    const uint64_t w = of(a.s[0].w, a.s[1].w, a.s[2].w), y = of(a.s[0].y, a.s[1].y, a.s[2].y);
    const uint32_t shape = of(a.s[0].shape, a.s[1].shape, a.s[2].shape), fmt = shape >> 24, first = (g - of(0u, e0, e1)) * kOwnRows;   // matrix rows; the product has two a result
    const uint32_t rows = of(a.s[0].rows, a.s[1].rows, a.s[2].rows * 2u);
    uint32_t bad = (a.abi ^ kQ8Abi) | (a.nseg ^ 3u) | ((shape & 0xffffffu) ^ (12u | 1u << 8 | (glu ? uint32_t(kQ8SwiGlu) : 0u) << 16)) | uint32_t(first + kOwnRows > rows) | uint32_t(fmt > 1u);
#ifndef HY41_EMU
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(bad) : "v"(bad));
#endif
    if (bad != 0u) return;
    walk<1u, 12u, 0u>(a.s[0].x, 0u, 0u, w + uint64_t(first + p * kOwnDeep) * dense_unit_bytes(12u, fmt), kOwnDeep, fmt, tid - p * 192u, part + p * kOwnDeep * 12u);
    __syncthreads();
    if (glu) {                                                                 // the first rows of the shared product, the others run beside the choice
        if (tid >= kOwnRows / 2u) return;
        const float v = sum12(part + tid * 24u);
        gp<float>(y)[first / 2u + tid] = v / (1.f + expf1(-v)) * sum12(part + tid * 24u + 12u);
        return;
    }
    if (tid < kOwnRows) gp<float>(y)[first + tid] = sum12(part + tid * 12u);
    if (tid >= kSplitBlockCells) return;                                       // the sending part of vj_hy41_split_first.hip
    const uint32_t i = tid * 3u;
    const U4 cell = make_cell(sum12(part + i * 12u), sum12(part + (i + 1u) * 12u), tid == 2u ? 0.f : sum12(part + (i + 2u) * 12u), a.tag);
    const uint64_t at = uint64_t(((in1 ? a.s[0].rows : 0u) + first) / kSplitBlockRows * kSplitBlockCells + tid) * sizeof(Cell);
    put_cell(a.tx[0] + at, cell);
    put_cell(a.tx[1] + at, cell);
}
}  // namespace
extern "C" __global__ __launch_bounds__(VJ_OWN_P * 192, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR))) void vj_hy41_split_own(SplitFirstKA a) { own(a); }
