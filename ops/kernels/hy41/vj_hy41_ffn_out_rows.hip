// SPDX-License-Identifier: AGPL-3.0-only
// vj_hy41_rows_lane8_k# for ffn_out alone (same arguments, same results, products of lane_block), with two changes:
// all arguments come with one trip to memory instead of three in a row; and at the start and after half of the products every wave touches the 16 lines a row of
// its activations with one vector load, past level 1, that nobody waits for. The activations are read line by line through scalar loads. The part from the shared
// product was written before the experts, whose weights push it out of level 2, and the weights of ffn_out itself (6.7 MB) push out the rest while it runs: each
// line that is gone is a trip to card memory, behind the weights asked for before, in the middle of the products.
#define VJ_HY_PARTS_ONLY
#include "ops/kernels/hy41/vj_hy41_rows.hip"
#ifndef VJ_HY_K
#error "one object per k: -DVJ_HY_K=1..4"
#endif
#ifndef VJ_HY_TOUCH
#define VJ_HY_TOUCH 0x10080u        // bit l: touch(l) of lane_block
#endif
#define CAT2(a, b) a##b
#define CAT(a, b) CAT2(a, b)
namespace {
constexpr uint32_t kOutStep = kLatent + kInterShare, kOutBlocks = 8u;
static_assert(kOutStep == 2048u && kLatent % 256u == 0u);
__device__ __forceinline__ RowsLaneKA out_args(const RowsLaneKA& k) {
#ifdef HY41_EMU
    return k;
#else
    typedef uint32_t S4 __attribute__((ext_vector_type(4)));
    typedef uint32_t S8 __attribute__((ext_vector_type(8)));
    SRegs16 a; S8 b; S4 c;
    asm volatile("s_load_dwordx16 %0, %3, 0x0\n\ts_load_dwordx8 %1, %3, 0x40\n\ts_load_dwordx4 %2, %3, 0x60\n\ts_waitcnt lgkmcnt(0)" : "=&s"(a), "=&s"(b), "=&s"(c) : "s"(__builtin_amdgcn_kernarg_segment_ptr()));
    RowsLaneKA r; auto* o = reinterpret_cast<uint8_t*>(&r);
    __builtin_memcpy(o, &a, 64), __builtin_memcpy(o + 0x40, &b, 32), __builtin_memcpy(o + 0x60, &c, 16);
    return r;
#endif
}
template <uint32_t K> __device__ __forceinline__ void ffn_out_rows(const RowsLaneKA& ka) {
    __shared__ float part[K * kOutBlocks * 64u];
    const RowsLaneKA a = out_args(ka);
    const uint32_t g = q8s::uniform(blockIdx.x), lane = threadIdx.x & 63u, blk = q8s::uniform(threadIdx.x >> 6);
    uint32_t bad = (a.x_step ^ kOutStep) | (a.nseg ^ 1u) | a.fmt[0] | a.mode[0] | uint32_t(g >= a.wg_end[0]);     // one number, one scalar compare: the group leaves together
#ifndef HY41_EMU
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(bad) : "v"(bad));
#endif
    if (bad != 0u) return;
    const uint32_t row = lane >> 4, at = (row < K ? row : 0u) * kOutStep * 4u + (lane & 15u) * 64u;      // a lane of a wave for each line of its block
    uint32_t seen = 0u;
    const auto touch = [&](uint32_t l) {
#ifndef HY41_EMU
        if (!((VJ_HY_TOUCH >> l) & 1u)) return;
        if (l != 16u) asm volatile("" : : "v"(seen));                    // the one before has long arrived; its use keeps the compiler from dropping it
        seen = __scoped_atomic_load_n(reinterpret_cast<G<const uint32_t>>(gp<const uint8_t>(a.x + blk * 1024u) + at), __ATOMIC_RELAXED, __MEMORY_SCOPE_DEVICE);      // past level 1; nobody waits
#endif
    };
    float v[K];
    lane_block<K, kOutStep, kFmtQ8, kOutBlocks, false>(a.w[0] + uint64_t(g * 64u) * dense_unit_bytes(kOutBlocks, kFmtQ8), blk, lane, q8s::cp(a.x + blk * 1024u), v, touch);
#ifndef HY41_EMU
    asm volatile("" : : "v"(seen));
#endif
    UN for (uint32_t r = 0; r < K; ++r) part[(r * kOutBlocks + blk) * 64u + lane] = v[r];
    __syncthreads();
    if (blk >= K) return;                                              // wave r finishes row r
    const float* p = part + blk * kOutBlocks * 64u + lane;
    float s = 0.f;
    UN for (uint32_t b = 0; b < kOutBlocks; ++b) s += p[b * 64u];
    gp<float>(a.y[0])[blk * a.y_step[0] + g * 64u + lane] = s;
}
}  // namespace
extern "C" __global__ __launch_bounds__(512, 1) __attribute__((amdgpu_num_vgpr(64))) void CAT(vj_hy41_rows_lane8t_k, VJ_HY_K)(RowsLaneKA a) { ffn_out_rows<VJ_HY_K>(a); }
