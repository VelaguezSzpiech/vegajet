// SPDX-License-Identifier: AGPL-3.0-only
// k rows in one launch, attention half (core/hy41_rm.hpp): the bodies of vj_hy41_lin.hip, vj_hy41_beside.hip and vj_hy41_q8s_attn.hip, included, not
// copied. Group (row, g) does what group g of the one-row launch of that row does. Compile with -ffp-contract=off.
#define VJ_HY_NO_ENTRY
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "ops/kernels/hy41/vj_hy41_q8s_loop.hiph"
#include "core/hy41_rm.hpp"
struct RmIdx { uint32_t x; };
static __device__ __forceinline__ uint32_t rm_who() { return vegajet::hy41::q8s::uniform(blockIdx.x); }
static __device__ __forceinline__ RmIdx rm_group() { return {blockIdx.y}; }
#define blockIdx rm_group()
#include "ops/kernels/hy41/vj_hy41_lin.hip"
#include "ops/kernels/hy41/vj_hy41_q8s_attn.hip"
#undef blockIdx
namespace {
#ifdef HY41_EMU
#define RM_ARGS(T, a) const T& rm_k = a
#else
#define RM_ARGS(T, a) const auto& rm_k = *reinterpret_cast<const T*>(__builtin_amdgcn_kernarg_segment_ptr())
#endif
struct RmInRow {                                              // where row r of rm_in4 reads and writes
    const RmInKA& k; uint32_t r;
    __device__ __forceinline__ uint64_t x() const { return uint64_t(k.x) * r * 64u; }
    __device__ __forceinline__ uint64_t qd() const { return uint64_t(k.qd) * r * 64u; }
    __device__ __forceinline__ uint64_t y(uint32_t s) const { return uint64_t(k.y[s]) * r * 64u; }
};
struct RmClose {
    uint64_t row, closed;
    uint32_t who, rows;
    static constexpr bool own = false;
    __device__ __forceinline__ bool operator()(uint32_t& pos, uint64_t& rope, uint32_t* word) const {
        const uint32_t base = pos - who, end = kPool - 1u - base % kPool;       // the row that ends a pool, if there is one
        if (end >= rows) return false;
        __atomic_thread_fence(__ATOMIC_RELEASE);
        __syncthreads();
        if (threadIdx.x == 0u) word[0] = __atomic_fetch_add(gp<uint32_t>(closed), 1u, __ATOMIC_RELAXED);
        __syncthreads();
        if (q8s::first_lane(word[0]) != rows - 1u) return false;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        if (threadIdx.x == 0u) *gp<uint32_t>(closed) = 0u;
        __syncthreads();
        rope = rope - who * row + end * row;
        pos = base + end;
        return true;
    }
};
}  // namespace
#define RM_K(name, threads, vgpr, KA) extern "C" __global__ __launch_bounds__(threads, 1) __attribute__((amdgpu_num_vgpr(vgpr))) void name(KA args)
#ifndef VJ_RM_NO_ENTRY
RM_K(vj_hy41_rm_in4, 256, 48, RmInKA) {
    RM_ARGS(RmInKA, args);
    __shared__ float part[256];
    lin_in(rm_k.a, part, RmInRow{rm_k, rm_who()});
}
RM_K(vj_hy41_rm_qk, 512, 48, RmQkKA) {
    RM_ARGS(RmQkKA, args);
    __shared__ float part[512];
    const LinQkKA a = rm_row(rm_k, rm_who());
    const uint32_t g = q8s::uniform(blockIdx.y);
    if (g < 3u * a.nh) lin_product(a, g / 3u, g % 3u, part);
    else if (g < 4u * a.nh) lin_product(a, g - 3u * a.nh, 3u, part);
    else if (g == 4u * a.nh) lin_row(a, part);
}
RM_K(vj_hy41_rm_core, 256, 64, RmCoreKA) {
    RM_ARGS(RmCoreKA, args);
    __shared__ Four lds[4u * kKvRow];
    const uint32_t who = rm_who(), g = q8s::uniform(blockIdx.y);
    BesideKA a = rm_k.a;
    rm_plan(a, a.pos + who);
    if (g < a.core) { rm_role(a, rm_k, who, 0u); core_role(a, g, lds); }
    else if (g < a.core + a.store) { rm_role(a, rm_k, who, 1u); store_role(a, reinterpret_cast<float*>(lds), RmClose{uint64_t(rm_k.pool_rope) * 64u, rm_k.closed, who, a.pad}); }
    else if (g - a.core - a.store < a.gate_tiles) { rm_role(a, rm_k, who, 2u); gate_role(a, g - a.core - a.store, reinterpret_cast<float*>(lds)); }
}
RM_K(vj_hy41_rm_val, 256, 48, RmValKA) {
    RM_ARGS(RmValKA, args);
    q8s_val_impl(rm_row(rm_k, rm_who()));
}
#endif
