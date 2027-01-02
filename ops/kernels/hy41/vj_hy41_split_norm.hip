// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, lane split: vj_hy41_query_norm with q_a . x and kv_a . x (and index_k . x) collected from three cards. One group.
// The arithmetic after the collection is that of vj_hy41_query_norm in vj_hy41_step.hip, line by line: compile with the same compiler and
// -ffp-contract=off. The wait for the peers ends after 0.2 s and leaves status 1; the decision is made once, from local memory, for the group.
#ifdef HY41_EMU
#include "tests/hy41_emu_amd.hpp"
#define GP(T, v) reinterpret_cast<T*>(v)
#else
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_global_ptr.hiph"
#define GP(T, v) VJ_GLOBAL_PTR(T, v)
#endif
#include "core/hy41_split_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
using namespace vegajet::hy41;
#define DEV static __device__ __forceinline__
DEV float wsum(float v) {
    v += __shfl_xor(v, 1, 64); v += __shfl_xor(v, 2, 64); v += __shfl_xor(v, 4, 64);
    v += __shfl_xor(v, 8, 64); v += __shfl_xor(v, 16, 64); v += __shfl_xor(v, 32, 64);
    return v;
}
// The product must be an FP32 number before it becomes FP16, as in the built vj_hy41_query_norm. Without the barrier the compiler makes one
// v_fma_mixlo_f16 of product and conversion, which is not the same instruction pair (tools/hy41_fp_check.py compares the built code).
DEV uint16_t f2h(float v) {
#ifndef HY41_EMU
    VJ_OPAQUE(v);
#endif
    const _Float16 h = _Float16(v); uint16_t b; __builtin_memcpy(&b, &h, 2); return b; }
DEV uint64_t cell_at(uint32_t pos, uint32_t d, uint32_t sparse) { return sparse ? sparse_at(pos, d) : uint64_t(pos % kWindowRing) * kKvRow + d; }
DEV uint32_t for_all(uint32_t v) {               // v is the same in every lane; say so to the compiler
#ifdef HY41_EMU
    return v;
#else
    return __builtin_amdgcn_readfirstlane(v);
#endif
}

#ifdef VJ_SPLIT_LOG
#ifdef HY41_EMU
#define SPLIT_NOW() 1ull
#else
#define SPLIT_NOW() __builtin_amdgcn_s_memrealtime()
#endif
#define SPLIT_LOG(i) (GP_U64(k_log)[i] = SPLIT_NOW())
#endif
#define GP_U64(v) GP(uint64_t, v)
#ifdef VJ_SPLIT_LOG
extern "C" __global__ __launch_bounds__(kSplitNormThreads) void vj_hy41_split_norm_log(const SplitNormLogKA ka) {
    const SplitNormKA& k = ka.a;
    const uint64_t k_log = ka.log;
    if (threadIdx.x == 0u) SPLIT_LOG(kSplitLogNorm);
#else
extern "C" __global__ __launch_bounds__(kSplitNormThreads) void vj_hy41_split_norm(const SplitNormKA k) {
#endif
    constexpr uint32_t kAll = kQRank + kKvRow + kIdxDim;
    __shared__ float all[kAll], part[16][2], tot[2];         // all: q_a | kv_a | index_k
    __shared__ uint32_t failed;
    const QueryNormKA& a = k.q;
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6, me = k.card;
    const uint32_t p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    // Own tiles, as far as they lie in this thread's values t and t + 1024.
    const uint32_t own0 = k.begin[me] * kSplitTileRows, own1 = own0 + k.count[me] * kSplitTileRows;
    const auto own_at = [&](uint32_t i) { return i < kQRank ? a.qa + i * 4ull : i < kQRank + kKvRow ? a.kv + (i - kQRank) * 4ull : k.ik + (i - kQRank - kKvRow) * 4ull; };
    if (t >= own0 && t < own1) all[t] = *GP(const float, own_at(t));
    if (t + kQRank >= own0 && t + kQRank < own1) all[t + kQRank] = *GP(const float, own_at(t + kQRank));
    if (t == 0u) failed = __atomic_load_n(GP(uint32_t, k.status), __ATOMIC_RELAXED);
    __syncthreads();
    if (for_all(failed)) return;                             // an earlier exchange failed: do not wait again
    __syncthreads();
    const uint32_t c0 = k.count[p0] * kSplitTileCells, c1 = k.count[p1] * kSplitTileCells;
    if (t < c0 + c1) {
        const bool low = t < c0;
        const uint32_t c = low ? t : t - c0, tile = c / kSplitTileCells, i = c - tile * kSplitTileCells;
        const uint64_t at = (low ? k.rx[0] : k.rx[1]) + c * sizeof(Cell);
        U4 u, v;
        if (!take_cells(at, at, k.tag, u, v)) failed = 1u;
#ifdef VJ_SPLIT_LOG
        if (i + 1u == kSplitTileCells) SPLIT_LOG(kSplitLogNorm + 2u + (low ? 0u : k.count[p0]) + tile);
#endif
        float* o = all + ((low ? k.begin[p0] : k.begin[p1]) + tile) * kSplitTileRows + i * 3u;
        o[0] = cell_float(u.x);
        if (i + 1u < kSplitTileCells) o[1] = cell_float(u.y), o[2] = cell_float(u.z);
    }
    __syncthreads();
#ifdef VJ_SPLIT_LOG
    if (t == 0u) SPLIT_LOG(kSplitLogNorm + 1u);
#endif
    if (for_all(failed)) { if (t == 0u) *GP(uint32_t, k.status) = 1u; return; }
    const float q = all[t];
    const float* kv = all + kQRank;
    const float l = t < kKvRank ? kv[t] : 0.0f;
    const float s0 = wsum(q * q), s1 = wsum(l * l);
    if (lane == 0u) part[wave][0] = s0, part[wave][1] = s1;
    if (k.ik && t < kIdxDim) GP(float, k.ik)[t] = all[kQRank + kKvRow + t];
    __syncthreads();
    if (t < 2u) { float s = 0.0f; for (uint32_t w = 0; w < 16u; ++w) s += part[w][t]; tot[t] = s; }
    __syncthreads();
    GP(float, a.qr)[t] = q * rsqrtf(tot[0] / float(kQRank) + kRmsEps) * GP(const float, a.qa_norm)[t];
    if (!a.cache) return;
    uint16_t* cache = GP(uint16_t, a.cache);
    const uint32_t pos = a.pos;
    if (t < kKvRank) cache[cell_at(pos, t, a.sparse)] = f2h(l * rsqrtf(tot[1] / float(kKvRank) + kRmsEps) * GP(const float, a.kv_norm)[t]);
    else if (t < kKvRank + kRot / 2u) {
        const uint32_t i = t - kKvRank;
        const float* cs = GP(const float, a.rope) + 2u * i;
        const float x = kv[kKvRank + 2u * i], y = kv[kKvRank + 2u * i + 1u];
        cache[cell_at(pos, kKvRank + 2u * i, a.sparse)] = f2h(x * cs[0] - y * cs[1]);
        cache[cell_at(pos, kKvRank + 2u * i + 1u, a.sparse)] = f2h(y * cs[0] + x * cs[1]);
    }
}
