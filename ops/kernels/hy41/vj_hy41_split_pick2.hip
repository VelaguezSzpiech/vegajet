// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, lane split, part B, second form (split_r2): collects router logits and u from three cards in ONE round trip and chooses the 16 experts
// with vj_hy41_choice512.hiph. Same arguments (SplitPickKA), results, limits and failure path as vj_hy41_split_pick: a wait ends after 0.2 s with status 1,
// a failed step leaves experts 0..15 of THIS layer with weight 0, and the group decides about leaving once, on a broadcast word.
// Compile with -ffp-contract=off.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#ifdef HY41_EMU
#include "tests/hy41_emu_amd.hpp"
#endif
#include "core/hy41_split_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
#include "ops/kernels/hy41/vj_hy41_choice512.hiph"
#ifdef VJ_SPLIT_ROWS
#include "core/hy41_split_rows_abi.hpp"
#ifdef VJ_PICK_LIST
#define VJ_LIST_BODY 1
#include "ops/kernels/hy41/vj_hy41_rows_list.hip"
#define VJ_PICK2_NAME vj_hy41_split_pick2_list
#else
#define VJ_PICK2_NAME vj_hy41_split_pick2_rows
#endif
#endif
#ifdef VJ_PICK_GLU
#include "ops/kernels/hy41/vj_hy41_walk.hiph"
#include "ops/kernels/hy41/vj_hy41_split_pick_glu_abi.hpp"
#define VJ_PICK2_NAME vj_hy41_split_pick_glu
#endif
#ifndef VJ_PICK2_NAME
#ifdef VJ_SPLIT_LOG
#define VJ_PICK2_NAME vj_hy41_split_pick2_log
#else
#define VJ_PICK2_NAME vj_hy41_split_pick2
#endif
#endif
using namespace vegajet::hy41;
namespace {
__device__ __forceinline__ uint32_t for_all(uint32_t v) {
#ifdef HY41_EMU
    return v;
#else
    return __builtin_amdgcn_readfirstlane(v);
#endif
}
__device__ __forceinline__ void write_slot(const SplitPickKA& a, uint32_t t, uint32_t e, float w) {
    tp<uint32_t>(a.ids)[t] = e;
    tp<float>(a.w)[t] = w;
    auto* o = tp<ExpertSlot>(a.slots) + t;
    o->gate = a.gate + uint64_t(e) * a.gate_stride;
    o->up = a.up + uint64_t(e) * a.up_stride;
    o->down = a.down + uint64_t(e) * a.down_stride;
    o->inter = kInterShare;
    o->weight = w;
}
#ifdef VJ_PICK_GLU
__device__ __forceinline__ float glu_sum12(const float* q) { float v = 0.f; UN for (uint32_t b = 0; b < 12u; ++b) v += q[b]; return v; }
// Group g of the shared product: two parts of three waves go down kGluDeep matrix rows each, waves 6 and 7 have nothing to do.
__device__ __forceinline__ void glu_group(const SplitPickGluKA& z, uint32_t g, uint32_t t) {
    __shared__ float part[kGluRows * 12u];
    const uint32_t p = for_all((t >> 6) / 3u), first = g * kGluRows;
    if ((uint32_t(z.abi != kQ8Abi) | uint32_t(first + kGluRows > 2u * z.rows)) != 0u) return;
    if (p < kGluParts) walk<1u, 12u, 0u, 1u>(z.x, 0u, 0u, z.w + uint64_t(first + p * kGluDeep) * dense_unit_bytes(12u, kFmtQ8), kGluDeep, kFmtQ8, t - p * 192u, part + p * kGluDeep * 12u);
    __syncthreads();
    if (t >= kGluRows / 2u) return;
    const float v = glu_sum12(part + t * 24u);
    gp<float>(z.y)[first / 2u + t] = v / (1.f + expf1(-v)) * glu_sum12(part + t * 24u + 12u);
}
#endif
}  // namespace
#define ATTR extern "C" __global__ __launch_bounds__(kSplitPickThreads, 1) __attribute__((amdgpu_num_vgpr(40))) void
#ifdef VJ_SPLIT_LOG
#ifdef HY41_EMU
#define SPLIT_NOW() 1ull
#else
#define SPLIT_NOW() __builtin_amdgcn_s_memrealtime()
#endif
#define SPLIT_LOG(i) (tp<uint64_t>(k_log)[i] = SPLIT_NOW())
ATTR VJ_PICK2_NAME(const SplitPickLogKA ka) {
#pragma clang fp contract(off)
    const SplitPickKA& a = ka.a;
    const uint64_t k_log = ka.log;
    if (threadIdx.x == 0u) SPLIT_LOG(kSplitRLogPick);
#elif defined(VJ_PICK_LIST)
ATTR VJ_PICK2_NAME(const SplitPickListKA z) {
#pragma clang fp contract(off)
    const SplitPickRowsKA& r = z.r;
    const SplitPickKA a = split_pick_row(r, blockIdx.x);
#elif defined(VJ_PICK_GLU)
ATTR VJ_PICK2_NAME(const SplitPickGluKA z) {
#pragma clang fp contract(off)
    if (for_all(blockIdx.x) != 0u) { glu_group(z, for_all(blockIdx.x) - 1u, threadIdx.x); return; }
    const SplitPickKA& a = z.a;
#elif defined(VJ_SPLIT_ROWS)
ATTR VJ_PICK2_NAME(const SplitPickRowsKA r) {
#pragma clang fp contract(off)
    const SplitPickKA a = split_pick_row(r, blockIdx.x);
#else
ATTR VJ_PICK2_NAME(const SplitPickKA a) {
#pragma clang fp contract(off)
#endif
    __shared__ float logit[kExperts];
    __shared__ Choice512 s;
    __shared__ uint32_t flag[8];
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6, me = a.card;
    const uint32_t p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    const Range own = split_router(me);
    // Everything this group needs is asked for at once: cells, own logit, bias, status. Only a lane whose cells are missing asks again.
    const uint32_t c0 = split_r_cells(p0), c1 = split_r_cells(p1);
    const bool has = t < c0 + c1;
    const uint32_t one = has ? t : 0u, second = t + kSplitPickThreads < c0 + c1 ? t + kSplitPickThreads : one;
    const auto from = [&](uint32_t c) { return (c < c0 ? a.rx[0] + c * sizeof(Cell) : a.rx[1] + (c - c0) * sizeof(Cell)); };
    U4 x, y;
    float bias, mine;
    uint32_t earlier;
#ifdef HY41_EMU
    x = *reinterpret_cast<const U4*>(from(one)), y = *reinterpret_cast<const U4*>(from(second));
    bias = tp<const float>(a.bias)[t], mine = tp<const float>(a.logits)[t], earlier = *tp<const uint32_t>(a.status);
#else
    asm volatile("global_load_dwordx4 %0, %5, off glc slc\n\tglobal_load_dwordx4 %1, %6, off glc slc\n\tglobal_load_dword %2, %7, off\n\tglobal_load_dword %3, %8, off\n\t"
                 "global_load_dword %4, %9, off glc\n\ts_waitcnt vmcnt(0)"
                 : "=&v"(x), "=&v"(y), "=&v"(bias), "=&v"(mine), "=&v"(earlier)
                 : "v"(from(one)), "v"(from(second)), "v"(a.bias + t * 4ull), "v"(a.logits + t * 4ull), "v"(a.status) : "memory");
#endif
    bool bad = earlier != 0u;
    if (has && !bad && !(cell_valid(x, a.tag) && cell_valid(y, a.tag))) bad = !take_cells(from(one), from(second), a.tag, x, y);
    if (t >= own.begin && t < own.end()) logit[t] = mine;
    choice512_clear(s, t);
    if (has && !bad) {
#ifdef VJ_SPLIT_LOG
        if (t % kSplitBlockCells == 0u) SPLIT_LOG(kSplitRLogSeen + t / kSplitBlockCells);
        if (second != t && second % kSplitBlockCells == 0u) SPLIT_LOG(kSplitRLogSeen + second / kSplitBlockCells);
#endif
        const auto store = [&](uint32_t n, const U4& v) {
            const uint32_t p = n < c0 ? p0 : p1, c = n < c0 ? n : n - c0, block = c / kSplitBlockCells, i = c - block * kSplitBlockCells;
            const uint32_t row = block * kSplitBlockRows + i * 3u, nr = split_router(p).count;
            if (row < nr) {
                float* o = logit + split_router(p).begin + row;
                o[0] = cell_float(v.x), o[1] = cell_float(v.y);
                if (i != 2u) o[2] = cell_float(v.z);
            } else {
                auto* o = tp<float>(a.u) + (split_u(p).begin + row - nr);
                o[0] = cell_float(v.x), o[1] = cell_float(v.y);
                if (i != 2u) o[2] = cell_float(v.z);
            }
        };
        store(t, x);
        if (second != t) store(second, y);
    }
    const uint32_t any = __builtin_amdgcn_ballot_w64(bad) != 0u;       // one word a wave: nothing has to be cleared before
    if (lane == 0u) flag[wave] = any;
    __syncthreads();
#ifdef VJ_SPLIT_LOG
    if (t == 0u) SPLIT_LOG(kSplitRLogPick + 1u);
#endif
    uint32_t stop = 0u;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) stop |= flag[i];
    if (stop && t < kTopK) write_slot(a, t, t, 0.0f);
    if (stop && t == 0u) *tp<uint32_t>(a.status) = 1u;
#ifndef HY41_EMU
    asm volatile("" : "+v"(stop));
#endif
#ifdef VJ_PICK_LIST
    if (!for_all(stop)) {                                      // a failed row is counted as well: its choice 0..15 is legal
#else
    if (for_all(stop)) return;
#endif
    const float l = logit[t];
    tp<float>(a.logits)[t] = l;                              // the whole vector, as the kernel for one card leaves it
    float w;
    const uint32_t e = choice512(t, l, bias, a.scale, s, w);
    if (t < kTopK) write_slot(a, t, e, w);
#ifdef VJ_SPLIT_LOG
    if (t == 0u) SPLIT_LOG(kSplitRLogPick + 2u);
#endif
#ifdef VJ_PICK_LIST
    }
    // The row that is counted last makes the list of all rows. The counter goes back to 0 for the next layer.
    if (for_all(wave) != 0u) return;
    uint32_t last = 0u;
    if (lane == 0u) {
        auto* const n = tp<uint32_t>(z.done);
        if (__hip_atomic_fetch_add((uint32_t*)n, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) == r.rows - 1u) { *n = 0u; last = 1u; }
    }
    if (for_all(last) == 0u) return;
    rows_list_body(RowsListKA{r.a.ids, z.list, z.status, r.rows, kExperts}, t);
#endif
}
