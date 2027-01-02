// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, lane split, part B: collects router logits and u from three cards and chooses the 16 experts, one group of 512 (SplitPickKA).
// Keys, order and weights as choose16 (vj_hy41_choice.hiph) and vj_hy41_topk: larger key first, then the lower id; the bias steers the choice only.
// One lane has one expert. A wave ranks its 64 keys and keeps the best 16: whoever is among the best 16 of all is among the best 16 of its wave.
// Then 128 candidates are ranked by two waves. The wait ends after 0.2 s with status 1 and leaves valid slots; every decision about leaving is made once, for the group.
// Compile with -ffp-contract=off.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#ifdef HY41_EMU
#include "tests/hy41_emu_amd.hpp"
#endif
#include "core/hy41_split_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
using namespace vegajet::hy41;
namespace {
constexpr uint32_t kSel = 8u * kTopK;                // candidates: 16 of each wave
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
}  // namespace
#define ATTR extern "C" __global__ __launch_bounds__(kSplitPickThreads, 1) __attribute__((amdgpu_num_vgpr(40))) void
#ifdef VJ_SPLIT_LOG
#ifdef HY41_EMU
#define SPLIT_NOW() 1ull
#else
#define SPLIT_NOW() __builtin_amdgcn_s_memrealtime()
#endif
#define SPLIT_LOG(i) (tp<uint64_t>(k_log)[i] = SPLIT_NOW())
ATTR vj_hy41_split_pick_log(const SplitPickLogKA ka) {
#pragma clang fp contract(off)
    const SplitPickKA& a = ka.a;
    const uint64_t k_log = ka.log;
    if (threadIdx.x == 0u) SPLIT_LOG(kSplitRLogPick);
#else
ATTR vj_hy41_split_pick(const SplitPickKA a) {
#pragma clang fp contract(off)
#endif
    __shared__ float logit[kExperts], key[kSel], prob[kSel];
#ifdef VJ_PICK_ONE_TRIP
    __shared__ uint32_t cand[kSel], id[kTopK], flag[8];
#else
    __shared__ uint32_t cand[kSel], id[kTopK], failed;
#endif
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6, me = a.card;
    const uint32_t p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    const Range own = split_router(me);
#ifdef VJ_PICK_ONE_TRIP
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
#else
    const float bias = tp<const float>(a.bias)[t];
    if (t >= own.begin && t < own.end()) logit[t] = tp<const float>(a.logits)[t];
    if (t == 0u) failed = __atomic_load_n(tp<uint32_t>(a.status), __ATOMIC_RELAXED);
    __syncthreads();
#endif
    // A failed step still runs to its end: the expert launches behind this one follow the slots. Leave experts 0..15 of THIS layer with weight 0,
    // never the zeros of a fresh buffer or the addresses of another layer.
    // Written first, then one decision for the group: the leaving branch stays on a broadcast word.
    const auto leave = [&](bool set) {
#ifdef VJ_PICK_ONE_TRIP
        uint32_t stop = 0u;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) stop |= flag[i];
#else
        const uint32_t stop = failed;
#endif
        if (stop && t < kTopK) write_slot(a, t, t, 0.0f);
        if (stop && set && t == 0u) *tp<uint32_t>(a.status) = 1u;
        uint32_t f = stop;
#ifndef HY41_EMU
        asm volatile("" : "+v"(f));
#endif
        return for_all(f);
    };
#ifndef VJ_PICK_ONE_TRIP
    if (leave(false)) return;
    __syncthreads();
    const uint32_t c0 = split_r_cells(p0), c1 = split_r_cells(p1);
#endif
#ifdef VJ_PICK_ONE_TRIP
    if (has && !bad) {
#else
    if (t < c0 + c1) {
        const uint32_t second = t + kSplitPickThreads < c0 + c1 ? t + kSplitPickThreads : t;      // a few lanes have two cells
        const auto from = [&](uint32_t c) { return (c < c0 ? a.rx[0] + c * sizeof(Cell) : a.rx[1] + (c - c0) * sizeof(Cell)); };
        U4 x, y;
        if (!take_cells(from(t), from(second), a.tag, x, y)) failed = 1u;
#endif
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
#ifdef VJ_PICK_ONE_TRIP
    const uint32_t any = __builtin_amdgcn_ballot_w64(bad) != 0u;       // one word a wave: nothing has to be cleared before
    if (lane == 0u) flag[wave] = any;
#endif
    __syncthreads();
#ifdef VJ_SPLIT_LOG
    if (t == 0u) SPLIT_LOG(kSplitRLogPick + 1u);
#endif
    if (leave(true)) return;
    const float p = 1.0f / (1.0f + expf(-logit[t])), k = p + bias;
    // Rank among the 64 keys of the wave: each lane's key goes round once.
    uint32_t rank = 0u;
#pragma unroll 8
    for (uint32_t j = 0u; j < 64u; ++j) {
#ifdef HY41_EMU
        const uint64_t* all = ::emu::wave_exchange(uint64_t(simd::bits(k)));
        const float o = simd::flt(uint32_t(all[j]));
#else
        const float o = simd::flt(__builtin_amdgcn_readlane(simd::bits(k), j));
#endif
        rank += o > k || (o == k && j < lane);
    }
    if (lane < kTopK) {                              // NaN keys have no rank: never leave a place without an expert
        const uint32_t s = wave * kTopK + lane;
        key[s] = -INFINITY, prob[s] = p, cand[s] = t;
        if (t < kTopK) id[t] = t;
    }
    __syncthreads();
    if (rank < kTopK) { const uint32_t s = wave * kTopK + rank; key[s] = k, prob[s] = p, cand[s] = t; }
    __syncthreads();
    if (t < kSel) {
        const float v = key[t];
        const uint32_t e = cand[t];
        uint32_t r = 0u;
#pragma unroll 8
        for (uint32_t j = 0u; j < kSel; ++j) r += key[j] > v || (key[j] == v && cand[j] < e);
        if (r < kTopK) id[r] = t;                    // place among the candidates
    }
    __syncthreads();
    tp<float>(a.logits)[t] = logit[t];              // the whole vector, as the kernel for one card leaves it
    if (t >= kTopK) return;
    float s = 0.0f, wt = 0.0f;
#pragma unroll
    for (uint32_t j = 0u; j < kTopK; ++j) {
        const float q = prob[id[j]];
        s += q;
        if (j == t) wt = q;
    }
    write_slot(a, t, cand[id[t]], wt / fmaxf(s, kRouterMinSum) * a.scale);
#ifdef VJ_SPLIT_LOG
    if (t == 0u) SPLIT_LOG(kSplitRLogPick + 2u);
#endif
}
