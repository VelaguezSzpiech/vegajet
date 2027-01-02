// SPDX-License-Identifier: AGPL-3.0-only
// core/hy41_split_last_abi.hpp: rows of router, routed_down and shared gate/up as in vj_hy41_split_first2, and in the last group the work of vj_hy41_split_pick2.
// Same results bit for bit: the 16 experts are the first 16 in the order (key falling, number rising), the weights are divided by the sum in that order.
// The choice here has 192 threads instead of 512. It first finds a bound that at least 16 keys reach (one of the maxima of 16 lists of 32) and ranks only the keys
// that reach it, about 20. Its code is cold: the code list must name "self" (finished groups fetch it; from card memory it cost 5 us, from level 2 0.6, MEASURED).
// Compile with -ffp-contract=off.
#ifndef VJ_HY_LIMIT
#define VJ_HY_LIMIT 5000000ull      // 0.2 s at 25 MHz, as in vj_hy41_split_pick; only a test builds with less
#endif
#ifndef VJ_HY_VGPR
#define VJ_HY_VGPR 40
#endif
#ifdef VJ_HY_FLAT                   // vj_hy41_split_last_t (@trips2): the rows of a group are asked for ahead (vj_hy41_flat.hiph), the grid of core/hy41_split_last.hpp only
#include "ops/kernels/hy41/vj_hy41_flat.hiph"
#ifndef VJ_HY_DEPTH
#define VJ_HY_DEPTH 2u
#endif
#ifndef VJ_HY_STEP
#define VJ_HY_STEP 1u
#endif
#ifndef VJ_HY_WIDE                  // router rows on the way: three fit into 48 registers
#define VJ_HY_WIDE 3u
#endif
#ifndef VJ_HY_DOWN
#define VJ_HY_DOWN 3u
#endif
#ifndef VJ_HY_DSTEP
#define VJ_HY_DSTEP 1u
#endif
#define VJ_HY_LAST vj_hy41_split_last_t
#else
#include "ops/kernels/hy41/vj_hy41_walk.hiph"
#define VJ_HY_LAST vj_hy41_split_last
#endif
#include "core/hy41_split_last_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
#include "ops/kernels/hy41/vj_hy41_choice512.hiph"
#ifndef HY41_EMU
#include "ops/kernels/vj_ds41_lane_dpp.hiph"
#endif
namespace {
struct Last { float logit[kExperts], top[16], key[128], best_p[kTopK]; uint32_t cand[128], best_e[kTopK], flag[4], reach[3][16]; };
static_assert(sizeof(Last) <= 4096u);
__device__ __forceinline__ float sum12(const float* q) { float v = 0.f; UN for (uint32_t b = 0; b < 12u; ++b) v += q[b]; return v; }
#ifdef HY41_EMU
template <unsigned X> inline float across(float v) { return __shfl_xor(v, X, 64); }
inline uint64_t mask_of(bool b) { uint64_t m = b ? 1ull << (threadIdx.x & 63u) : 0ull; for (int i = 1; i < 64; i *= 2) m |= __shfl_xor(m, i, 64); return m; }
inline uint32_t one(uint32_t v) { return v; }
inline void quiet() {}
inline uint32_t anew(uint32_t v) { return v; }
#else
__device__ __forceinline__ void quiet() { __builtin_amdgcn_sched_barrier(0); }     // one after the other: fewer registers
// The same number, but what is made from it is made again where it is used: kept over the loop, those places cost 15 registers.
__device__ __forceinline__ uint32_t anew(uint32_t v) { asm volatile("" : "+v"(v)); return v; }
template <unsigned X> __device__ __forceinline__ float across(float v) { return vjlane::xr<X>(v); }
__device__ __forceinline__ uint64_t mask_of(bool b) { return __builtin_amdgcn_ballot_w64(b); }
__device__ __forceinline__ uint32_t one(uint32_t v) { uint32_t r; asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(r) : "v"(v)); return r; }      // the same for the whole group: a scalar decides who leaves
#endif
__device__ __forceinline__ SplitLastKA last_args(const SplitLastKA& k) {        // one trip to memory
#ifdef HY41_EMU
    return k;
#else
    typedef uint32_t S4 __attribute__((ext_vector_type(4)));
    SRegs16 a, b, c; S4 d;
    asm volatile("s_load_dwordx16 %0, %4, 0x0\n\ts_load_dwordx16 %1, %4, 0x40\n\ts_load_dwordx16 %2, %4, 0x80\n\ts_load_dwordx4 %3, %4, 0xc0\n\ts_waitcnt lgkmcnt(0)" : "=&s"(a), "=&s"(b), "=&s"(c), "=&s"(d) : "s"(__builtin_amdgcn_kernarg_segment_ptr()));
    SplitLastKA r; auto* o = reinterpret_cast<uint8_t*>(&r);
    __builtin_memcpy(o, &a, 64), __builtin_memcpy(o + 0x40, &b, 64), __builtin_memcpy(o + 0x80, &c, 64), __builtin_memcpy(o + 0xc0, &d, 16);
    return r;
#endif
}
__device__ __forceinline__ void write_slot(const SplitLastKA& a, uint32_t t, uint32_t e, float w) {
    tp<uint32_t>(a.ids)[t] = e;
    tp<float>(a.wt)[t] = w;
    auto* o = tp<ExpertSlot>(a.slots) + t;
    o->gate = a.gate + uint64_t(e) * a.gate_stride;
    o->up = a.up + uint64_t(e) * a.up_stride;
    o->down = a.down + uint64_t(e) * a.down_stride;
    o->inter = kInterShare;
    o->weight = w;
}
// Rank of this lane's key among the lanes of `m`; `at` counts those lanes from `from` on, `me` is this key's own place (equal keys: the lower place first).
__device__ __forceinline__ uint32_t rank_in(uint64_t m, float others, uint32_t from, float v, uint32_t me) {
    uint32_t r = 0u;
#pragma nounroll
    while (m) { const uint32_t j = uint32_t(__builtin_ctzll(m)); m &= m - 1ull; r += c512_before(c512_lane(others, j), v, from + j < me); }
    return r;
}
// Expert and weight of rank t < 16 from s.logit. Lane t holds the experts t, t + 192 and t + 384: list l = wave + 3 m are the experts 64 l .. 64 l + 63.
__device__ __forceinline__ uint32_t choice192(uint32_t t, const float (&bias)[3], float scale, Last& s, float& weight) {
#pragma clang fp contract(off)
    const uint32_t lane = t & 63u, wave = t >> 6;
    const auto chance = [](float l) { return 1.0f / (1.0f + expf(-l)); };
    float k[3];
    UN for (uint32_t m = 0; m < 3u; ++m) {
        const bool there = m < 2u || t < 128u;
        k[m] = chance(s.logit[there ? t + 192u * m : t]) + bias[m];
        if (!there) k[m] = -INFINITY;
        float v = fmaxf(k[m], across<1>(k[m])); v = fmaxf(v, across<2>(v)); v = fmaxf(v, across<4>(v)); v = fmaxf(v, across<8>(v)); v = fmaxf(v, across<16>(v));
        if (there && (lane & 31u) == 0u) s.top[(wave + 3u * m) * 2u + (lane >> 5)] = v;
    }
    if (t < 128u) s.key[t] = -INFINITY, s.cand[t] = (t / kTopK) * 64u + t % kTopK;
    if (t < kTopK) s.best_p[t] = 0.0f, s.best_e[t] = t;
    __syncthreads();
    // Bound: the highest of the 16 maxima that at least 16 keys reach. All 16 maxima reach the lowest one, so there is always one. About 20 keys are left.
    const float top = s.top[t & 15u];
    uint32_t n = 0u;
#pragma nounroll
    for (uint32_t j = 0; j < 16u; j += 2u) {                         // unrolled, the counts would fill the scalar registers
        UN for (uint32_t h = 0; h < 2u; ++h) {
            const float v = c512_lane(top, j + h);
            const uint32_t here = uint32_t(__builtin_popcountll(mask_of(k[0] >= v)) + __builtin_popcountll(mask_of(k[1] >= v)) + __builtin_popcountll(mask_of(k[2] >= v)));
            if ((lane & 15u) == j + h) n = here;
        }
    }
    if (lane < 16u) s.reach[wave][lane] = n;
    __syncthreads();
    float low = s.reach[0][t & 15u] + s.reach[1][t & 15u] + s.reach[2][t & 15u] >= kTopK ? top : -INFINITY;
    low = fmaxf(low, across<1>(low)); low = fmaxf(low, across<2>(low)); low = fmaxf(low, across<4>(low)); low = fmaxf(low, across<8>(low));
    UN for (uint32_t m = 0; m < 3u; ++m) {
        const bool in = k[m] >= low && k[m] > -INFINITY;
        const uint32_t r = rank_in(mask_of(in), k[m], 0u, k[m], lane);
        if (in && r < kTopK) { const uint32_t i = (wave + 3u * m) * kTopK + r; s.key[i] = k[m], s.cand[i] = t + 192u * m; }
    }
    __syncthreads();
    if (t < 128u) {
        const float v = s.key[t], a = s.key[lane], b = s.key[64u + lane];
        const uint32_t r = rank_in(mask_of(a > -INFINITY), a, 0u, v, t) + rank_in(mask_of(b > -INFINITY), b, 64u, v, t);
        const uint32_t e = s.cand[t];
        if (v > -INFINITY && r < kTopK) s.best_p[r] = chance(s.logit[e]), s.best_e[r] = e;     // the same operation again instead of three registers
    }
    __syncthreads();
    weight = 0.0f;
    const float mine = s.best_p[t & (kTopK - 1u)];                    // one local read a lane, then the sum in the order of the ranks
    float sum = 0.0f;
    UN for (uint32_t j = 0u; j < kTopK; ++j) sum += c512_lane(mine, j);
    if (t >= kTopK) return 0u;
    weight = mine / fmaxf(sum, kRouterMinSum) * scale;
    return s.best_e[t];
}
// 1 in a scalar register if a lane of the group says so
__device__ __forceinline__ uint32_t any_of_group(bool b, Last& s, uint32_t t) {
    const uint32_t any = mask_of(b) != 0ull;
    if ((t & 63u) == 0u) s.flag[t >> 6] = any;
    __syncthreads();
    uint32_t v = s.flag[0] | s.flag[1] | s.flag[2];
    return one(v);
}
// Reads four cells until all are there; limit and result as take_cells.
__device__ __forceinline__ bool take4(uint64_t box, const uint32_t (&at)[4], uint32_t tag, U4 (&u)[4]) {
#ifdef HY41_EMU
    bool ok = true;
    for (uint32_t j = 0; j < 4u; ++j) u[j] = *reinterpret_cast<const U4*>(box + at[j]), ok &= cell_valid(u[j], tag);
    return ok;
#else
    const uint64_t start = __builtin_amdgcn_s_memrealtime();
    for (;;) {
        asm volatile("global_load_dwordx4 %0, %4, %8 glc slc\n\tglobal_load_dwordx4 %1, %5, %8 glc slc\n\tglobal_load_dwordx4 %2, %6, %8 glc slc\n\tglobal_load_dwordx4 %3, %7, %8 glc slc\n\ts_waitcnt vmcnt(0)"
                     : "=&v"(u[0]), "=&v"(u[1]), "=&v"(u[2]), "=&v"(u[3]) : "v"(at[0]), "v"(at[1]), "v"(at[2]), "v"(at[3]), "s"(box) : "memory");
        if (cell_valid(u[0], tag) & cell_valid(u[1], tag) & cell_valid(u[2], tag) & cell_valid(u[3], tag)) return true;
        if (__builtin_amdgcn_s_memrealtime() - start >= VJ_HY_LIMIT) return false;
    }
#endif
}
__device__ __forceinline__ void put3(float* o, const U4& c, bool two) { o[0] = cell_float(c.x), o[1] = cell_float(c.y); if (!two) o[2] = cell_float(c.z); }
__device__ __forceinline__ void put3g(uint64_t base, uint32_t at, const U4& c, bool two) { auto* o = reinterpret_cast<__attribute__((address_space(1))) float*>(tp<uint8_t>(base) + at); o[0] = cell_float(c.x), o[1] = cell_float(c.y); if (!two) o[2] = cell_float(c.z); }
__device__ __forceinline__ void choose(const SplitLastKA& a, Last& s, uint32_t t) {
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    const uint64_t logits = a.y[0] - split_router(me).begin * 4ull, u = a.y[1] - split_u(me).begin * 4ull;
    float bias[3];
    UN for (uint32_t m = 0; m < 3u; ++m) bias[m] = tp<const float>(a.bias)[m < 2u || t < 128u ? t + 192u * m : t];
    bool bad = *tp<const uint32_t>(a.status) != 0u;
    // Cells of a lane: one router cell (192 on three cards) and up to three of the two peers' u.
    constexpr uint32_t n0 = split_router(0).count / kSplitBlockRows * kSplitBlockCells, n1 = n0 + split_router(1).count / kSplitBlockRows * kSplitBlockCells, kCell = sizeof(Cell);
    const uint32_t c0 = split_u(p0).count / kSplitBlockRows * kSplitBlockCells, c1 = split_u(p1).count / kSplitBlockRows * kSplitBlockCells;
    const uint32_t b0 = p0 * uint32_t(kSplitRBox) + split_router(p0).count / kSplitBlockRows * kSplitBlockCells * kCell, b1 = p1 * uint32_t(kSplitRBox) + split_router(p1).count / kSplitBlockRows * kSplitBlockCells * kCell;
    const auto from = [&](uint32_t q) { return (q >= n0 ? 1u : 0u) + (q >= n1 ? 1u : 0u); };
    const auto in_card = [&](uint32_t q) { return q - (q >= n1 ? n1 : q >= n0 ? n0 : 0u); };
    const auto r_cell = [&](uint32_t q) { return from(q) * uint32_t(kSplitRBox) + in_card(q) * kCell; };
    const auto u_no = [&](uint32_t q, uint32_t m) { return q + 192u * m < c0 + c1 ? q + 192u * m : q; };                            // a cell read twice is written twice, the same
    const auto u_cell = [&](uint32_t n) { return n < c0 ? b0 + n * kCell : b1 + (n - c0) * kCell; };
    const auto row_of = [&](uint32_t n) { const uint32_t k = n / kSplitBlockCells; return k * kSplitBlockRows + (n - k * kSplitBlockCells) * 3u; };
    const auto r_put = [&](uint32_t q, const U4& v) {
        const uint32_t f = from(q), n = in_card(q), row = (f == 0u ? split_router(0).begin : f == 1u ? split_router(1).begin : split_router(2).begin) + row_of(n); const bool two = n % kSplitBlockCells == 2u;
        put3(s.logit + row, v, two); put3g(logits, row * 4u, v, two); quiet();
    };
    const auto u_put = [&](uint32_t n, const U4& v) { const uint32_t i = n < c0 ? n : n - c0; put3g(u, ((n < c0 ? split_u(p0).begin : split_u(p1).begin) + row_of(i)) * 4u, v, i % kSplitBlockCells == 2u); quiet(); };
    U4 v[4];
#ifdef VJ_HY_SIM_LOOPS             // simulation only: the cells of the peers arrive as late as on the cards
    asm volatile("s_movk_i32 s90, %0\n1:\n\ts_nop 15\n\ts_nop 15\n\ts_nop 15\n\ts_nop 15\n\ts_nop 15\n\ts_nop 15\n\ts_nop 15\n\ts_nop 15\n\ts_sub_u32 s90, s90, 1\n\ts_cmp_lg_u32 s90, 0\n\ts_cbranch_scc1 1b" : : "i"(VJ_HY_SIM_LOOPS) : "s90", "scc");
#endif
    if (!bad) bad = !take4(a.box, {r_cell(t), u_cell(t), u_cell(u_no(t, 1u)), u_cell(u_no(t, 2u))}, a.tag, v);
    quiet();
    const uint32_t o = anew(t);
    if (!bad) { r_put(o, v[0]); u_put(o, v[1]); u_put(u_no(o, 1u), v[2]); u_put(u_no(o, 2u), v[3]); }
    if (any_of_group(bad, s, t) != 0u) {                              // the step has failed: experts 0..15 of this layer with weight 0
        if (t < kTopK) write_slot(a, t, t, 0.0f);
        if (t == 0u) *tp<uint32_t>(a.status) = 1u;
        return;
    }
    float w;
    const uint32_t e = choice192(anew(t), bias, a.scale, s, w);
    if (t < kTopK) write_slot(a, t, e, w);
}
#ifdef VJ_HY_FLAT
// The choice of vj_hy41_split_last with fewer operations one after the other, all three cards wait for it. Same cells, same experts and weights bit for bit:
//  - every place is worked out before the cells are there; a failed step is seen at the first barrier the choice has anyway
//  - 4 bounds instead of 16 (each the lowest of four of the 16 maxima, so one of them is reached by at least 16 keys, as before), about 23 keys left instead of 18
//  - the keys that are left go side by side into 64 places, each wave ranks all of them against a third of them; equal keys: the lower expert first
//  - more than 64 keys left, or no bound with 16 keys (equal keys, no numbers): choice192 as before
struct Fast { float logit[kExperts], top[16]; float reach[3][4]; uint32_t flag[4]; float key[64], prob[64]; uint32_t cand[64]; uint32_t rank[3][64]; float best_p[kTopK]; uint32_t best_e[kTopK]; };
static_assert(sizeof(Fast) <= 4096u && sizeof(Fast) % 8u == 0u && sizeof(Last) % 8u == 0u && offsetof(Fast, logit) == offsetof(Last, logit));
#ifdef HY41_EMU
inline void pin(uint32_t&) {}
inline void own_wave() { (void)::emu::wave_exchange(0ull); }
inline uint32_t below(uint64_t m) { return uint32_t(__builtin_popcountll(m & ((1ull << (threadIdx.x & 63u)) - 1ull))); }
#else
// Local memory written by lanes of this wave is read by others of it: the card keeps the order, only the compiler has to be told.
__device__ __forceinline__ void own_wave() { asm volatile("" : : : "memory"); }
__device__ __forceinline__ void pin(uint32_t& v) { asm volatile("" : "+v"(v)); }
__device__ __forceinline__ uint32_t below(uint64_t m) { return __builtin_amdgcn_mbcnt_hi(uint32_t(m >> 32), __builtin_amdgcn_mbcnt_lo(uint32_t(m), 0u)); }
#endif
__device__ __forceinline__ float max4(float v) { v = fmaxf(v, across<1>(v)); return fmaxf(v, across<2>(v)); }
__device__ __forceinline__ void put_cell3(float* s, uint64_t base, uint32_t at, const U4& c, bool two) {      // `at` in bytes; s: the copy in local memory or nullptr
    auto* o = reinterpret_cast<__attribute__((address_space(1))) float*>(tp<uint8_t>(base) + at);
    o[0] = cell_float(c.x), o[1] = cell_float(c.y);
    if (s) { float* l = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(s) + at); l[0] = cell_float(c.x), l[1] = cell_float(c.y); if (!two) l[2] = cell_float(c.z), o[2] = cell_float(c.z); return; }
    if (!two) o[2] = cell_float(c.z);
}
__device__ __forceinline__ void choose_fast(const SplitLastKA& a, Last& old, uint32_t t) {
#pragma clang fp contract(off)
    Fast& s = reinterpret_cast<Fast&>(old);
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u, lane = t & 63u, wave = q8s::uniform(t >> 6);
    const uint64_t logits = a.y[0] - split_router(me).begin * 4ull, u = a.y[1] - split_u(me).begin * 4ull;
    float bias[3];
    UN for (uint32_t m = 0; m < 3u; ++m) bias[m] = tp<const float>(a.bias)[m < 2u || t < 128u ? t + 192u * m : t];
    bool bad = *tp<const uint32_t>(a.status) != 0u;
    // Places as in choose(): one router cell a lane and up to three of the two peers' u.
    constexpr uint32_t n0 = split_router(0).count / kSplitBlockRows * kSplitBlockCells, n1 = n0 + split_router(1).count / kSplitBlockRows * kSplitBlockCells, kCell = sizeof(Cell);
    const uint32_t c0 = split_u(p0).count / kSplitBlockRows * kSplitBlockCells, c1 = split_u(p1).count / kSplitBlockRows * kSplitBlockCells;
    const uint32_t b0 = p0 * uint32_t(kSplitRBox) + split_router(p0).count / kSplitBlockRows * kSplitBlockCells * kCell, b1 = p1 * uint32_t(kSplitRBox) + split_router(p1).count / kSplitBlockRows * kSplitBlockCells * kCell;
    const auto row_of = [&](uint32_t n) { const uint32_t k = n / kSplitBlockCells; return k * kSplitBlockRows + (n - k * kSplitBlockCells) * 3u; };
    uint32_t cell[4], at[4]; bool two[4];
    {
        const uint32_t f = (t >= n0 ? 1u : 0u) + (t >= n1 ? 1u : 0u), n = t - (t >= n1 ? n1 : t >= n0 ? n0 : 0u);
        cell[0] = f * uint32_t(kSplitRBox) + n * kCell, two[0] = n % kSplitBlockCells == 2u;
        at[0] = ((f == 0u ? split_router(0).begin : f == 1u ? split_router(1).begin : split_router(2).begin) + row_of(n)) * 4u;
    }
    UN for (uint32_t m = 0; m < 3u; ++m) {
        const uint32_t n = t + 192u * m < c0 + c1 ? t + 192u * m : t, i = n < c0 ? n : n - c0;                                         // a cell read twice is written twice, the same
        cell[m + 1u] = n < c0 ? b0 + n * kCell : b1 + i * kCell, two[m + 1u] = i % kSplitBlockCells == 2u;
        at[m + 1u] = ((n < c0 ? split_u(p0).begin : split_u(p1).begin) + row_of(i)) * 4u;
    }
    UN for (uint32_t j = 0; j < 4u; ++j) pin(at[j]);
    U4 v[4];
#ifdef VJ_HY_SIM_LOOPS             // simulation only: the cells of the peers arrive as late as on the cards
    asm volatile("s_movk_i32 s90, %0\n1:\n\ts_nop 15\n\ts_nop 15\n\ts_nop 15\n\ts_nop 15\n\ts_nop 15\n\ts_nop 15\n\ts_nop 15\n\ts_nop 15\n\ts_sub_u32 s90, s90, 1\n\ts_cmp_lg_u32 s90, 0\n\ts_cbranch_scc1 1b" : : "i"(VJ_HY_SIM_LOOPS) : "s90", "scc");
#endif
    if (!bad) bad = !take4(a.box, cell, a.tag, v);
    if (!bad) {
        put_cell3(s.logit, logits, at[0], v[0], two[0]);
        UN for (uint32_t j = 1u; j < 4u; ++j) put_cell3(nullptr, u, at[j], v[j], two[j]);
    }
    { const uint32_t any = mask_of(bad) != 0ull; if (lane == 0u) s.flag[wave] = any; }
    __syncthreads();
    const auto chance = [](float l) { return 1.0f / (1.0f + expf(-l)); };
    float k[3], p[3];
    UN for (uint32_t m = 0; m < 3u; ++m) {
        const bool there = m < 2u || t < 128u;
        p[m] = chance(s.logit[there ? t + 192u * m : t]), k[m] = p[m] + bias[m];
        if (!there) k[m] = -INFINITY;
        float w = max4(k[m]); w = fmaxf(w, across<4>(w)); w = fmaxf(w, across<8>(w)); w = fmaxf(w, across<16>(w));
        if (there && (lane & 31u) == 0u) s.top[(wave + 3u * m) * 2u + (lane >> 5)] = w;
    }
    __syncthreads();
    const bool failed = one(s.flag[0] | s.flag[1] | s.flag[2]) != 0u;
    if (failed) {                                                     // the step has failed: experts 0..15 of this layer with weight 0
        if (t < kTopK) write_slot(a, t, t, 0.0f);
        if (t == 0u) *tp<uint32_t>(a.status) = 1u;
        return;
    }
    const float* const of4 = s.top + (t & 3u) * 4u;
    const float bound = fminf(fminf(of4[0], of4[1]), fminf(of4[2], of4[3]));
    UN for (uint32_t j = 0; j < 4u; ++j) {
        const float b = c512_lane(bound, j);
        const uint32_t n = uint32_t(__builtin_popcountll(mask_of(k[0] >= b)) + __builtin_popcountll(mask_of(k[1] >= b)) + __builtin_popcountll(mask_of(k[2] >= b)));
        if (lane == j) s.reach[wave][j] = float(n);
    }
    __syncthreads();
    const float r0 = s.reach[0][t & 3u], r1 = s.reach[1][t & 3u], sum3 = r0 + r1 + s.reach[2][t & 3u];
    const bool ok = sum3 >= float(kTopK);
    const float low = max4(ok ? bound : -INFINITY);
    const float few = -max4(ok ? -sum3 : -1024.f);                     // the highest bound has the fewest keys
    const bool mine = ok && sum3 == few;
    const uint32_t n = one(uint32_t(few)), before = one(uint32_t(wave == 0u ? 0.f : max4(mine ? (wave == 1u ? r0 : r0 + r1) : 0.f)));
    float weight = 0.0f; uint32_t e = 0u;
    if (n > 64u) e = choice192(t, bias, a.scale, old, weight);
    else {
        uint32_t from = before;
        UN for (uint32_t m = 0; m < 3u; ++m) {
            const bool in = k[m] >= low;
            const uint64_t set = mask_of(in);
            if (in) { const uint32_t i = from + below(set); s.key[i] = k[m], s.prob[i] = p[m], s.cand[i] = t + 192u * m; }
            from += uint32_t(__builtin_popcountll(set));
        }
        __syncthreads();
        const float key = s.key[lane]; const uint32_t who = s.cand[lane];
        uint32_t r = 0u;
#pragma nounroll
        for (uint32_t j = wave; j < n; j += 3u) {
            const float o = c512_lane(key, j); const uint32_t w = __float_as_uint(c512_lane(__uint_as_float(who), j));
            r += c512_before(o, key, w < who);
        }
        s.rank[wave][lane] = r;
        __syncthreads();
        if (wave != 0u) return;
        r = s.rank[0][lane] + s.rank[1][lane] + s.rank[2][lane];
        if (lane < n && r < kTopK) s.best_p[r] = s.prob[lane], s.best_e[r] = who;
        own_wave();
        const float prob = s.best_p[lane & (kTopK - 1u)];
        float sum = 0.0f;
        UN for (uint32_t j = 0u; j < kTopK; ++j) sum += c512_lane(prob, j);
        if (lane >= kTopK) return;
        weight = prob / fmaxf(sum, kRouterMinSum) * a.scale, e = s.best_e[lane];
    }
    if (t < kTopK) write_slot(a, t, e, weight);
}
#endif
}  // namespace
extern "C" __global__ __launch_bounds__(kSplitLastThreads, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR))) void VJ_HY_LAST(SplitLastKA ka) {
#pragma clang fp contract(off)
    const SplitLastKA a = last_args(ka);
#ifdef VJ_HY_FLAT
    __shared__ uint64_t room[(sizeof(Fast) > sizeof(Last) ? sizeof(Fast) : sizeof(Last)) / 8u];
    Last& s = *reinterpret_cast<Last*>(room);
#else
    __shared__ Last s;
#endif
    float* const part = reinterpret_cast<float*>(&s);
    const uint32_t g = q8s::uniform(blockIdx.x), tid = threadIdx.x, e0 = a.wg_end[0], e1 = a.wg_end[1], e2 = a.wg_end[2];
    if (one((a.abi ^ kQ8Abi) | uint32_t(g > e2)) != 0u) return;
    if (one(uint32_t(g == e2)) != 0u) {
#ifdef VJ_HY_FLAT
        choose_fast(a, s, tid);
#else
        choose(a, s, tid);
#endif
        return;
    }
    const bool in1 = g >= e0, glu = g >= e1;
    const auto of = [&](auto x, auto y, auto z) { return glu ? z : in1 ? y : x; };                  // from registers, field by field
    const uint64_t w = of(a.w[0], a.w[1], a.w[2]), y = of(a.y[0], a.y[1], a.y[2]);
    const uint32_t fmt = of(uint32_t(kFmtBf16), uint32_t(kFmtQ8), uint32_t(kFmtQ8)), q = of(a.q[0], a.q[1], a.q[2]), i = g - of(0u, e0, e1);
    const bool cut = !glu && q == 4u;
    const uint32_t sub = cut ? i & 1u : 0u, block = cut ? i >> 1 : i;
    const Q8Span u = glu ? q8_units(i, q, a.rem, kQ8SwiGlu) : Q8Span{block * kSplitBlockRows + sub * 3u, cut ? 3u + 2u * sub : kSplitBlockRows};
    uint32_t bad = uint32_t(u.n - 1u >= kSplitLastRows) | uint32_t(u.first + u.n > of(a.rows[0], a.rows[1], 1024u)) | uint32_t(!glu && !cut && q != kSplitBlockRows);
#ifdef VJ_HY_FLAT
    bad |= glu ? uint32_t(u.n != 8u && u.n != 10u) : in1 ? uint32_t(cut) : uint32_t(!cut);
#endif
    if (one(bad) != 0u) return;
    const uint64_t from = w + uint64_t(u.first) * dense_unit_bytes(12u, fmt);
#ifdef VJ_HY_FLAT
    // The router and routed_down rows go out first: the choice on all three cards waits for the last of them. The shared rows keep two on the way, more would slow the others.
    if (one(uint32_t(glu)) != 0u) {
        if (one(uint32_t(u.n == 8u)) != 0u) flat_q8<8u, 12u, VJ_HY_DEPTH, VJ_HY_STEP>(a.x, from, tid, part);
        else flat_q8<10u, 12u, VJ_HY_DEPTH, VJ_HY_STEP>(a.x, from, tid, part);
    }
    else if (one(uint32_t(in1)) != 0u) flat_q8<8u, 12u, VJ_HY_DOWN, VJ_HY_DSTEP>(a.x, from, tid, part);
    else if (one(sub) != 0u) flat_bf16<5u, 12u, VJ_HY_WIDE>(a.x, from, tid, part);
    else flat_bf16<3u, 12u, VJ_HY_WIDE>(a.x, from, tid, part);
#else
    walk<1u, 12u, 0u>(a.x, 0u, 0u, from, u.n, fmt, tid, part);
#endif
    __syncthreads();
    if (glu) {
        if (tid >= u.n / 2u) return;
        const float v = sum12(part + tid * 24u);
        gp<float>(y)[u.first / 2u + tid] = v / (1.f + expf1(-v)) * sum12(part + tid * 24u + 12u);
        return;
    }
    if (tid < u.n) gp<float>(y)[u.first + tid] = sum12(part + tid * 12u);
    if (tid >= (cut ? 1u + sub : kSplitBlockCells)) return;
    const uint32_t c = sub + tid, k = tid * 3u;
    const U4 cell = make_cell(sum12(part + k * 12u), sum12(part + (k + 1u) * 12u), c == 2u ? 0.f : sum12(part + (k + 2u) * 12u), a.tag);
    const uint64_t at = uint64_t(((in1 ? a.rows[0] : 0u) / kSplitBlockRows + block) * kSplitBlockCells + c) * sizeof(Cell);
    put_cell(a.tx[0] + at, cell);
    put_cell(a.tx[1] + at, cell);
    if (!in1) put_cell(a.box + a.card * kSplitRBox + at, cell);
}
