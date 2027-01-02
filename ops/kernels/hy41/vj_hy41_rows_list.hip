// SPDX-License-Identifier: AGPL-3.0-only
// List of the distinct experts of k = 1..4 rows (verify step): the words of dr_list (vj_hy41_down_rows_abi.hpp), made on the card behind the choice of 16 per row.
// One wave of 64 lanes, lane i = row i / 16, slot i % 16. No shared memory: the lanes that hold the same expert are one 64-bit lane mask, by 64 compares with one
// lane's id each; first lane, served rows, places and order are bit counts of such masks. (The form with loops over shared memory took 17.8 us at k = 4, MEASURED.)
// Ids that are no legal choice (outside, or twice in a row) must not reach the expert kernels as addresses: then the list becomes experts 0..15 for every row and
// the status word is set, which ends the program after the step.
#ifdef HY41_EMU
#include "tests/hy41_emu.hpp"
#define GP(T, v) reinterpret_cast<T*>(v)
#else
#include <hip/hip_runtime.h>
#include "ops/kernels/vj_global_ptr.hiph"
#define GP(T, v) VJ_GLOBAL_PTR(T, v)
#endif
#include "ops/kernels/hy41/vj_hy41_rows_list_abi.hpp"
using namespace vegajet::hy41;
#ifdef HY41_EMU
#define LANES(r, c) { box[i] = (c) ? 1u : 0u; __syncthreads(); (r) = 0u; for (uint32_t q = 0; q < 64u; ++q) (r) |= uint64_t(box[q]) << q; __syncthreads(); }
#define SAME(m, v) { box[i] = (v); __syncthreads(); (m) = 0u; for (uint32_t q = 0; q < 64u; ++q) (m) |= uint64_t(box[q] == (v) ? 1u : 0u) << q; __syncthreads(); }
#else
#define LANES(r, c) { (r) = __builtin_amdgcn_ballot_w64(c); }
#define SAME(m, v) { (m) = same_lanes(v); }
template <uint32_t J> __device__ __forceinline__ void same_from(uint32_t v, uint32_t& lo, uint32_t& hi) {
    if constexpr (J < 64u) {
        const uint64_t m = __builtin_amdgcn_ballot_w64(v == __builtin_amdgcn_readlane(v, J));   // lanes that equal lane J: just what lane J wants to know
        asm("v_writelane_b32 %0, %1, %2" : "+v"(lo) : "s"(uint32_t(m)), "n"(J));
        asm("v_writelane_b32 %0, %1, %2" : "+v"(hi) : "s"(uint32_t(m >> 32)), "n"(J));
        same_from<J + 1u>(v, lo, hi);
    }
}
__device__ __forceinline__ uint64_t same_lanes(uint32_t v) { uint32_t lo = 0u, hi = 0u; same_from<0u>(v, lo, hi); return uint64_t(hi) << 32 | lo; }
#endif
#ifdef VJ_LIST_BODY                                                         // the last wave of the choice makes the list (vj_hy41_split_pick2_list.hip)
__device__ __forceinline__ void rows_list_body(const RowsListKA& a, const uint32_t i) {
#else
extern "C" __global__ __launch_bounds__(64) void vj_hy41_rows_list(RowsListKA a) {
#ifdef HY41_EMU
    __shared__ uint32_t box[64];
#endif
    const uint32_t i = threadIdx.x;
#endif
    const uint32_t all = a.rows * kExpSlots;
    auto* const ids = GP(const uint32_t, a.ids);
    auto* const out = GP(uint32_t, a.list);                                   // counts, rows, {expert, places}[]
    const bool live = i < all;
    uint32_t e = 0xffffffffu;
#ifdef VJ_LIST_BODY
    if (live) e = __hip_atomic_load(ids + i, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);   // other groups of this launch wrote them
#else
    if (live) e = ids[i];
#endif
    uint64_t same, hurt;
    SAME(same, e);
    const uint32_t in_row = uint32_t(same >> (i & 48u)) & 0xffffu;
    const bool bad = live && (e >= a.experts || (in_row & (in_row - 1u)) != 0u);
    LANES(hurt, bad);
    if (hurt) {                                                              // experts 0..15 for every row
        const uint64_t used = all >= 64u ? ~0ull : (1ull << all) - 1ull;
        e = i & 15u;
        same = (0x0001000100010001ull << e) & used;
    }
    const uint32_t place = uint32_t(__builtin_ctzll(same | 1ull << 63));       // j = row << 4 | slot
    const uint32_t served = uint32_t(__builtin_popcountll(same));
    const uint32_t n = live && place == i ? served : 0u;                     // 0: not the first to name it
    uint32_t word = place * 0x01010101u;
    uint64_t rest = same;
    for (uint32_t b = 1; b < 4u; ++b) {
        rest &= rest - 1ull;
        if (!rest) break;
        word = (word & ~(255u << (8u * b))) | uint32_t(__builtin_ctzll(rest)) << (8u * b);
    }
    uint64_t s[6];
    s[5] = 0u;
    LANES(s[1], n >= 1u); LANES(s[2], n >= 2u); LANES(s[3], n >= 3u); LANES(s[4], n >= 4u);
    const uint64_t below = (1ull << i) - 1ull;
    uint32_t at = 0u;
    for (uint32_t p = 1; p <= 4u; ++p) {
        const uint32_t here = uint32_t(__builtin_popcountll(s[p + 1u])) + uint32_t(__builtin_popcountll(s[p] & ~s[p + 1u] & below));
        if (n == p) at = here;
    }
    if (n) {
        out[2u + 2u * at] = e;
        out[3u + 2u * at] = word;
    }
    if (i == 0u) {
        out[0] = uint32_t(__builtin_popcountll(s[1])) | uint32_t(__builtin_popcountll(s[2])) << 8 | uint32_t(__builtin_popcountll(s[3])) << 16 | uint32_t(__builtin_popcountll(s[4])) << 24;
        out[1] = a.rows;
        if (hurt) *GP(uint32_t, a.status) = 1u;
    }
}
