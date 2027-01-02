from pathlib import Path
import os
p=Path(os.environ['P'])/'ops/kernels/m5n'
s=Path('route0.hip').read_text()
a=Path('tail.hip').read_text()
def seg(a,x,y):
    i=a.index(x);return a[i:a.index(y,i+len(x))]
header='''// SPDX-License-Identifier: AGPL-3.0-only
// One wave per top-10 row. Drop only the smallest weights, breaking ties
// from the right. Keep the original accumulation order and total mass.
// FP64 comparisons match tools/m5n/m5n_fast_mass.hpp at budget boundaries.
#pragma once
namespace m5ntail {
constexpr unsigned kTopK=10, kMinKeep=6;
constexpr float kPosMax=3.4e38f;
''' + seg(a,'__device__ __forceinline__ uint64_t wave_ballot','__device__ __forceinline__ uint32_t wave_readlane_u').replace('M5N_LANE','(threadIdx.x&63u)')+seg(a,'__device__ __forceinline__ uint32_t prune_tail_wave','} // namespace m5n')+'} // namespace m5ntail\n'
(p/'vj_m5n_mass.hiph').write_text(header)
def r(x,y,n=1):
    global s
    assert s.count(x)>=n,x
    s=s.replace(x,y,n)
r('using namespace m5n;', '''#if defined(M5N_TAIL_GROUP) || defined(M5N_TAIL_PICK) || defined(M5N_TAIL_DIRECT)
#define M5N_TAIL_ROUTE
#include "vj_m5n_mass.hiph"
#endif
using namespace m5n;''')
r('float scale, uint32_t t, uint32_t l) {','''float scale, uint32_t t, uint32_t l
#ifdef M5N_TAIL_ROUTE
                                              , uint32_t cap, uint32_t* live
#endif
                                              ) {''')
r('    if (l < kTopK) {\n        const uint32_t off =', '''#ifdef M5N_TAIL_ROUTE
    float mw = l < kTopK ? (my_sig / sum * scale) : 0.0f;
    const unsigned keep = cap ? m5ntail::prune_tail_wave(mw, l, cap) : 1023u;
    if (live) *live = keep;
#endif
    if (l < kTopK) {
        const uint32_t off =''')
r('        w[off] = my_sig / sum * scale;', '''#ifdef M5N_TAIL_ROUTE
        w[off] = mw;
#else
        w[off] = my_sig / sum * scale;
#endif''')
r('#ifndef M5N_DIRECT_ONLY','''#if defined(M5N_TAIL_PICK)
struct TailPick { RouterArgs router; uint32_t mask, cap; };
static_assert(sizeof(TailPick) == 72);
extern "C" __global__ __launch_bounds__(64) __attribute__((amdgpu_num_vgpr(40)))
void vj_m5n_tail_pick(const TailPick p) {
    const auto& a = p.router;
    const unsigned row = blockIdx.x;
    const unsigned cap = ((p.mask >> row) & 1u) ? p.cap : 0;
    pick_row_fast<true>(a.logits, a.bias, a.ids, a.w, a.scale, row, M5N_LANE, cap, nullptr);
}
#elif !defined(M5N_DIRECT_ONLY)
#ifdef M5N_TAIL_GROUP
struct TailPlan { PlanArgs a; const float* w; };
static_assert(sizeof(TailPlan) == 48);
extern "C" __global__ __launch_bounds__(256) __attribute__((amdgpu_num_vgpr(40)))
void vj_m5n_tail_group(const TailPlan p0) {
    const PlanArgs& a = p0.a;
#else''')
r('    // info[e] =', '''#endif
    // info[e] =''')
r('            idx[j] = uint32_t(a.ids[fi]);','''#ifdef M5N_TAIL_GROUP
            // Dropped edges still participate in the ten-term mix with
            // weight zero. Point them to an initialized, live expert.
            if (p0.w[fi] == 0.f) { a.tokref[fi] = 0; continue; }
#endif
            idx[j] = uint32_t(a.ids[fi]);''')
r('            const uint32_t fi = t + 256u * j, expert =', '''#ifdef M5N_TAIL_GROUP
            if (p0.w[t + 256u * j] == 0.f) continue;
#endif
            const uint32_t fi = t + 256u * j, expert =''')
r('struct DirectRoute { RouterArgs router; uint32_t rows; };','''struct DirectRoute {
    RouterArgs router;
    uint32_t rows;
#ifdef M5N_TAIL_DIRECT
    uint32_t policy; // upper 16 bits hold the cap, lower 16 enable each row
#endif
};''')
r('M5N_ROUTE_WAVES <= 12','M5N_ROUTE_WAVES <= 16')
r('    const unsigned i = threadIdx.x, row = i >> 6, l = M5N_LANE;', '''    const unsigned i = threadIdx.x, l = M5N_LANE;
#ifdef M5N_TAIL_DIRECT
    const unsigned row = wave_readlane_u(i >> 6, 0u);
    uint32_t keep = 0;
#else
    const unsigned row = i >> 6;
#endif''')
r('        id = pick_row_fast<true>(r.logits, r.bias, r.ids, r.w, r.scale, row, l);\n        if (l < 10) atomicOr(info + id, 1u << row);','''#ifdef M5N_TAIL_DIRECT
        const unsigned cap = ((a.policy >> row) & 1u) ? a.policy >> 16 : 0u;
        id = pick_row_fast<true>(r.logits, r.bias, r.ids, r.w, r.scale, row, l, cap, &keep);
        if (l < 10 && ((keep >> l) & 1u)) atomicOr(info + id, 1u << row);
#else
        id = pick_row_fast<true>(r.logits, r.bias, r.ids, r.w, r.scale, row, l);
        if (l < 10) atomicOr(info + id, 1u << row);
#endif''')
r('    if ((row < a.rows && l < 10) || i == 10) {','''    bool edge = row < a.rows && l < 10;
#ifdef M5N_TAIL_DIRECT
    if (edge && !((keep >> l) & 1u)) {
        r.tokref[row * 10 + l] = 0;
        edge = false;
    }
#endif
    if (edge || i == 10) {''')
r('meta & 4095','meta & ((1u << M5N_ROUTE_WAVES) - 1u)')
r('(<=120)','(<=160)')
(p/'vj_m5n_route.hip').write_text(s)
