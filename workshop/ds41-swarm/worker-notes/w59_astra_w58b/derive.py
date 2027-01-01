#!/usr/bin/env python3
"""Generate private math includes, never write back into the reference checkout."""
from pathlib import Path
here = Path(__file__).resolve().parent
kern = here.parent/'repo/ops/kernels'
def source(stem): return (kern/('vj_ds41_'+stem+'.hip')).read_text()
def sub(s, a, b):
    assert s.count(a)==1, a
    return s.replace(a,b)
def emit(name,s): (here/(name+'.hiph')).write_text(s)

# Keep the two-stripe scheduling boundary; loop rather than cloning the body ten times.
hc = sub(source('hc_pre_v2'), '#pragma unroll\n        for (uint32_t stripe = 0; stripe < 20;', '#pragma unroll 2\n        for (uint32_t stripe = 0; stripe < dim / kThreads;')
emit('mix59', hc)
d = sub(source('sol_dual'), '"vj_ds41_hc_pre_v2.hip"','"mix59.hiph"')
for i in range(1,4): d=sub(d, 'src + '+str(5120*i),f'src + {i}u * h.dim')
d=sub(d,'k < 5;', 'k < h.dim / (4 * 256);')
d=sub(d,'total / 5120.f', 'total / float(h.dim)')
d=sub(d,'j >= 1280', 'j >= h.dim / 4')
d=sub(d,'t < 160', 't < h.dim / 32')
d=sub(d,'unsigned row, unsigned lane) {\n    const unsigned base = row * 160u;', 'unsigned row, unsigned lane, unsigned nb) {\n    const unsigned base = __umul24(row, nb);')
d=sub(d,'lane, 160u);','lane, nb);')
d=sub(d,'row, t & 31));','row, t & 31, g.cols / 32));')
# Preserve fixed 160-block codegen and the literal divide of the original FP32 RMS.
d=sub(d,'const unsigned wg = blockIdx.x, t = threadIdx.x;', '''// Raw binder contract, vm_engine.cpp:9244. Guard static packed-row storage.
    if (h.dim != 5120 || g.cols != h.dim) return;
    const unsigned wg = blockIdx.x, t = threadIdx.x;''')
d=sub(d,'namespace vjds41trunk_b {','''namespace vjds41trunk_b {
#ifdef HALF_WG_59
constexpr unsigned threads59 = vjsol::kDualThreads / 2;
#else
constexpr unsigned threads59 = vjsol::kDualThreads;
#endif''')
d=sub(d,'i < 3;', 'i < (h.dim/4 + threads59-1)/threads59;')
d=sub(d,'i * vjsol::kDualThreads;', 'i * threads59;')
d=sub(d,'pass < 2;', 'pass < vjsol::kDualRows/(threads59/32);')
d=sub(d,'vjsol::dual_row(kv ? group - g.grid_a : group, t, pass);','''(kv ? group-g.grid_a : group)*vjsol::kDualRows
                           + pass*(threads59/32) + t/32;''')
d=sub(d,'rms_quant_row_fast<vjsol::kDualThreads>','rms_quant_row_fast<threads59>')
emit('dual59',d)
c = sub(source('sol_chain'), 'unsigned lane, float (&dot)[4])', 'unsigned lane, unsigned nb, float (&dot)[4])')
c=sub(c,'row * 40 + j','__umul24(row, nb) + j')
c=sub(c,'get(40), c = get(80), d = get(120)', 'get(nb), c = get(2*nb), d = get(3*nb)')
c=sub(c,'if (lane < 8) stripe', 'if (lane + 32 < nb) stripe')
c=sub(c,'if (t < 40)', 'if (t < a.cols / 32)')
c=sub(c,'r, t & 31, dot);','r, t & 31, a.cols / 32, dot);')
# The raw ring binder guarantees a 128-slot window with one fp8+scale row per slot.
c=sub(c,'a.start_pos & 127u','a.start_pos & (a.ring_slots - 1u)')
c=sub(c,') * 528u, tid',') * (a.D + a.D / 32), tid')
emit('chain59',c)

# Export BOTH original symbols in a single object. Keep the online CSA math intact.
cs=source('sol_csa').split('#include "vj_ds41_sol_csa_woa.hip"')[0]
cs=sub(cs,'// Four independent WGs/head:', '''// Disjoint lifetimes: all threads have returned from sol_head and crossed a
// WG barrier before writing the WoA member. No extra 5120 B of LDS per WG.
union Scratch59 {
    float2 values[4][256];
    struct { unsigned q[1024]; float scale[128]; int sum[128]; } packed;
};
__device__ __forceinline__ Scratch59& workspace59() {
    __shared__ Scratch59 tile;
    return tile;
}

// Four independent WGs/head:''')
cs=sub(cs,'__shared__ float2 values[4][256];','auto& values = workspace59().values;')
emit('csa59',cs)
# Keep both rows' W4 XOR corrections, FMAs and reductions in their original order.
raw=source('raw_strip')
rows=raw[raw.index('    const uint4 a0 = tb_ld128_stream'):raw.index('    __builtin_amdgcn_fence')]
rows=sub(rows,'    const uint4 a0', '    constexpr bool Pair = true;\n    const uint4 a0')
rows='\n'.join('    '+s for s in rows.splitlines())
emit('pair59','''// SPDX-License-Identifier: AGPL-3.0-only
namespace vjraw {
template<unsigned Pairs>
__device__ __forceinline__ void project59(const WoA& a,unsigned group,unsigned row0,unsigned groups) {
    auto& tmp = workspace59().packed;
    auto& q = tmp.q;
    auto& scale = tmp.scale;
    auto& sum = tmp.sum;
    unsigned tid = threadIdx.x;
    asm volatile("" : "+v"(tid));
    const unsigned lane = tid & 63;
    stage8(a.x + 2ull*a.dg*group,q,scale,sum,tid);
    const auto w = tb_make_srd(a.w), s = tb_make_srd(a.w + (a.dg/2ull)*groups*a.rows);
#pragma unroll
    for (unsigned pass=0; pass<Pairs; ++pass) {
        __builtin_amdgcn_sched_barrier(0);
        const unsigned row = row0 + 8*pass + (tid >> 6)*2;
        const unsigned b = row * (a.dg / 32) + lane;
'''+rows+'''
    }
    __syncthreads(); // packed data not reused until all four waves finish
}
}
''')
