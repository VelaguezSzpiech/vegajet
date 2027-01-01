# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import sys
s=Path('ops/kernels/vj_hy41_draft_split.hip').read_text();o=int(sys.argv[1][1:]);mode,b=divmod(o,16)
s=s[:s.index('// 16 rows per group')]+ 'typedef float DF4 __attribute__((vector_size(16)));\n'+s[s.index('template <unsigned J, unsigned MR = 7u>\n__device__ __forceinline__ void sum_multi('):s.index('extern "C" __global__ __launch_bounds__(256) void vj_hy41_draft_sum3')]+next(x for x in s.splitlines(True) if 'void vj_hy41_draft_sum4_r3(' in x)
s=s.replace('if (h >= a.nh || a.M != MR || !a.n_pools) return;', '''unsigned invalid = __builtin_amdgcn_readfirstlane(unsigned(h >= a.nh) | unsigned(a.M != MR) | unsigned(!a.n_pools));
    asm volatile("" : "+s"(invalid));
    if (invalid) return;''')
if b&1:
 a=s.index('        DF4 pv');e=s.index('        UNROLL for (unsigned m',a+30);pv=s[a:e];s=s[:a]+s[e:];s=s.replace('        const unsigned pos',pv+'        __builtin_amdgcn_sched_barrier(0);\n        const unsigned pos')
if b&2:s=s.replace('    for (unsigned e = est;', '    #pragma unroll 2\n    for (unsigned e = est;')
if b&4:s=s.replace('jloc = t % J, est = t / J','jloc = t % J, est = (t / J + stripe) & 15u')
if b&8:s=s.replace('const unsigned m = t / J, jj = t % J;', 'const unsigned m = t / J, jj = t % J;').replace('        UNROLL for (unsigned q = 0; q < EST; ++q) s += red[m][q][jj];','        float values[EST];\n        UNROLL for (unsigned q=0;q<EST;++q) values[q]=red[m][q][jj];\n        __builtin_amdgcn_sched_barrier(0);\n        UNROLL for (unsigned q=0;q<EST;++q) s+=values[q];')
if mode==1:
 s=s.replace('    for (unsigned e = est; e < n; e += EST) {','    for (unsigned e = est; e < n; e += EST) {').replace('    const uint32_t last_all', '    unsigned next = est < n ? pl[est] : 0u;\n    const uint32_t last_all').replace('const unsigned pos = pl[e] * 4u;', 'const unsigned pos = next * 4u;\n        next = e + EST < n ? pl[e+EST] : 0u;')
elif mode==2:
 s=s.replace('    for (unsigned e = est; e < n; e += EST) {','    for (unsigned e = est; e < n; e += EST) {').replace('    const uint32_t last_all', '    const unsigned first = est < n ? pl[est] : 0u;\n    const unsigned second = est + EST < n ? pl[est+EST] : 0u;\n    const uint32_t last_all').replace('const unsigned pos = pl[e] * 4u;', 'const unsigned pos = (e < EST ? first : e < 2*EST ? second : pl[e]) * 4u;')
elif mode==3:
 assert b&1
 s=s.replace('        const unsigned pos = pl[e] * 4u;','').replace('        DF4 pv[MR];','        const unsigned pos = pl[e] * 4u;\n        __builtin_amdgcn_sched_barrier(0);\n        DF4 pv[MR];')
elif mode==4:
 # Pipeline a cache row ahead. A short final stripe re-reads the last valid pool.
 s=s.replace('    const uint32_t last_all', '''    unsigned p = est < n ? pl[est]*4u : 0u;
    half4 pending = reinterpret_cast<G<const half4>>(gp<const _Float16>(a.cache) + sparse_at(p,0))[j];
    const uint32_t last_all''')
 a=s.index('        const unsigned pos');e=s.index('        float v0',a)
 s=s[:a]+'''        const unsigned pos=p;
        half4 vh=pending;
        p = e+EST<n ? pl[e+EST]*4u : pos;
        pending = reinterpret_cast<G<const half4>>(gp<const _Float16>(a.cache) + sparse_at(p,0))[j];
        __builtin_amdgcn_sched_barrier(0);
'''+s[e:]
Path(sys.argv[2]).write_text(s)
