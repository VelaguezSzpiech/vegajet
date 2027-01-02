# Build the pending CPU-only bundle into the isolated next-round overlay, not the queued worktree.
from pathlib import Path
w=Path('work')
k='ops/kernels/q4/vj_q4_attn.hip'
s=Path('src',k).read_text()
p=(w/'idxpair.inc').read_text()
p=p[:p.index('struct ProjectKA')] + '''// Every card updates every pooled key. Only its assigned slice needs the
// query. Unused query slots are cleared so the subsequent normalizer is safe.
extern "C" __global__ __launch_bounds__(256) void vj_q4_local_project(IndexProjectKA a) {
    constexpr uint32_t Waves = 4;
''' + p[p.index('    __shared__'):]
p=p.replace('#pragma unroll (Roll?1:4)','#pragma unroll 1').replace('uint4,Cache','uint4')
c=(w/'sel5.inc').read_text().split('extern "C"')[0]
c=c.replace('template<bool Dpp>\n','').replace('cut_scan<Dpp>','cut_scan').replace('    if constexpr (Dpp) {','    {')
c=c[:c.index('    } else {')]+'''    }
    return before;
}

// A normal cut uses 11+11+6 bits after clipping the exponent range.
// A clipped cutoff restarts at the full radix. When the complete cutoff
// bin fits, the remaining bits cannot change the selected set.
extern "C" __global__ __launch_bounds__(1024) void vj_q4_select_cut(const AttnSplitKA ka) {
''' +c[c.index('    static_assert'):]
c=c.replace('(Narrow?4:3)','4').replace('Narrow && ','').replace('Narrow&&','')
(w/'next'/k).write_text(s+'\n'+p+'\n'+c.rstrip()+'\n')
for src,name in [('idxpair','project'),('select5','select')]:
 t=(w/(src+'.cpp')).read_text()
 t=t.replace('#include "idxpair.inc"\n#include "idxpair.wrap"','#include "ops/kernels/q4/vj_q4_attn.hip"').replace('ProjectKA a{','IndexProjectKA a{').replace('#include "idxpair.run"','RUN(vj_q4_local_project,4)')
 t=t.replace('#include "sel5.inc"','#include "ops/kernels/q4/vj_q4_attn.hip"').replace('#include "sel5.run"','RUN(vj_q4_select_cut)')
 (w/('next_'+name+'.cpp')).write_text(t)
