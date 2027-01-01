from pathlib import Path
import os,difflib,subprocess
root=Path(os.environ['S'])
dst=Path('src')
d='ops/kernels/m5n/'
t='tools/m5n/'
changes={}
def load(path):
 return subprocess.check_output(['git','-C',root,'show','60b8abcc:'+path],text=True)
a=load(d+'vj_m5n_row_mix.hip')
i=a.index('extern "C"'); j=a.index('    const unsigned t = blockIdx.x;')
header=a[:i].replace('// One release flag','#pragma once\n// One release flag').replace('using namespace vegajet::m5n;', 'namespace vegajet::m5n::row_fp16 {')
header+='}  // namespace vegajet::m5n::row_fp16\n'
changes[d+'vj_m5n_row_mix.hiph']=header
changes[d+'vj_m5n_row_mix.hip']='''// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/m5n/vj_m5n_row_mix.hiph"
using namespace vegajet::m5n;
''' +a[i:].replace('!fetch(', '!row_fp16::fetch(')
s=load(d+'vj_m5n_compact.hip')
s=s.replace('#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"','''#include "ops/kernels/m5n/vj_m5n_overlap_m_body.hiph"
#ifdef M5N_FUSED_ROWS
#include "ops/kernels/m5n/vj_m5n_row_mix.hiph"
__device__ static __forceinline__ void compact_rows(const DownMixFastKA* k) {
''' + a[j:].replace('!fetch(', '!row_fp16::fetch(') + '''#endif''')
s=s.replace('    if (blockIdx.x < ka->m) return mix_row(*(const AllreduceKA*)&ka->ar, *(const WriteMixKA*)&ka->mix, blockIdx.x);','''#ifdef M5N_FUSED_ROWS
    if (blockIdx.x < ka->m) return compact_rows(ka);
#else
    if (blockIdx.x < ka->m) return mix_row(*(const AllreduceKA*)&ka->ar, *(const WriteMixKA*)&ka->mix, blockIdx.x);
#endif''')
changes[d+'vj_m5n_compact.hip']=s
s=load(t+'vj_m5n_engine.cpp')
s=s.replace('vjhsa::Kernel row_mix, recent;', 'vjhsa::Kernel row_mix, recent, row_down[2];')
s=s.replace('            s.fuse8[i] = K(i ? "vj_m5n_down8" : "vj_m5n_down4", "vj_m5n_compact_down");','''            s.fuse8[i] = K(i ? "vj_m5n_down8" : "vj_m5n_down4", "vj_m5n_compact_down");
#ifdef M5N_FUSED_ROWS
            s.row_down[i] = K(i ? "vj_m5n_rowdown8" : "vj_m5n_rowdown4", "vj_m5n_compact_down");
#endif''')
s=s.replace('    // exchange_overlapped for the rows of a fast verify step. The update\'s cells are those of vj_m5n_ar_mix_m.', '    // The compact expert and update workgroups share one dispatch.')
s=s.replace('        const uint32_t up_rg = 8, items = mk::item_capacity(M), l_mix = mix_layout(M), l_lat = lat_layout(M);','''        // The row transfer uses the same pooled width, alternating banks and
        // full epoch as standalone row_mix. Keep the latent layout separate.
#ifdef M5N_FUSED_ROWS
        const bool rows_down = kCompact && lanes > 1 && M >= 9 && M <= vm::kLaneMaxRows && fast_m() && cells && half && merged();
#else
        constexpr bool rows_down = false;
#endif
        const uint32_t up_rg = 8, items = mk::item_capacity(M), l_lat = lat_layout(M);
        const uint32_t l_mix = rows_down ? kLaneCellClasses + M - 9 : mix_layout(M);''')
s=s.replace('            s.q.dispatch(s.fuse8[M > 17], a, true, M + items * (vm::kLatentDim / 256), 1, 1, 1024, 0, ar_system);','''            const auto& down = rows_down ? s.row_down[M > 17] : s.fuse8[M > 17];
            s.q.dispatch(down, a, true, M + items * (vm::kLatentDim / 256), 1, 1, 1024, 0, ar_system);''')
assert s.count('rows_down')==4
changes[t+'vj_m5n_engine.cpp']=s
s=load(t+'build_engine.sh')
s=s.replace('    for name in row_mix up4 up8 down4 down8 gridf8','''    row_down=
    if [ "${M5N_FUSED_ROWS:-0}" = 1 ]; then
        row_down="rowdown4 rowdown8"
        long_flag="$long_flag -DM5N_FUSED_ROWS"
    fi
    for name in row_mix up4 up8 down4 down8 $row_down gridf8''')
s=s.replace('            down*) k=compact;', '''            rowdown*) k=compact; flags="$flags -DM5N_GROUP=${name#rowdown} -DM5N_FUSED_ROWS";;
            down*) k=compact;''')
changes[t+'build_engine.sh']=s
patch=''
for fn,s in changes.items():
 new=fn.endswith('vj_m5n_row_mix.hiph')
 base='' if new else load(fn)
 path=dst/fn
 path.parent.mkdir(parents=True,exist_ok=True)
 path.write_text(s)
 patch+='diff --git a/'+fn+' b/'+fn+'\n'
 if new:patch+='new file mode 100644\n'
 patch+=''.join(difflib.unified_diff(base.splitlines(True),s.splitlines(True),fromfile='/dev/null' if new else 'a/'+fn,tofile='b/'+fn))
Path('fused.patch').write_text(patch)
