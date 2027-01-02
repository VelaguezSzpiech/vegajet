from pathlib import Path
src=Path('portable.py').read_text()
src=src.replace("dst=Path('src')","dst=Path('pair-src')")
a=src.index("patch=''")
insert="""s=Path('pairrows.hip').read_text()
i=s.index('static_assert');j=s.index('__device__ static __forceinline__ void compact_rows',i)
s=s[:i]+'#include "ops/kernels/m5n/vj_m5n_row_mix.hiph"\\n'+s[j:].replace('!fetch(', '!row_fp16::fetch(')
s=s.replace('// Keep the mix prefix and every AQL packet intact. Budget two 16-wave WGs per CU.', '// Two 16-wave workgroups can reside on each CU with 32 VGPR.')
changes[d+'vj_m5n_pairrows.hip']=s
s=changes[t+'build_engine.sh']
s=s.replace('rowdown*) k=compact; flags="$flags -DM5N_GROUP=${name#rowdown} -DM5N_FUSED_ROWS";;', 'rowdown*) k=pairrows; flags="$flags -DM5N_PACKED -std=c++20";;')
changes[t+'build_engine.sh']=s
"""
src=src[:a]+insert+src[a:]
src=src.replace("new=fn.endswith('vj_m5n_row_mix.hiph')","new=fn.endswith(('vj_m5n_row_mix.hiph','vj_m5n_pairrows.hip'))")
src=src.replace("Path('fused.patch')","Path('paired.patch')")
# Use the row helper only, do not include an unused conditional in compact.
src=src.replace("changes[d+'vj_m5n_compact.hip']=s","")
# Use one module with both group layouts.
src=src.replace('row_down="rowdown4 rowdown8"', 'row_down="rowdown"')
src=src.replace('s.row_down[i] = K(i ? "vj_m5n_rowdown8" : "vj_m5n_rowdown4", "vj_m5n_compact_down");', 'if (!i) s.row_down = K("vj_m5n_rowdown", "vj_m5n_compact_down");')
src=src.replace('recent, row_down[2];','recent, row_down;').replace('s.row_down[M > 17]', 's.row_down')
exec(src)
