from pathlib import Path
w=Path('work')
v=[(h,g,s) for h,g in ((8,16),(4,16),(4,8),(8,8)) for s in (0,1)]
with (w/'sweep3.hip').open('w') as f, (w/'dispatch3.inc').open('w') as d:
 f.write('#include "ops/kernels/q4/vj_q4_attn.hip"\n#include "values3.inc"\n')
 for h,g,s in v:
    name=f'vj_q4_fixed_{h}_{g}_{s}'
    f.write(f'extern "C" __global__ __launch_bounds__({64*g}) void {name}(AttnSplitKA ka) {{fixed_values_body<{h},{g},{s}>(ka);}}\n')
    d.write(f'RUN({name},{32//h},{64*g})\n')
