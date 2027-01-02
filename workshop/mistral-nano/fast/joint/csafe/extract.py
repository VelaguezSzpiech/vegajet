#!/usr/bin/env python3
# Emit test-only includes from production source. Fail on changed extraction anchors.
from pathlib import Path
import sys
P=Path(sys.argv[1]); d=Path('ops/kernels/m5n')
def section(s, start, end):
    a=s.index(start)
    return s[a:s.index(end,a)]

dev=(P/d/'m5n_dev.hiph').read_text()
moe=(P/d/'vj_m5n_moe_body.hiph').read_text()
helpers=section(dev,'static inline uint32_t perm8','#else')+section(dev,'__device__ __forceinline__ uint32_t e2m1_twice','#endif')
helpers+=section(moe,'__device__ __forceinline__ float expert_scale','\n')+'\n'
Path('tmp/helpers.inc').write_text(helpers)
for name,root in [('stock',P),('candidate',Path('.'))]:
    s=(root/d/'vj_m5n_compact.hip').read_text()
    strip=section(s,'#define UP 0','#define VJ_GEMV_ROWS')
    product=section(s,'struct Acts {','#if UP\nextern')
    asm='asm("v_mul_u32_u24 %0, %1, %2" : "=v"(off0) : "v"(row), "s"(cols));'
    assert product.count(asm)==(2 if name=="candidate" else 1)
    product=product.replace(asm,'off0 = __umul24(row, cols);')
    dispatch=s[s.index('    const unsigned tiles = UP'):].rstrip()
    assert dispatch.endswith('}\n#endif')
    dispatch=dispatch[:-len('\n#endif')]
    # Run every producer first, then all consumers. No writes in phase 2.
    start='    for (unsigned t = w; t < capacity; t += BLOCK / 64) {'
    sync='    __syncthreads();\n    float acc[M5N_GROUP]'
    assert dispatch.count(start)==dispatch.count(sync)==1
    dispatch=dispatch.replace(start,'    if (load) {\n'+start).replace(sync,'    return; }\n    float acc[M5N_GROUP]')
    text=("#define M5N_EMU 1\n" if name=="candidate" else "")+strip+product+'void thread_body(const m5n::DownArgs& arg,unsigned work,bool load) {\n'+dispatch+'\n#undef UP\n#undef BLOCK\n#undef STRIP\n'
    Path('tmp/'+name+'.inc').write_text(text)
