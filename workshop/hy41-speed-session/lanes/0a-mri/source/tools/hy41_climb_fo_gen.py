# SPDX-License-Identifier: AGPL-3.0-only
import sys
from pathlib import Path
v=sys.argv[1];k=int(v[1]);o=int(v[2:]); s=Path('ops/kernels/vj_hy41_rows.hip').read_text()
s=''.join(line for line in s.splitlines(True) if not line.startswith('KERNEL(') or line.startswith('KERNEL(vj_hy41_rows_lane8_k,'))
start=s.index('    const uint32_t e0',s.index('void rows_lane('));end=s.index('    float v[K];',start)
s=s[:start]+'''    constexpr uint32_t si = 0u, fmt = kFmtQ8;
    const uint32_t t = g;
    uint32_t invalid = q8s::uniform((ka->nseg != 1u) | (ka->x_step != STEP) | (ka->fmt[0] != kFmtQ8) | (g >= ka->wg_end[0]));
    asm volatile("" : "+s"(invalid));
    if (invalid) return;
'''+s[end:]
start=s.index('void lane_block(');end=s.index('// Arguments are read',start); a=s[start:end]
if o&1:
 x='    xs[0] = ask<K, 8u, STEP>(xp);\n';a=a.replace(x,'').replace('    float acc[4][K]',x+'    __builtin_amdgcn_sched_barrier(0);\n    float acc[4][K]')
if o&2:
 sc=next(x for x in a.splitlines(True) if 'sc = load16' in x);a=a.replace(sc,'').replace('get(i);\n','get(i);\n'+sc,1)
if o&4:
 a=a.replace('get(i);','get(i ^ 4u);',1)
if o&8:
 a=a.replace('if (h == 1u && (l & 3u) == 3u && l + 5u < 16u) UN for (uint32_t m = 5u; m < 9u; ++m) get(l + m);','if (h == 1u && l < 8u) get(l + 8u);')
s=s[:start]+a+s[end:]
if o>>4:
 s=s.replace('blk = q8s::uniform(threadIdx.x >> 6);',f'blk = q8s::uniform(((threadIdx.x >> 6) + g * {o>>4}u) & 7u);',1)
Path(sys.argv[2]).write_text(s)
