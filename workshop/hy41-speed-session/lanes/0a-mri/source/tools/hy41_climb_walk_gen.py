# SPDX-License-Identifier: AGPL-3.0-only
import sys
from pathlib import Path
v=sys.argv[1];o=int(v[2:]);d=Path('ops/kernels');s=(d/'vj_hy41_split_first_walk.hip').read_text();h=(d/'vj_hy41_walk.hiph').read_text().replace('#pragma once','')
special,o=divmod(o,4096)
if o>=128:
 # Keep all peer-producing groups first. Rotate only the shared segment.
 shift=(o//128)*12
 assert 0<shift<196
 s=s.replace('g = q8s::uniform(blockIdx.x), tid',f'raw = q8s::uniform(blockIdx.x), begin = a.s[1].wg_end, end = a.s[2].wg_end, g = raw < begin ? raw : raw + {shift}u < end ? raw + {shift}u : raw + {shift}u - end + begin, tid')
 o%=128
if o%8:
 phase=['','g & 3u','(g & 1u) * 2u','g & 1u','(g >> 1) & 3u','(g >> 2) & 3u','(g >> 3) & 3u','3u'][o%8]
 s=s.replace('tid - p * 192u, part',f'(tid - p * 192u) ^ (({phase}) << 4), part')
if o&8:
 # Reverse independent activation transfers; still land in the original registers.
 h=h.replace('x[r][c] = at16(xr + (c >> 1) * far + (c & 1u) * 16u, at);','x[r][3u-c] = at16(xr + ((3u-c) >> 1) * far + ((3u-c) & 1u) * 16u, at);')
if o&16:
 h=h.replace('q[p] = at16(w, q8_place(t)); sc[p] =','sc[p] =').replace('q8_scale_place(t)); w +=','q8_scale_place(t)); q[p] = at16(w, q8_place(t)); w +=')
if o&32:
 # Start the first weight in each branch before activation loads.
 start=h.index('    UN for (uint32_t r = 0; r < N; ++r) { const uint64_t xr');end=h.index('    const auto xs',start);load=h[start:end];h=h[:start]+h[end:]
 for mark in ['        next(0u);','        uint4 a = at16(w, place()), b;']:
  h=h.replace(mark,mark+'\n        __builtin_amdgcn_sched_barrier(0);\n'+load)
if special:
 assert o&32 and special<=4
 if special&1:
  mark='        uint4 a = at16(w, place()), b;'
  h=h.replace(mark,mark+'\n        b = at16(w + 256u, place());').replace('            b = at16(w + 256u, place());\n','').replace('            half_row(b, 2u);','            half_row(b, 2u);\n            b = at16(w + 256u, place());')
 if special&2:
  h=h.replace('        next(0u);','        next(0u); next(1u);').replace('                next(p ^ 1u);','').replace('                keep<N, PART>(d, part, row, t), row += NB;', '                next(p);\n                keep<N, PART>(d, part, row, t), row += NB;')
 if special==4:
  # The first four activation chunks precede weights, remaining rows follow.
  h=h.replace(load,load.replace('r = 0;', 'r = 1;'))
  h=h.replace('    const auto xs',load.replace('r < N;', 'r < 1u;')+'    const auto xs')
if o&64:
 h=h.replace('uint4 q[2]; uint16_t sc[2];','uint4 q[4]; uint16_t sc[4];').replace('next(0u);','next(0u); next(1u); next(2u);').replace('p < 2u; ++p','p < 4u; ++p').replace('next(p ^ 1u);','next((p + 3u) & 3u);')
Path(sys.argv[2]).write_text(s.replace('#include "ops/kernels/vj_hy41_walk.hiph"',h))
