# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import sys
v=sys.argv[1];k=int(v[1]); opt=int(v[2:]); s=Path('ops/kernels/vj_hy41_rmi.hip').read_text().split('// One row: arguments')[0]
s+=f'RM_K(vj_hy41_rmi_in4_k{k}, 1024, 48, RmInKA) '+'{ rmi_in_pairs<'+str(k)+'u>(args); }\n'
s=s.replace('if (q8s::first_lane(uint32_t(g >= e2) | uint32_t(seg >= a.nseg) | uint32_t(a.nseg > 3u))) return;', '''uint32_t invalid = q8s::uniform(uint32_t(g >= e2) | uint32_t(seg >= a.nseg) | uint32_t(a.nseg > 3u));
    asm volatile("" : "+s"(invalid));
    if (invalid != 0u) return;''')
if 512<=opt<1024:
 assert k>2
 # Place the second pair's three-record spans at another phase than the first.
 phase=1+((opt-512)>>5)
 s=s.replace('wave = q8s::uniform(threadIdx.x >> 6), e0',f'wave = q8s::uniform(((threadIdx.x >> 6) + g * 2u + blockIdx.y * {phase}u) & 15u), e0')
 opt&=31
if opt>=1024:
 # Stage-major: four ready waves of each LDS handoff go to four SIMDs.
 layout,opt=divmod(opt,1024)
 logical=['','((phys & 3u) * 4u + (phys >> 2))','(phys ^ (phys >> 2))','((phys & 12u) | ((phys + (phys >> 2)) & 3u))','(((phys & 3u) * 4u + (phys >> 2)) ^ 3u)'][layout]
 s=s.replace('wave = q8s::uniform(threadIdx.x >> 6), e0',f'phys = q8s::uniform(threadIdx.x >> 6), wave = {logical}, e0')
if k>2 and opt&1:
 # Paired reads adjacent in issue order. wg_end[2] is a sentinel on window layers.
 s=s.replace('void rmi_in(const RmInKA& k, float* part, uint32_t from = 0u)','void rmi_in(const RmInKA& k, float* part, uint32_t from, uint32_t tile)').replace('g = q8s::uniform(blockIdx.x), lane','g = q8s::uniform(tile), lane')
 s=s.replace('const uint32_t y = q8s::uniform(blockIdx.y),','const uint32_t count = args.a.in.nseg==2 ? args.a.in.wg_end[1] : args.a.in.wg_end[2], id = blockIdx.x + blockIdx.y * count, y = q8s::uniform(id & 1u),',1).replace('rmi_in<2u, 16u>(k, part, from);','rmi_in<2u, 16u>(k, part, from, id >> 1);')
if opt&2:
 x='    xs.b[0] = ask<K, C, STEP>(xp);\n';s=s.replace(x,'').replace('    UN for (uint32_t i = 0; i < R; ++i) {',x+'    __builtin_amdgcn_sched_barrier(0);\n    UN for (uint32_t i = 0; i < R; ++i) {',1)
if opt&4:s=s.replace('K <= 2u ? 16u : 8u','8u')
if opt&8:s=s.replace('48u / W > 1u ? 2u','48u / W > 1u ? 1u')
if opt&16:
 # The old scale must stay live until s[i] has consumed it.
 s=s.replace('if (c + 1u == N) s[i] = rec.s;', 'if (c == 0u) s[i] = rec.s;').replace('if (end == 64u) q8s::refill', 'if (end == 16u) q8s::refill')
if opt&32:
 s=s.replace('wave = q8s::uniform(threadIdx.x >> 6), e0',f'wave = q8s::uniform(((threadIdx.x >> 6) + g * {(opt>>6)+1}u) & 15u), e0')
Path(sys.argv[2]).write_text(s)
