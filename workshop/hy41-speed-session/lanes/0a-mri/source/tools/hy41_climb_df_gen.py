# SPDX-License-Identifier: AGPL-3.0-only
from pathlib import Path
import sys
s=Path('ops/kernels/vj_hy41_rows_q8s.hiph').read_text().replace('#pragma once','')
def change(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
v=int(sys.argv[1]); assert 0<=v<192 and not v&16, 'direct segment selection caused illegal VGPR to SGPR copies'
change('    if (a.x_step != STEP || seg >= a.nseg || g >= a.wg_end[seg]) return;', '''    uint32_t bad = uint32_t(a.x_step != STEP) | uint32_t(seg >= a.nseg) | uint32_t(g >= a.wg_end[seg])
                 | uint32_t(a.recs != 48u) | uint32_t(a.q != 6u) | uint32_t(a.rem != 0u);
    uint32_t leave;
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(leave) : "v"(bad));
    if (leave != 0u) return;''')
change('if (end == 64u) next(4u);',f'if (end == {16*(1+v%4)}u) next(4u);')
if v&4:
    change('q8s_first(wave, a.q, a.rem)','wave * 6u')
    change('q8s_count(wave, a.q, a.rem)','6u')
    change('uint64_t(t) * a.recs','uint64_t(t) * 48u')
if v&8:
    change('    q8s::Rec a = q8s::load_rec(w);','')
    change('    Two<K, C> xs;', '    q8s::Rec a = q8s::load_rec(w);\n    __builtin_amdgcn_sched_barrier(0);\n    Two<K, C> xs;')
if v&32:
    # Permute the waves in odd groups; retain logical indices through LDS.
    change('wave = q8s::uniform(threadIdx.x >> 6);','wave = (q8s::uniform(threadIdx.x >> 6) + 4u * g) & 7u;')
if v&64:
    change('bool DEEP = K == 1u','bool DEEP = true')
if v&128:
    change('x.b[(c & 1u) ^ 1u] = ask<K, C, STEP>(c + 1u < N || more ? xp + col + C : xp);', 'if (c + 1u < N || more) x.b[(c & 1u) ^ 1u] = ask<K, C, STEP>(xp + col + C);')
s+='''extern "C" __global__ __launch_bounds__(512, 1) __attribute__((amdgpu_num_vgpr(64))) void vj_hy41_draft_q8w8_3v3072(RowsQ8sKA a) { rows_q8s<3u, 8u, 3072u>(a); }\n'''
Path(sys.argv[2]).write_text(s)
