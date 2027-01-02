# SPDX-License-Identifier: AGPL-3.0-only
"""Specialize only the W=16 verifier projection; all other source remains intact."""
from pathlib import Path
import sys
s=Path('ops/kernels/vj_hy41_rows.hip').read_text()
# seg is derived from group number only. Force a scalar guard before the barrier
# also for the other three q8s instantiations in the same code object.
s=s.replace('if (a.x_step != STEP || seg >= a.nseg || g >= a.wg_end[seg]) return;', '''uint32_t bad = uint32_t(a.x_step != STEP) | uint32_t(seg >= a.nseg) | uint32_t(g >= a.wg_end[seg]);
    uint32_t leave;
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(leave) : "v"(bad));
    if (leave != 0u) return;''')
a=s.index('template <uint32_t K, uint32_t C, uint32_t STEP, class F>')
b=s.index('__device__ __forceinline__ uint4 load16',a)
t=s[a:b].replace('record','window_record').replace('rows64k','window64k').replace('rows_q8s','window_q8s')
variant=int(sys.argv[1]); k=int(sys.argv[2])
def change(old,new):
    global t
    assert t.count(old)==1,old
    t=t.replace(old,new)
if 40<=variant<=46 or 50<=variant<=56:
    # Apply the scheduling masks on top of the best early scale loads.
    piece=2 if variant<50 else 1
    change('if (end == 64u) next(4u);',f'if (end == {piece*16}u) next(4u);')
    variant=4+variant%10
if variant in (1,2):
    change('C = K <= 2u ? 16u : 8u;',f'C = {4*variant}u;')
elif variant==3:
    change('bool DEEP = K == 1u','bool DEEP = true')
elif 4<=variant<=10:
    # Remove subsets of scheduling boundaries only in window_record.
    fields=t.split('__builtin_amdgcn_sched_barrier(0);'); assert len(fields)==6
    t=fields[0]+''.join(('' if ((variant-3)>>i)&1 else '__builtin_amdgcn_sched_barrier(0);')+val for i,val in enumerate(fields[1:]))
elif 11<=variant<=14:
    change('if (end == 64u) next(4u);',f'if (end == {(variant-10)*16}u) next(4u);')
elif 15<=variant<=18:
    # Issue refills in pairs or a full burst after last use of their registers.
    old='if (end % 16u == 0u) next(end / 16u - 1u);'
    groups={15:[[0,1],[2,3]],16:[[0,1,2,3]],17:[[0],[1,2,3]],18:[[0,1,2],[3]]}[variant]
    change(old,'\n        '.join(f'if (end == {(g[-1]+1)*16}u) {{ '+''.join(f'next({j}u); ' for j in g)+'}' for g in groups))
elif 20<=variant<=25:
    # Cyclic physical-to-logical wave mapping; subranges and LDS reduction unchanged.
    shift=(1,2,3,4,6,8)[variant-20]
    change('wave = q8s::uniform(threadIdx.x >> 6);',f'wave = (q8s::uniform(threadIdx.x >> 6) + {shift}u) & 15u;')
elif 90<=variant<=105:
    begin=t.index('    const uint32_t seg ='); stop=t.index('    uint32_t leave;',begin)
    t=t[:begin]+'''    constexpr uint32_t seg = 0u;
    uint32_t bad = uint32_t(a.x_step != STEP) | uint32_t(a.nseg != 1u) | uint32_t(g >= a.wg_end[0]);
'''+t[stop:]
    change('const uint32_t t = g - (seg == 0u ? 0u : a.wg_end[seg - 1u]),','const uint32_t t = g,')
    mode=variant-90
    piece=1+mode%4
    change('if (end == 64u) next(4u);',f'if (end == {piece*16}u) next(4u);')
    if mode&4:
        change('    q8s::Rec a = q8s::load_rec(w);','')
        change('    Two<K, C> xs;', '    q8s::Rec a = q8s::load_rec(w);\n    __builtin_amdgcn_sched_barrier(0);\n    Two<K, C> xs;')
    if mode&8:
        change('    if (n == 0u) return;', '    if (n == 0u) return;\n    __builtin_assume(n <= 6u);')
        change('uint32_t(a.nseg != 1u)', 'uint32_t(a.nseg != 1u) | uint32_t(a.q > 5u)')
elif 70<=variant<=85:
    piece=2 if k==4 else 1
    change('if (end == 64u) next(4u);',f'if (end == {piece*16}u) next(4u);')
    if variant<78:
        shift=(1,2,3,4,5,6,7,8)[variant-70]
        change('wave = q8s::uniform(threadIdx.x >> 6);', f'wave = (q8s::uniform(threadIdx.x >> 6) + g * {shift}u) & 15u;')
    else:
        stride=(5,7,11,13,17,19,23,25)[variant-78]
        assert len({g*stride%48 for g in range(48)})==48
        change('const uint32_t g = q8s::uniform(blockIdx.x);',f'const uint32_t g = (q8s::uniform(blockIdx.x) * {stride}u) % 48u;')
elif 60<=variant<=67:
    piece=2 if k==4 else 1
    change('if (end == 64u) next(4u);',f'if (end == {piece*16}u) next(4u);')
    B=2<<(variant%4)
    change('__shared__ float part[W * 64u * K];',f'__shared__ __attribute__((aligned(16))) float part[W * 64u * K];\n    constexpr uint32_t B = {B}u;')
    change('part[(r * W + wave) * 64u + lane]', 'part[(r * W + wave / B * B) * 64u + lane * B + wave % B]')
    change('const uint32_t at = wave * W * 64u + lane;', 'const uint32_t at = wave * W * 64u + lane * B;')
    change('part[at + j * 64u]', 'part[at + (j / B) * (B * 64u) + j % B]')
    if variant>=64:
        begin=t.index('    float s = part[at];'); stop=t.index('    gp<float>(a.y',begin)
        t=t[:begin]+'''    float partial[W];
    UN for (uint32_t j = 0u; j < W; ++j) partial[j] = part[at + (j / B) * (B * 64u) + j % B];
    __builtin_amdgcn_sched_barrier(0);
    float s = partial[0];
    UN for (uint32_t j = 1u; j < W; ++j) s += partial[j];
'''+t[stop:]
    for r in range(k):
        indices={(16*r+j//B*B)*64+l*B+j%B for l in range(64) for j in range(16)}
        assert indices==set(range(r*1024,(r+1)*1024))
elif 30<=variant<=34:
    # Hold the complete following record, including the scale. Full burst at
    # the loop entrance or at a chosen point while the previous record runs.
    start=t.index('            window_record<K, C, STEP>(a, xs, xp, true, v,')
    stop=t.index('            w += kQ8sRec;',start)
    if variant==30:
        body='''            const auto future = q8s::load_rec(w + kQ8sRec);
            __builtin_amdgcn_sched_barrier(0);
            window_record<K, C, STEP>(a, xs, xp, true, v, [](uint32_t) {});
            a = future;
'''
    else:
        body=f'''            q8s::Rec future;
            window_record<K, C, STEP>(a, xs, xp, true, v, [&](uint32_t i) {{
                if (i == {variant-31}u) future = q8s::load_rec(w + kQ8sRec);
            }});
            a = future;
'''
    t=t[:start]+body+t[stop:]
else: raise ValueError(variant)
s=s[:b]+t+s[b:]; s=s.replace('rows_q8s<VJ_HY_K, 16u,','window_q8s<VJ_HY_K, 16u,')
if variant>=70:
    s='\n'.join(line for line in s.splitlines() if not line.startswith('KERNEL(') or line.startswith('KERNEL(vj_hy41_rows_q8s16_k,'))+'\n'
Path(sys.argv[3]).write_text(s)
