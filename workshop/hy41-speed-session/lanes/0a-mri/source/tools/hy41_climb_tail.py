# SPDX-License-Identifier: AGPL-3.0-only
"""Private source experiments on the down verifier, no change to default kernel."""
from pathlib import Path
import sys
src=Path('ops/kernels/vj_hy41_down_rows.hip').read_text()
def replace(key,value):
    global src
    assert src.count(key)==1,key
    src=src.replace(key,value)

def retain(mode):
    global src
    first=src.index('    const DrPlan pl = dr_plan(*(const volatile')
    last=src.index('    if (wave == 0u && lane2 < 2u)',first)
    if mode==1:
        replace('uint32_t last[2];','uint32_t last[2], interval[3];')
        replace('    const auto task =', '''    if (tid == 0u) m.interval[0] = strip, m.interval[1] = at;
    if (tid == 64u * (kDrWaves - 1u)) m.interval[2] = end;
    const auto task =''')
        first=src.index('    const DrPlan pl = dr_plan(*(const volatile')
        last=src.index('    if (wave == 0u && lane2 < 2u)',first)
        src=src[:first]+'''    const uint32_t s0 = uni(m.interval[0]), A = uni(m.interval[1]), B = uni(m.interval[2]);
'''+src[last:]
    else:
        src=src[:first]+src[last:]
        if mode==2:
            replace('    const auto task =', '''    const DrPlan plan0 = dr_plan(counts, VJ_HY_FMT);
    const DrAt start0 = dr_at(plan0, g * kDrTeams);
    const uint32_t s0 = uni(start0.strip), A = uni(s0 * N + start0.in), B = uni(dr_first(plan0, (g + 1u) * kDrTeams));
    const auto task =''')
        else:
            replace('    const auto task =', '''    const uint32_t s0 = uni(g * kDrTeams / kDrPart1);
    const DrPlan plan0 = dr_plan(counts, VJ_HY_FMT);
    const uint32_t A = uni(dr_first(plan0, g * kDrTeams)), B = uni(dr_first(plan0, (g + 1u) * kDrTeams));
    const auto task =''')

def permute(mult):
    assert mult%2==1
    replace('q[i] = p[i * 64u];',f'q[(i * {mult}u) & 31u] = p[((i * {mult}u) & 31u) * 64u];')
    replace('const auto p = gp<const float>(ka->part)', 'const auto p = gp<const volatile float>(ka->part)')

def ahead(when):
    replace('if (i == 0u) r.nh = rd<uint2>',f'if (i == {when}u) r.nh = rd<uint2>')

def broadcast():
    replace('uint64_t after, X16& cur, Lds tab, F ahead)',
            'uint64_t after, X16& cur, Lds tab, uint32_t boosts, F ahead)')
    replace('    const uint64_t boost = ka->boost;\n','')
    replace('*reinterpret_cast<const volatile __attribute__((address_space(4))) uint32_t*>(boost + ((t.pos >> (8u * j)) & 63u) * 4u)',
            'lane_of(boosts, (t.pos >> (8u * j)) & 63u)')
    replace('    uint2 ent = {0u, 0u};', '''    uint32_t boosts = 0;
    if (lane < 16u * k.rows) boosts = rd<uint32_t>(gp<const uint8_t>(k.boost), lane * 4u);
    uint2 ent = {0u, 0u};''')
    replace('after, cur, tab, [&](uint32_t i)', 'after, cur, tab, boosts, [&](uint32_t i)')

for v in sys.argv[1].split('0'):
    if v=='11':
        broadcast()
        continue
    i=int(v)
    if i<=3: retain(i)
    elif i<=6: permute((3,9,17)[i-4])
    else: ahead(i-6)
Path(sys.argv[2]).write_text(src)
