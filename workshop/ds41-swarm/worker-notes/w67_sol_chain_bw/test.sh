#!/bin/bash
set -eu
export VJ_ALLOW_GPU=0 TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
K=${K:-../repo/ops/kernels}
python3 - "$K" <<'PY'
import sys,pathlib
src='vj_ds41_sol_chain.hip'
b=(pathlib.Path(sys.argv[1])/src).read_text()
c=pathlib.Path(src).read_text()
def part(s,start,end):
    p=s.index(start); return s[p:s.index(end,p)]
assert part(b,'// One sincos','} // namespace vjds41trunk_b')==part(c,'// One sincos','} // namespace vjds41trunk_b')
assert part(b,'    const unsigned G =','\n#endif')==part(c,'    const unsigned G =','\n#else')
assert part(b,'        for (int j = 0; j < 4; ++j)\n            dot[j]', '                const float f0')==part(c,'        for (int j = 0; j < 4; ++j)\n            dot[j]', '                // One or two')
assert b[b.index('                float o0, o1, o2, o3;'):] == c[c.index('                float o0, o1, o2, o3;'):]
with open('replay.inc','w') as f:
    print(part(b,'VJ_TB_DEV void sol_chain_quad','// One sincos'),file=f)
    print(part(c,'template<bool Aligned>','\n#endif\n\n// One sincos'),file=f)
    print(part(b,'VJ_TB_DEV void sol_chain_rotate_pair','// 128-thread'),file=f)
    print('void bounds(unsigned wg, unsigned rows, unsigned &lo, unsigned &hi) {',file=f)
    print(part(c,'    const unsigned q_wgs','    if (wg >= q_wgs)').replace('a.rows','rows'),file=f)
    print(part(c,'    const unsigned G =','\n#else').replace('a.rows','rows'),file=f)
    print('lo=g0; hi=g1; }',file=f)
    print('void lookup(unsigned ti, unsigned first, const float* freq, float &f0, float &f1) {',file=f)
    print(part(c,'                const unsigned next =','                using ConstFloat'),file=f)
    print(part(c,'                const float a0 =','                asm volatile'),file=f)
    print(part(c,'                const float f0 = ti','                float o0').replace('const float f','f'),file=f)
    print('}',file=f)
PY
flock /tmp/vj-compile-2.lock nice -n 15 g++ -O2 -ffp-contract=off -std=c++20 -I"$K" oracle.cpp -o oracle
nice -n 15 ./oracle
