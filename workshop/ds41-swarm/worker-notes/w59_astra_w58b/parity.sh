#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export VJ_ALLOW_GPU=0 MAKEFLAGS=-j2 TMPDIR="$PWD" PYTHONDONTWRITEBYTECODE=1
python3 - <<'PY'
from pathlib import Path
def extract(path,lo,hi):
    s=Path(path).read_text()
    return s[s.index(lo):s.index(hi,s.index(lo))]
d=extract('dual59.hiph','VJ_TB_DEV float sol_dual_lane_fast','#ifdef VJ_SOL_DUAL_CHAIN')
c=extract('chain59.hiph','VJ_TB_DEV void sol_chain_quad','// One sincos')
s=extract('../repo/tests/test_ds41_raw_sol_v2_cpu.cpp','void streams(', '// The final 34')
s=s.replace('void streams(', 'void derived_streams(').replace('sol_dual_lane(', 'sol_dual_lane_fast(').replace('row + i, j);','row + i, j, nb);').replace('~3u, j, q);','~3u, j, nb, q);')
Path('lanes.inc').write_text('namespace { using namespace vjds41trunk_b;\ninline unsigned __umul24(unsigned a,unsigned b){REQUIRE((a|b)<(1u<<24));return a*b;}\n'+d+c+s+'}\n')
w=extract('pair59.hiph','        const unsigned row =','        r0 = tb_half_sum(')
Path('woa.inc').write_text(w.replace('__builtin_amdgcn_sched_barrier(0);','(void)0;'))
PY
nice -n 15 bash ../bin/flock_wrap.sh /usr/bin/g++ -std=c++20 -O2 -ffp-contract=off -ffunction-sections -fdata-sections -Wl,--gc-sections -I../repo -I../repo/include -I../repo/ops/kernels parity.cpp -o parity_cpu
nice -n 15 ./parity_cpu
