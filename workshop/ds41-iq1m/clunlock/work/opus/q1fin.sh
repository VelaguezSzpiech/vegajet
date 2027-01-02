#!/bin/bash
# q1fin.sh: Q1_0 row kernel against gu_m6z, whole output buffer (36 x 1,024, zeroed before) bit for bit: real layers, then mixed routings and widths up to 1,024
cd "$(dirname "$0")"; export SIM_WORKERS=${W:-3} SIM_MEM_GB=4; cp q1b.hsaco q1_final.hsaco; { python3 -c "import sys; sys.path.insert(0,'simb75'); import card; print('simulator',card.version())"; sha256sum q1_final.hsaco q1_old.hsaco
one() { l=$1; g=$2; [ -n "$g" ] && export GMIX=$g; rm -f sim/qa.bin sim/qb.bin
 OUT=$PWD/sim/qa.bin nice -n17 python3 simb75/record.py --summary sim/q1_old_$l$g.json --out sim/qa.jsonl -- ./q1_probe q1_old.hsaco vj_ds41_iq1m_gu_m6z_f32_q1_0 0 0 256 fix/L$l.bin 2>&1 | grep -E "FAIL|rror|^mix"
 OUT=$PWD/sim/qb.bin nice -n17 python3 simb75/record.py --summary sim/q1_new_$l$g.json --out sim/qb.jsonl -- ./q1_probe q1_final.hsaco vj_ds41_iq1m_gu_rows_f32_q1_0 999 1 1024 fix/L$l.bin 2>&1 | grep -E "FAIL|rror"
 python3 - $l "$g" <<'P'
import sys,json,numpy as np
l,g=sys.argv[1:]; a,b=(np.fromfile(f'sim/q{x}.bin','u4') for x in 'ab'); u=[sum(v['us'] for v in json.load(open(f'sim/q1_{n}_{l}{g}.json'))['kernels'].values()) for n in ('old','new')]
print('PASS' if (a==b).all() and np.isfinite(a.view('f4')).all() and (a!=0).sum()>5000 else 'FAIL',f'real=1 bitEq={int((a==b).all())} layer={l} mix={g or 0} rows=6 differing={int((a!=b).sum())} nonzero={int((a!=0).sum())} old={u[0]:.1f} new={u[1]:.1f} us')
P
}
for l in 4 20 30 0; do one $l; done; for g in 1 2 3 5 100 101 102 103 200; do one 4 $g; done; echo DONE; } > q1fin.log 2>&1
