#!/bin/bash
# gufin.sh: row-layout gate/up against today's pair of kernels, real layers, all 36 x 768 outputs compared bit for bit, one simulator version
cd "$(dirname "$0")"; export SIM_WORKERS=3; { python3 -c "import sys; sys.path.insert(0,'simnew'); import card; print('simulator',card.version())"; sha256sum sim/gfin/gur.hsaco sim/gold/*gu*.hsaco
for l in 7 10 11 26 38; do rm -f sim/ga.bin sim/gb.bin
 OUT=$PWD/sim/ga.bin nice -n17 python3 simnew/record.py --summary sim/gu_old_$l.json --out sim/ga.jsonl -- $PWD/gu_probe $PWD/sim/gold $PWD/fix/L$l.bin 2>&1 | grep -E "FAILED|rror"
 OUT=$PWD/sim/gb.bin GR=120 BL=768 nice -n17 python3 simnew/record.py --summary sim/gu_new_$l.json --out sim/gb.jsonl -- $PWD/gur_probe $PWD/sim/gfin $PWD/fix/L$l.bin 2>&1 | grep -E "FAILED|rror"
 python3 - $l <<'P'
import sys,json,numpy as np
l=sys.argv[1]; a,b=(np.fromfile(f'sim/g{x}.bin','u4').reshape(36,1024)[:,:768] for x in 'ab'); f=a.view('f4'); u=[{k:v['us'] for k,v in json.load(open(f'sim/gu_{n}_{l}.json'))['kernels'].items()} for n in ('old','new')]
ok=(a==b).all() and np.isfinite(f).all() and (f!=0).mean()>.9
print('PASS' if ok else 'FAIL',f'real=1 bitEq={int((a==b).all())} layer={l} rows=6 differing={int((a!=b).sum())} old={sum(u[0].values()):.1f} new={sum(u[1].values()):.1f} us',u)
P
done; echo DONE; } > gufin.log 2>&1
