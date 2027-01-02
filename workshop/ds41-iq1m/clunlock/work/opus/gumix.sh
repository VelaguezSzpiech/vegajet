#!/bin/bash
# gumix.sh: mixed gate/up routings, new against old, whole output buffer (36 x 1024, zeroed before) bit for bit
cd "$(dirname "$0")"; export SIM_WORKERS=3; for g in ${SEEDS:-1 2 3 4 5 6 7 8 9}; do export GMIX=$g; rm -f sim/ma.bin sim/mb.bin
OUT=$PWD/sim/ma.bin nice -n17 python3 simnew/record.py --summary sim/ma.json --out sim/ma.jsonl -- $PWD/gu_probe $PWD/sim/gold $PWD/fix/L7.bin 2>&1 | grep -E "FAILED|rror|^mix"
OUT=$PWD/sim/mb.bin GR=120 BL=768 nice -n17 python3 simnew/record.py --summary sim/mb.json --out sim/mb.jsonl -- $PWD/gur_probe $PWD/sim/gfin $PWD/fix/L7.bin 2>&1 | grep -E "FAILED|rror"
python3 -c "
import numpy as np,json
a,b=(np.fromfile(f'sim/m{x}.bin','u4') for x in 'ab'); u=[sum(v['us'] for v in json.load(open(f'sim/m{x}.json'))['kernels'].values()) for x in 'ab']
print('PASS' if (a==b).all() and a.any() else 'FAIL', 'mix $g different',int((a!=b).sum()),'old %.1f new %.1f'%tuple(u))"; done > gumix.log 2>&1; echo DONE >> gumix.log
