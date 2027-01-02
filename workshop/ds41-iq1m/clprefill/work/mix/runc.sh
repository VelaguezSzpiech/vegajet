#!/bin/bash
# As run.sh, with the private simulator simc (same model, plain instruction rows stored as one event). First the check on the middle waves, then the big ones.
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export REAL=1 SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=5
for j in q1_0:2:-midc q1_0:1:-big iq1s:1:-big; do IFS=: read f w T <<< $j
 SUMMARY=$PWD/mix/sim-$f$T.json WAVES=$w ONLY=$f systemd-run --user --scope -q -p MemoryMax=5500M -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /usr/bin/time -f "peak %M KB" simc/forecast mix/mix3 pre29/mod > mix/sim-$f$T.log 2>&1
 grep -hE "MEASURED|mix (PASS|FAIL)|peak" mix/sim-$f$T.log; done
python3 - <<'P'
import json
a,b=(json.load(open('mix/sim-q1_0-%s.json'%k)) for k in('mid','midc'))
for k,v in b['kernels'].items():
    if 'tile' in k: print(k,a['kernels'][k]['us'],v['us'],'SAME' if a['kernels'][k]['us']==v['us'] else 'DIFFERENT')
print(a['model'],b['model'])
P
