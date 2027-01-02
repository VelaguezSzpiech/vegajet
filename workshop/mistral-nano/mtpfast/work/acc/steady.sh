#!/bin/bash
# starts the training only after dfly2-engine has really run (15 s or more on the cards) and has left; then steady, 4 threads on cores 8-11
cd /srv/dev-bulk/builds/m5n/mtpfast/work/acc; n=0
while :; do
  s=$(gpuq status 2>/dev/null | python3 -c "
import json,sys
print('ok'); [print(j['state'],j.get('purpose','')) for j in json.load(sys.stdin)['jobs']]" 2>/dev/null)
  if echo "$s" | grep -q '^\(reserved\|running\) dfly2-engine'; then n=$((n+1)); elif [ -n "$s" ]; then [ $n -ge 5 ] && break; n=0; fi; sleep 3
done
date +"started %T"
TH=4 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 nice -n 19 taskset -c 8-11 $HOME/venvs/hfconvert/bin/python -u train.py 1 1e-4 /srv/ai/work/m5n-scratch/t_full.pt > full.log 2>&1; echo "rc=$?"
date +"ended %T"; grep -v '^step' full.log
