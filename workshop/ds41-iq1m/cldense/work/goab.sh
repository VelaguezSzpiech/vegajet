#!/bin/bash
# waits until no combined run of clmega/clint is queued, then starts the paired run (card.sh gives them priority)
cd "$(dirname "$0")"
busy(){ gpuq status 2>/dev/null | python3 -I -c "
import json,sys
sys.exit(0 if any(j.get('state') in('waiting','running') and j.get('purpose','').startswith(('lane-clmega','lane-clint')) for j in json.load(sys.stdin)['jobs']) else 1)"; }
for i in $(seq 240); do busy || break; sleep 30; done
bash run2.sh p8-ab 16,1200 > p8/p8-ab.log 2>&1; echo "rc=$?" >> p8/p8-ab.log; tail -3 p8/p8-ab.log
