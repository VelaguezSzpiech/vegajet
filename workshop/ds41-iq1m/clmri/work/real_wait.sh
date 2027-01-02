#!/bin/bash
# waits until no combined clmega/clint three-card run is queued, then submits real.sh; retries only on card.sh refusal (rc=5)
W=/srv/dev/projects/ds41-iq1m/clmri/work
for i in $(seq 1 360); do
  if ! gpuq status | python3 -I -c "
import json,sys
sys.exit(not any(j['state']=='waiting' and j['purpose'].startswith(('lane-clmega-','lane-clint-')) for j in json.load(sys.stdin)['jobs']))"; then
    bash $W/real.sh g2 real2 > $W/real/real2.out 2>&1
    grep -q 'rc=5' $W/real/real2.out || break
  fi
  sleep 30
done
cat $W/real/real2.out | cut -c1-260
