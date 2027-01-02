#!/bin/bash
# pair.sh BUILD POS TAG "DESC OFF" "DESC ON": submits both arms together, so that they run directly after each other
cd /srv/dev/projects/ds41-iq1m/clunlock/work
clear(){ gpuq status | python3 -I -c "
import json,sys
sys.exit(any(j['state']=='waiting' and j['purpose'].startswith(('lane-clmega-','lane-clint-')) for j in json.load(sys.stdin)['jobs']))"; }
free(){ awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo; }
for i in $(seq 1800); do [ $(free) -ge 41 ] && clear && break; sleep 2; done
for a in 0 1; do N=$3-arm$a; [ $a = 0 ] && T="$4" || T="$5"; ./q.sh $1 $2 $a $N "$T" > cards/$N.out 2>&1 & sleep 2; done; wait
tail -n 14 cards/$3-arm0.out cards/$3-arm1.out
