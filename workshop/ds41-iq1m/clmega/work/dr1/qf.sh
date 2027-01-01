#!/bin/bash
# qf.sh LAYER V...: like q.sh with cold instruction fetch (245 cycles per new 64-byte line)
cd "$(dirname "$0")"; L=$1; shift; export SIM_PAR='{"fetch": 245}'
printf '%s\n' "$@" | xargs -P2 -I{} bash -c 'BLK=512 W=2 ./sim.sh {} '$L' > wf_{}_'$L'.txt; tail -2 wf_{}_'$L'.txt; echo {} P$(grep -c PASS wf_{}_'$L'.txt)'
