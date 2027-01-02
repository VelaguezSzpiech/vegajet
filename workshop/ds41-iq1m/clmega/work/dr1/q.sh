#!/bin/bash
# q.sh LAYER V...: simulations one after another in pairs, 512 lanes
cd "$(dirname "$0")"; L=$1; shift
printf '%s\n' "$@" | xargs -P2 -I{} bash -c 'BLK=${B:-512} W=2 ./sim.sh {} '$L' > w_{}_'$L'.txt; echo {} L'$L' $(grep down_ w_{}_'$L'.txt | grep us\\\|60 | tail -2 | cut -c1-80) P$(grep -c PASS w_{}_'$L'.txt)'
