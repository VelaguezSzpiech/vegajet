#!/bin/bash
# sims.sh MODULE   attend at the positions of the engine, card 0: window 22 heads, sparse 11
cd /srv/dev/projects/hy41-flash/split/work/attend; echo "$1 $(sha256sum < /srv/dev-bulk/builds/hy41/split9/at/$1.hsaco | cut -c1-16) simulator $(tail -1 /srv/dev/projects/irongate/sim/VERSIONS | cut -c1-12)"
for k in "${K:-}"; do for a in "0 0 22" "0 320 22" "0 1536 22" "0 992 22" "1 0 11" "1 320 11" "1 1856 11"; do PYTHONDONTWRITEBYTECODE=1 ../../../sim.sh timeout 1200 python3 sim.py $1 $([ ${a:0:1} = 1 ] && echo s || echo w)$k $a 2>&1 | tail -2; done; done; echo DONE
