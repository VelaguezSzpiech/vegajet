#!/bin/bash
cd /srv/dev/projects/hy41-flash/decode3/work/verify; E=/srv/dev-bulk/builds/hy41/decode3/en3k
for k in 4 2 3; do for c in 1 0 2; do ../../../sim.sh timeout 1500 python3 -B simall.py $E/new-c$c-k$k.txt /srv/dev-bulk/builds/hy41/decode3/hand-en3k/mod $c sim-c$c-k$k.json; done; done
