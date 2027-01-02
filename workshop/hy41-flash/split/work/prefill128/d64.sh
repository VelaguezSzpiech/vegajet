#!/bin/bash
# d64.sh   second round with the pieces of 64 rows: bits, replay 64, layer check small and real at 64
cd /srv/dev/projects/hy41-flash/split/work/prefill128; O=/srv/dev-bulk/builds/hy41/split9/p128/dense
../../../sim.sh env PYTHONDONTWRITEBYTECODE=1 timeout 3000 python3 bits64.py > bits64.log 2>&1
while pgrep -f "dengine.sh build dry replay" >/dev/null; do sleep 5; done
RUNS=$'64 arms --arm-list whole,dense\n64 de --dense\n64 tool --dense' ./dengine.sh build dry replay > dengine64.log 2>&1
