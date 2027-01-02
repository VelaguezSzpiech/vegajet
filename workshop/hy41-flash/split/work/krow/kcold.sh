#!/bin/bash
# kcold.sh K   every launch of the pass over K rows with warm code (-2) and with code from card memory (-1), simulator copy of lane ffn
cd /srv/dev/projects/hy41-flash/split/work/krow; B=/srv/dev-bulk/builds/hy41/split9; for fe in 0 -2 -1; do echo "== fetch $fe"; FE=$fe ../../../sim.sh timeout 900 python3 -B kcold.py $B/krow/e$1.txt $B/engg/mod; done > kcold-$1.log 2>&1
