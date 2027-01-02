#!/bin/bash
# sim_a.sh LAYERS   forecast of split_probe (today and split_q) with code from card memory (545), from the L2 (100) and free (0)
S=/srv/dev-bulk/builds/hy41/split7; M=/srv/ai/work/hy4.1-flash-iq3_s-xylolabs/Hy4.1-flash-IQ3_S-00001-of-00002.gguf
for f in ${FETCH:-0 100 545}; do echo "== fetch $f"; SIM_WORKERS=4 SIM_PAR="{\"fetch\": $f}" timeout 400 taskset -c 0-8,12-20 /srv/dev/projects/irongate/sim/forecast $S/split_probe $S/mod $M /srv/dev-bulk/builds/hy41/split2/inputs.f32 $1 2>&1 > $S/sim.out; r=$?; grep -aE "^vj_|PASS|FAIL|rror|DIFF|outside|address|FORECAST" $S/sim.out | grep -v manifest | cut -c1-200; echo "rc $r"; done
