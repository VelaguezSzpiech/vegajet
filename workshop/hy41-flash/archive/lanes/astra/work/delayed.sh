#!/bin/bash
set -eu
# Compare the original and the direct consumer after an equal artificial delay.
D=/srv/dev-bulk/builds/hy41/astra; B=/srv/dev-bulk/builds/hy41/draft2/eng17/mod
export TMPDIR=$D OPENBLAS_NUM_THREADS=1 SIM_WORKERS=1
../../sim.sh timeout 180 python3 -B ../src/tools/hy41_choice_sim.py $B/vj_hy41_split_last_t.hsaco $D/21d.hsaco 3
FLAGS='-DVJ_HY_SIM_LOOPS=195' bash run.sh 21w
FLAGS='-DVJ_HY_DIRECT=3 -DVJ_HY_SIM_LOOPS=195' bash run.sh 21dw
