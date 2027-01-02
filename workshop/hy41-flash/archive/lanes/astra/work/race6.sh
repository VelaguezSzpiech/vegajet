#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 SIM_WORKERS=1
exec 8>/srv/dev-bulk/builds/hy41/astra/down/score.lock; flock 8
for t in g1_bep/23 g1_bep/21 g1_bep/22 g1_p/18 g1_bp/18 g1_b/22_18 g1_bpd/23 g1_bpd/21 g1_bpd/22 g1_pd/16 g1_bpr/23 g1_bpr/21 g1_bpr/22 g1_bprd/23 g1_bprd/21 g1_bprd/22;do
 v=${t%/*};grep -qx "PASS $v" gu5.log gu6.log gu2.log || { echo "not gated $v"; exit 1; }
 ../../sim.sh timeout 1800 python3 -B greedy.py "$t"
done
