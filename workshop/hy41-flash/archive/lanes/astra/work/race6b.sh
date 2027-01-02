#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 SIM_WORKERS=1
exec 8>/srv/dev-bulk/builds/hy41/astra/down/score.lock; flock 8
for v in g1_bpx g1_bpy g1_px g1_py; do grep -qx "PASS $v" gu6part.log;done
for batch in 'g1_bpd/22 g1_pd/16' 'g1_bpx/23 g1_bpx/21 g1_bpx/22 g1_px/16' 'g1_bpy/23 g1_bpy/21 g1_bpy/22 g1_py/16' 'g1_bpr/23 g1_bpr/21 g1_bpr/22 g1_bpr/18' 'g1_bprd/23 g1_bprd/21 g1_bprd/22 g1_bprd/18';do
 PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card;card.wait_for_cards()'
 ../../heavy.sh timeout 380 python3 -B greedy.py $batch || { rc=$?; [ "$rc" = 124 ] || exit "$rc"; for t in $batch;do ../../sim.sh timeout 1800 python3 -B greedy.py "$t";done; }
done
