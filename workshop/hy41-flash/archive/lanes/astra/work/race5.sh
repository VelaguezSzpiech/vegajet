#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 SIM_WORKERS=1
exec 8>/srv/dev-bulk/builds/hy41/astra/down/score.lock; flock 8
for v in g1_p g1_bp g1_bep g1_betp;do grep -qx "PASS $v" gu5.log; done
for v in g1_b g1_e g1_t;do grep -qx "PASS $v" gu2.log;done
# Wait outside the shared slot, and keep each locked phase short.
for batch in 'g1_p/23 g1_bp/23 g1_p/21 g1_bp/21' 'g1_p/22 g1_bp/22 g1_p/16 g1_bp/16' 'g1_t/23 g1_t/21 g1_t/22 g1_t/16' 'g1_bep/23 g1_bep/21 g1_bep/22 g1_bep/16' 'g1_betp/23 g1_betp/21 g1_betp/22 g1_betp/16' 'g1_b/18 g1_e/18 g1_bp/18 g1_b/22_18';do
 PYTHONPATH=/srv/dev/projects/irongate/sim python3 -B -c 'import card;card.wait_for_cards()'
 ../../heavy.sh timeout 380 python3 -B greedy.py $batch || { rc=$?; [ "$rc" = 124 ] || exit "$rc"; for t in $batch;do ../../sim.sh timeout 1600 python3 -B greedy.py "$t";done; }
done
