#!/bin/bash
# Prebuilt samples only; no order experiments. Refuse unvalidated scoring.
set -euo pipefail
cd "$(dirname "$0")"
D=/srv/dev-bulk/builds/hy41/astra/down
exec 8>"$D/score.lock"; flock 8
export OPENBLAS_NUM_THREADS=1 SIM_WORKERS=1
python3 -B ../../astra2/src/tests/test_hy41_work_score.py
bash alias7.sh
python3 -B ../src/tools/hy41_gu_cut.py
python3 -B ../src/tests/test_hy41_expert_budget.py
# Old g6/g3 already passed standalone object gates. Arrival data and outputs
# come from scratch in this version. All rank/format cases are mandatory.
grep -q '^PASS g6$' gu-build.log
grep -q '^PASS g3$' gu-build.log
grep -q '^PASS role6$' build8b.log
python3 -B role6_map.py
(cd "$D/role6/mod"; awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c -)
for list in 'role6/16 role6/22 role6/18 role6/21 role6/23 role6/22_18 role6' 'downsl384/23 downsl384/21 downsl384/18 downsl384'; do
 ../../sim.sh timeout 2700 python3 -B race8.py $list
done
