#!/bin/bash
set -euo pipefail
R=$(cd "$(dirname "$0")" && pwd)
cd "$R/../spf/src"
O=/srv/dev-bulk/builds/hy41/s1227b/spf
export SIM_WORKERS=4 TMPDIR=/srv/dev-bulk/builds/hy41/long-context-1229 PYTHONDONTWRITEBYTECODE=1
for p in 8191 655359 655360 655361; do
    export SUMMARY=$TMPDIR/edge-$p.json
    if [[ $p == 8191 ]]; then unset DEEP; else export DEEP=/srv/dev/opt/vegajet-hy41/current/mod/vj_hy41_stripe_index.hsaco; fi
    ../../sim.sh timeout 720 /srv/dev/projects/irongate/sim/forecast "$O/sim" "$O/split2/vj_hy41_stripe_index.hsaco" "$p" 4 1 >"$R/results/recheck-$p.log" 2>&1
    grep '^PASS' "$R/results/recheck-$p.log"
done
