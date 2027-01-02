#!/bin/bash
set -e
cd /srv/dev/projects/ds41-iq1m/xdown/work
B=./probe_v8/iq_m6_probe
for d in trial_v9 trial_diag_empty trial_diag_noblock; do
  echo "=== PROBE $d ==="
  env VJ_GPU_DEVICES=0 M6_ONE_CARD=1 M6_ONLY=iq1s M6_BASE=/srv/dev/projects/ds41-iq1m/main/work/hs50 $B --tp3 "$PWD/$d" || true
  echo "=== END $d ==="
  sleep 2
done
