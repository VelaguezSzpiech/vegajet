#!/bin/bash
# One gpuq window: 3-way P2P check, then ~60 s of repeated HBM2 arena passes (per-card sequential + 3-card parallel).
set -uo pipefail
R=$MNT/coding/projects/mi50-clean; LOG=$R/logs/3card_char_20261126.log; MON="python3 $R/scripts/char3_monitor.py"
cd $R/kfd-engine
exec >> >(tee -a "$LOG") 2>&1
echo "=== window start $(date -u +%FT%TZ) token=${GPUQ_TOKEN:+set}"
for b in 0c 45 48; do echo "$b cap=$(cat /sys/bus/pci/devices/0000:$b:00.0/hwmon/hwmon*/power1_cap)"; done
echo "--- P2P (skipped: done in window 20f2382542dd482d)"; if false; then
$MON timeout 60 build/p2p3_rtt || { echo "P2P step failed/aborted rc=$?"; exit 1; }
fi
echo "--- HBM2 soak loop (default no-fill mode, --iters 2000, ~60 s)"
$MON bash -c 't=$SECONDS; n=0; while (( SECONDS - t < 60 )); do build/hbm2_arena_soak --iters 2000 || exit 9; n=$((n+1)); done; echo "passes=$n"' || { echo "soak aborted/failed rc=$?"; exit 1; }
echo "=== window end $(date -u +%FT%TZ)"
