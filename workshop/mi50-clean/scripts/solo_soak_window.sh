#!/bin/bash
# gpuq window body (2026-11-26, user-approved): solo looped --soak on <pci-0c> (dev 0), then <pci-48> (dev 2) only if 0c passes.
set -uo pipefail
R=$MNT/coding/projects/mi50-clean; LOG=$R/logs/3card_char_20261126.log
cd $R/kfd-engine
exec >> >(tee -a "$LOG") 2>&1
echo "=== solo soak window $(date -u +%FT%TZ) MCLK 0c/45/48 = $(for b in 0c 45 48; do grep '\*' /sys/bus/pci/devices/0000:$b:00.0/pp_dpm_mclk | awk '{print $2}'; done | tr '\n' '/')"
solo() {  # $1 idx  $2 bdf  $3 expected location_id hex
  echo "--- solo --soak on $2 (device $1)"
  python3 $R/scripts/char3_loop.py --bdf $2 --secs 14 -- build/hbm2_arena_soak --soak --iters 2000 --device $1
}
solo 0 <pci-0c> c00 || { echo "0c FAILED: not running 48"; exit 1; }
solo 2 <pci-48> 4800 || { echo "48 FAILED"; exit 1; }
echo "=== window end $(date -u +%FT%TZ)"
