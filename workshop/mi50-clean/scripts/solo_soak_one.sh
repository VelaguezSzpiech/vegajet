#!/bin/bash
# gpuq window body: looped solo --soak on one card. usage: solo_soak_one.sh IDX BDF EXPECTED_LOC_HEX [extra soak args...]
set -uo pipefail
R=$MNT/coding/projects/mi50-clean; LOG=$R/logs/3card_char_20261126.log
idx=$1 bdf=$2 loc=$3; shift 3
cd $R/kfd-engine
exec >> >(tee -a "$LOG") 2>&1
echo "=== solo --soak $bdf (dev $idx) $(date -u +%FT%TZ) MCLK=$(grep '\*' /sys/bus/pci/devices/$bdf/pp_dpm_mclk | awk '{print $2}') extra='$*'"
python3 $R/scripts/char3_loop.py --bdf $bdf --secs 14 -- build/hbm2_arena_soak --soak --iters 2000 --device $idx "$@"
rc=$?
grep -q "only KFD GPU location_id=0x$loc" "$LOG" || echo "WARNING: device $idx location check failed (expected 0x$loc)"
echo "=== end rc=$rc $(date -u +%FT%TZ)"
exit $rc
