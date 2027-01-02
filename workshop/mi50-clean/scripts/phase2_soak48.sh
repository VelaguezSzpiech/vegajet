#!/bin/bash
# gpuq window (Phase 2): 14 s solo --soak on <pci-48> (device 2), TMem stop at 60 C, plus a 1 s sampler of vifted's
# "MI50 hottest junction" mix value, the three junctions and blower duty (verifies 48 steers the curve).
set -uo pipefail
R=$MNT/coding/projects/mi50-clean; TAG=$1; OUT=$R/logs/phase2_48_$TAG.csv; cd $R/kfd-engine
echo "t,mix,curve_cmd,j0c,j45,j48,pwm4" > "$OUT"
( while :; do sudo -n python3 $HOME/local-ai/scripts/vifte_mix_sample.py >> "$OUT" 2>/dev/null; sleep 1; done ) & SP=$!
sleep 3
echo "=== <pci-48> MCLK=$(grep '\*' /sys/bus/pci/devices/<pci-48>/pp_dpm_mclk | awk '{print $2}') tag=$TAG"
python3 $R/scripts/char3_loop.py --bdf <pci-48> --secs 14 --tmem-stop 60 -- build/hbm2_arena_soak --soak --iters 2000 --device 2 --fill-chunk-mib 256
rc=$?; sleep 8; kill $SP; wait $SP 2>/dev/null; exit $rc
