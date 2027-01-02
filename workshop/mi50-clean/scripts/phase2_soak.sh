#!/bin/bash
# gpuq window: 14 s solo --soak on one card, TMem stop 60 C, with vifted mix sampling.  usage: phase2_soak.sh IDX BDF TAG
set -uo pipefail
R=$MNT/coding/projects/mi50-clean; idx=$1; bdf=$2; TAG=$3; OUT=$R/logs/phase2_${bdf:5:2}_$TAG.csv; cd $R/kfd-engine
echo "t,mix,curve_cmd,j0c,j45,j48,pwm4" > "$OUT"
( while :; do sudo -n python3 $HOME/local-ai/scripts/vifte_mix_sample.py >> "$OUT" 2>/dev/null; sleep 1; done ) & SP=$!
sleep 3
echo "=== $bdf MCLK=$(grep '\*' /sys/bus/pci/devices/$bdf/pp_dpm_mclk | awk '{print $2}') tag=$TAG"
python3 $R/scripts/char3_loop.py --bdf $bdf --secs 14 --tmem-stop 60 -- build/hbm2_arena_soak --soak --iters 2000 --device $idx --fill-chunk-mib 256
rc=$?; sleep 8; kill $SP; wait $SP 2>/dev/null; exit $rc
