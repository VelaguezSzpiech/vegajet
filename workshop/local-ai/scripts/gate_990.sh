#!/bin/bash
# 990 mV gate chain (separate gpuq windows): soak 0c, soak 48, TP=2 raw, TP=2 prefill. Stops at the first CE/UE/DE.
set -u
M=$MNT/coding/projects/mi50-clean/scripts; V=$MNT/coding/projects/vegajet-v011-integration/results
ce() { tr '\n' ' ' < /sys/bus/pci/devices/0000:$1:00.0/ras/umc_err_count | grep -oE 'ce: [0-9]+' | grep -oE '[0-9]+'; }
c0=$(ce 0c); c8=$(ce 48)
clean() { [ "$(ce 0c)" = "$c0" ] && [ "$(ce 48)" = "$c8" ]; }
for s in "0 <pci-0c>" "2 <pci-48>"; do set -- $s
  gpuq run --purpose "990 mV gate: solo --soak $2" --max-sec 300 --wait 120 -- bash $M/phase2_soak.sh $1 $2 v990 > /tmp/g990_$1.out 2>&1
  grep -E "^\[LOOP\] (target|$2|kernel)" /tmp/g990_$1.out
  clean || { echo "STOP: CE growth after soak on $2"; exit 3; }
done
cd $V
for m in raw prefill; do
  gpuq run --purpose "990 mV gate: TP=2 0c+48 $m" --max-sec 1500 --loads 1 --wait 300 -- bash tp2x16-window.sh v990_$m $m > tp2x16.dhRzWe/v990_$m.log 2>&1
  grep -E '^\[BENCH' tp2x16.dhRzWe/v990_$m/one/bench.log | cut -c1-140
  grep -oE '"parity":"[^"]+","tmem_c":[0-9.]+,"ecc_ue":[0-9]+,"ecc_de":[0-9]+' tp2x16.dhRzWe/v990_$m/one/bench.log | head -1
  grep -E 'SCLK|sclk' tp2x16.dhRzWe/v990_$m/one/bench.log | head -2 | cut -c1-160
  clean || { echo "STOP: CE growth after $m"; exit 3; }
done
echo "ALL GATES CLEAN: 0c CE $c0 -> $(ce 0c), 48 CE $c8 -> $(ce 48)"
