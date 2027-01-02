#!/bin/bash
# gpuq window (2026-11-26): heat one MI50 at a time (solo HBM --soak) and sample it8686 pwm4/fan4 + per-card temps,
# to prove vifted's blower responds to each card. 0c and 48: 14 s; 45: one ~3 s run (it logs ~10 CE per run).
set -uo pipefail
R=$MNT/coding/projects/mi50-clean; OUT=$R/logs/blower_react_20261126.csv; cd $R/kfd-engine
H=$(dirname "$(grep -l '^it8686$' /sys/class/hwmon/hwmon*/name | head -1)")
echo "t,phase,pwm4,fan4,j0c,h0c,j45,h45,j48,h48" > "$OUT"
phase=idle
sample() { while :; do
  ph=$(cat /tmp/blower_phase 2>/dev/null || echo idle); row="$(date +%s.%N | cut -c1-14),$ph,$(cat $H/pwm4),$(cat $H/fan4_input)"
  for b in 0c 45 48; do d=/sys/bus/pci/devices/0000:$b:00.0/hwmon/hwmon*; row="$row,$(( $(cat $d/temp2_input)/1000 )),$(( $(cat $d/temp3_input)/1000 ))"; done
  echo "$row" >> "$OUT"; sleep 0.5; done; }
echo idle > /tmp/blower_phase; sample & SP=$!
run() { echo "$2" > /tmp/blower_phase; python3 $R/scripts/char3_loop.py --bdf 0000:$2:00.0 --secs $3 -- build/hbm2_arena_soak --soak --iters 2000 --device $1 --fill-chunk-mib 256 | grep -E '^\[LOOP\] (target|0000:'"$2"')'
  echo "cool-$2" > /tmp/blower_phase; sleep 25; }
sleep 10
run 2 48 14
run 0 0c 14
run 1 45 2
kill $SP; wait $SP 2>/dev/null; echo "samples: $(wc -l < "$OUT")"
