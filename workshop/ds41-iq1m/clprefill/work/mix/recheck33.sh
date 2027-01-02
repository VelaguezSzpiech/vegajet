#!/bin/bash
# New value comparison after the stop of last32 (address check, 10:51): modules of pre33, published simulator, real weights, middle and small waves
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export REAL=1 SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=5
for f in q1_0 iq1s; do ONLY=$f WAVES=6 SUMMARY=$PWD/mix/re33-$f.json systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast mix/mix3 pre33/mod > mix/re33-$f.log 2>&1 </dev/null; echo "$f rc=$?"; done
while pgrep -f "bash mix/cuts.sh" >/dev/null; do sleep 3; done
{ echo "Comparison after the stop of last32: pre33 modules, simulator $(python3 -c "import json;print(json.load(open('mix/re33-q1_0.json'))['model'])")"; grep -hE 'bitEq|^(mix|cut) |FAILED' mix/re33-q1_0.log mix/re33-iq1s.log mix/re-cut-q5k_2048.log mix/re-cut-bf16_5120.log mix/re-cut-q5k_3072.log; tail -n1 scr/ends-bounds33.log; } > mix/same33.log
cat mix/same33.log | cut -c1-220
