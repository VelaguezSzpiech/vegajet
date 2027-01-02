#!/bin/bash
# same.sh MODDIR : both engram layers on real weights and rows, simulator, two workers
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=5 VJ_ALLOW_GPU=1; F=/srv/dev/projects/irongate/sim/forecast; : > engram/same.log
for a in "1 3034529536 -00002-of-00005.gguf 3034447616" "14 15825725568 -00003-of-00005.gguf 15825643648"; do set -- $1 $a; M=$1; f=DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S$4
systemd-run --user --scope -q -p MemoryMax=6500M taskset -c 0-8,12-20 nice -n19 $F engram/probe $PWD/$M $2 $PWD/ced/in/story-en.in $3 $f $5 $f > engram/sim-$2.log 2>&1 </dev/null; echo "layer $2 rc=$?"; grep -aE "^RESULT|^engram|SIMULATOR FAILED|FATAL" engram/sim-$2.log | tee -a engram/same.log | cut -c1-300; set -- $M; done
