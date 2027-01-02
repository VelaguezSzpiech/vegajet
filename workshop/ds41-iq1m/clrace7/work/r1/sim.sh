#!/bin/bash
# sim.sh dn|gu NAME LAYER [TOKEN]
cd "$(dirname "$0")"; k=$1; n=$2; L=$3; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf; P=/srv/dev/projects/ds41-iq1m
NEW=$PWD/$n.hsaco SIM_WORKERS=3 SUMMARY=$PWD/$n-L$L.json systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast $PWD/probe_$k $M $P/clkern/work/pair/in.bin $P/iq1s/work/splitS/test-prose/trace $P/clmega/work/mod/m11 $L ${4:-100} > $n-L$L.log 2>&1; echo "rc=$?" >> $n-L$L.log
