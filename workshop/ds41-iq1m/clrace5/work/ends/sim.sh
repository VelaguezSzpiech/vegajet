#!/bin/bash
# sim.sh LAYER TOKEN [MOD]
cd "$(dirname "$0")"; P=/srv/dev/projects/ds41-iq1m; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
SIM_WORKERS=3 SUMMARY=$PWD/L$1.json systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast $PWD/ends $M $P/iq1s/work/splitS/test-prose/trace $PWD/../mod/${3:-m1} $1 $2 $PWD/../mod/${3:-m1}/vj_kfd_base.hsaco 2>&1 | cut -c1-200 | tee L$1.txt
