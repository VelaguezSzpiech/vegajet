#!/bin/bash
# sim.sh PROBE LAYER TOKEN MODDIR OUT.json
cd "$(dirname "$0")"; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
SIM_WORKERS=${W:-6} SUMMARY=$PWD/$5 taskset -c 0-8,12-20 /srv/dev/projects/irongate/sim/forecast $PWD/$1 $M ../../../clkern/work/pair/in.bin ../../../iq1s/work/splitS/test-prose/trace $4 $2 $3 2>&1 | cut -c1-200
