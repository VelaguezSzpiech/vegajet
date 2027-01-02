#!/bin/bash
# sim.sh NAME LAYER [TOKEN]  NAME.hsaco against the old kernel
cd "$(dirname "$0")"; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
NEW=$PWD/$1.hsaco SIM_WORKERS=${W:-5} SUMMARY=$PWD/$1-L$2.json taskset -c 0-8,12-20 /srv/dev/projects/irongate/sim/forecast $PWD/probe $M $PWD/../../../clkern/work/pair/in.bin $PWD/../../../iq1s/work/splitS/test-prose/trace $PWD/../mod/m11 $2 ${3:-100} 2>&1 | cut -c1-200
