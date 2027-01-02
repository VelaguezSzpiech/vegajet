#!/bin/bash
# sim.sh LAYER  old two launches against the engine's kernel of mod/m11, real weights
cd "$(dirname "$0")"; M=/srv/ai/models/deepseek/deepseek-v4.1-flash-1214-iq1_s/DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_S-00001-of-00005.gguf
SIM_WORKERS=${W:-4} SUMMARY=$PWD/new$1.json taskset -c 0-8,12-20 /srv/dev/projects/irongate/sim/forecast $PWD/probe $M $PWD/../../../clkern/work/pair/in.bin $PWD/../mod/m11 $PWD/../mod/m11/vj_ds41_iq1m_router_gu_row1.hsaco $1 2>&1 | cut -c1-200
