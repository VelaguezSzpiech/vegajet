#!/bin/bash
cd "$(dirname "$0")"; . ../env.sh; B=$W/b$1
g++ -std=c++17 -O2 -I $B/build/generated -I $S -I $S/include -I/usr/include/libdrm -o probe probe.cpp $(ls $B/obj/*.o | grep -vE "iq_tile_prefill|iq_prefill_decode") -fopenmp -lpthread -ldl || exit 1
export SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=4
VJ_ALLOW_GPU=1 VJ_STEP_TIMELINE=1 TL=$PWD/tl.tsv SUMMARY=$PWD/sim.json lim /srv/dev/projects/irongate/sim/forecast ./probe $B/mod > sim.log 2>&1; echo rc=$?; grep -E "PASS|FAIL|outside|side" sim.log | cut -c1-200
