#!/bin/bash
# run.sh NAME POS N HEADS RATIO KERNEL...: simulator, modules from att/mod
cd "$(dirname "$0")"; . ../env.sh; N=$1; shift; B=$W/b10
[ probe2 -nt probe2.cpp ] || g++ -std=c++17 -O2 -I $B/build/generated -I $S -I $S/include -I/usr/include/libdrm -o probe2 probe2.cpp $(ls $B/obj/*.o | grep -vE "iq_tile_prefill|iq_prefill_decode") -fopenmp -lpthread -ldl || exit 1
export SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=4
VJ_ALLOW_GPU=1 SUMMARY=$PWD/$N.json lim /srv/dev/projects/irongate/sim/forecast ./probe2 $PWD/mod "$@" > $N.log 2>&1; echo rc=$?; grep -E "PASS|FAIL|outside|vj_ds41_tile" $N.log | cut -c1-200
