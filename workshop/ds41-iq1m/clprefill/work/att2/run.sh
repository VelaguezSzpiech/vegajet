#!/bin/bash
# score_live and value_ahead (clpipe bf4740e4) against today's kernels, simulator, both strips of card 0; bits and times
cd /srv/dev/projects/ds41-iq1m/clprefill/work/att2; . /srv/dev/projects/ds41-iq1m/clpipe/work/env.sh; export TMPDIR=$PWD; B=$W/b10
for x in hsaco_gate kfd_runtime; do g++ -std=c++17 -O2 -fopenmp -I $PWD/gen -I $S -I $S/include -I/usr/include/libdrm -c $S/core/$x.cpp -o $x.o || exit 1; done
g++ -std=c++17 -O2 -I $PWD/gen -I $S -I $S/include -I/usr/include/libdrm -o probe2 probe2.cpp hsaco_gate.o kfd_runtime.o $(ls $B/obj/*.o | grep -vE "iq_tile_prefill|iq_prefill_decode|hsaco_gate|kfd_runtime") -fopenmp -lpthread -ldl || exit 1
export SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=4 VJ_ALLOW_GPU=1
for a in "s1 608 592" "s0 0 608"; do set -- $a; SUMMARY=$PWD/$1.json lim /srv/dev/projects/irongate/sim/forecast ./probe2 $PWD/mod $2 $3 24 2 score score_live value value_ahead > $1.log 2>&1 </dev/null; echo "$1 rc=$?"; grep -E "PASS|FAIL|vj_ds41_tile" $1.log | cut -c1-170; done
