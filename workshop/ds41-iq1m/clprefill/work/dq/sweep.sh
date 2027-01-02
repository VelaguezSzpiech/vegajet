#!/bin/bash
# forecasts with the scalar cache set so that the measured p8 launch (q_b, six rows, 53.6 us) comes out right: factor 1.28 on the prices measured in ops5
cd "$(dirname "$0")"; export SQ_HIT=2.91 SQ_M16=8.83 SQ_M64=12.8; C=/srv/dev/projects/ds41-iq1m/cldense/work
echo "one row p8 (measured: q_b 25.0 -> 19.2, o_a 19.5 -> 17.9)"; systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 env SQ_HIT=$SQ_HIT SQ_M16=$SQ_M16 SQ_M64=$SQ_M64 SIM_WORKERS=3 $PWD/sim/forecast $C/p8/f/probe1 $C/r64/old.hsaco $C/p8/prod.hsaco 0 1 2 2>&1 | grep -v waiting | cut -c1-150
V=${1:-b1}
for m in 6 3 2; do for s in 0 6; do ./run.sh new f$m$s $m $s o/$V.hsaco:0:0; done; for s in 1 2 4 5; do ./run.sh new f$m$s $m $s o/$V.hsaco:0:1; done; done | grep -E "vj_|FAIL|M="
echo ALLDONE
