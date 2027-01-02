#!/bin/bash
# sim.sh LAYER TYPE NAME...   variants NAME.hsaco against down_m6 (reference), one process each; ENV MIX/SPARSE passed on; ADD0=1 for time only
cd "$(dirname "$0")"; L=$1; T=$2; shift 2; mkdir -p s
one(){ n=$1; cp $n.hsaco mod/$n.hsaco; K=$n@vj_ds41_iq1m_down_six_f32_$T:60:1024; [ -n "$SH3" ] && export SHARE=3; [ $n = rows ] && K=vj_ds41_iq1m_down_rows_f32_$T:60:1024
 REF=${NOREF-vj_ds41_iq1m_down_m6_f32_$T:320:256}
SIM_WORKERS=2 SUMMARY=$PWD/s/$n-L$L$TAG.json systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast $PWD/down_probe $PWD/mod 1 $PWD/../../../clunlock/work/opus/fix/L$L.bin -- $REF $K > s/$n-L$L$TAG.log 2>&1
 echo "$n L$L $TAG"; grep -E "FAIL|bitEq=0|WARN|rror|PASS" s/$n-L$L$TAG.log | cut -c1-200 | head -5; grep -E "down_(six|rows)" s/$n-L$L$TAG.log | grep -v MEASURED | tail -2 | cut -c1-220; }
export -f one; export L T TAG
touch rows.hsaco; printf '%s\n' "$@" | xargs -P 3 -I{} bash -c 'one {}'
