#!/bin/bash
# run.sh TAG LAYER TYPE ARM...  (arm: NAME of NAME.hsaco with down_six, or m6 / rows); one process, first arm = reference. ENV: MIX SPARSE SHARE ADD0 SIM_TL
cd "$(dirname "$0")"; G=$1; L=$2; T=$3; shift 3; A=()
for n in "$@"; do case $n in m6) A+=(vj_ds41_iq1m_down_m6_f32_$T:320:256);; rows) A+=(vj_ds41_iq1m_down_rows_f32_$T:60:1024);; *) cp $n.hsaco mod/; A+=($n@vj_ds41_iq1m_down_six_f32_$T:60:1024);; esac; done
SIM_WORKERS=${W:-3} SUMMARY=$PWD/s/$G.json systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast $PWD/${PROBE:-down_probe2} $PWD/mod 1 $PWD/../../../clunlock/work/opus/fix/L$L.bin -- "${A[@]}" > s/$G.log 2>&1; echo "rc=$?" >> s/$G.log
