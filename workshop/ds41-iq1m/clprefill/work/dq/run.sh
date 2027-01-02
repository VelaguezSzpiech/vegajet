#!/bin/bash
# run.sh SIM(old|new) OUT ARGS...: cmp in the published simulator (old) or in the copy with the measured scalar cache (new)
cd "$(dirname "$0")"; s=$1; o=$2; shift 2; F=/srv/dev/projects/irongate/sim/forecast; [ $s = new ] && F=$PWD/sim/forecast
systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 env ${SQ_HIT:+SQ_HIT=$SQ_HIT} ${SQ_M16:+SQ_M16=$SQ_M16} ${SQ_M64:+SQ_M64=$SQ_M64} ${SQ_DBG:+SQ_DBG=$SQ_DBG} ${NOBASE:+NOBASE=1} SIM_WORKERS=3 SUMMARY=$PWD/o/$o.json $F $PWD/cmp $PWD/../pre49/mod/vj_ds41_iq1m_dense_m6_f32.hsaco "$@" 2>&1 | cut -c1-170 > o/$o.txt; grep -vE "waiting" o/$o.txt
