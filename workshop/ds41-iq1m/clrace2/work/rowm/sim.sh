#!/bin/bash
# sim.sh NEW M MODES...   env PER, TAG
cd "$(dirname "$0")"; n=$1; shift; MOD=/srv/dev/projects/ds41-iq1m/clmega/work/mod/m14
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 env ${PTR:+PTR=1} ${LANE:+LANE=$LANE} ${TWICE:+TWICE=1} ${SIM_TL:+SIM_TL=$SIM_TL} SIM_WORKERS=3 ${PER:+PER=$PER} SUMMARY=$PWD/out/$n.${TAG:-x}.json taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast $PWD/probe $MOD/vj_ds41_iq1m_dense_row1.hsaco $MOD/vj_ds41_iq1m_dense_m6_f32.hsaco $PWD/$n.hsaco "$@" 2>&1 | cut -c1-220
