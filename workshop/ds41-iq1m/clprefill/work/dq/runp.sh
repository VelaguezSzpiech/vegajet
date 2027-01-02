#!/bin/bash
# runp.sh OUT M SHAPE HALF : p8-lines alone in simulator copy 2 (scalar cache + partly written lines); environment SQ_*, PART_FILL
cd "$(dirname "$0")"; N=${MODN:-/srv/dev-bulk/builds/ds41-iq1m-clprefill/d2/mod/vj_ds41_iq1m_dense_p8.hsaco}; o=$1
systemd-run --user --scope -q -p MemoryMax=6G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 env $(env | grep -E '^(SQ_|PART_)' | xargs) NOBASE=1 SIM_WORKERS=3 SUMMARY=$PWD/o/$o.json $PWD/sim2/forecast $PWD/cmp $PWD/../pre49/mod/vj_ds41_iq1m_dense_m6_f32.hsaco $2 $3 "p8=$N:0:$4" 2>&1 | cut -c1-170 > o/$o.txt
python3 -c "
import json;k=json.load(open('o/$o.json'))['kernels'];print('$o',[(n[-22:],v['us']) for n,v in k.items() if 'p8' in n])"
