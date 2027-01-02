#!/bin/bash
# sh/run.sh ONLY TOK OUT FOLDER[:64]... : base pre35/mod against new modules in the simulator, real weights
cd /srv/dev/projects/ds41-iq1m/clprefill/work; o=$3; export ONLY=$1 TOK=$2 REAL=1 SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=5 SUMMARY=$PWD/sh/$o.json; shift 3
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast ${DN:-sh/dn} "$@" > sh/$o.log 2>&1 </dev/null; echo "$o rc=$?"; grep -E "RESULT|^dense|FATAL|vj_ds41_tile.*%|WARN|FAILED" sh/$o.log | cut -c1-230
