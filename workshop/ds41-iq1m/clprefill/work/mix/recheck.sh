#!/bin/bash
# Bit checks of last30 again with the shared simulator (stops at any address outside memory), modules of pre32, real weights
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export REAL=1 SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=5
r() { local n=$1 p=$2; shift 2; env "$@" SUMMARY=$PWD/mix/re-$n.json systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast mix/$p pre32/mod > mix/re-$n.log 2>&1; echo "$n rc=$? $(grep -hE 'bitEq|^(mix|cut) |FAILED' mix/re-$n.log | cut -c1-200)"; }
r iq2xs mix3 ONLY=iq2xs WAVES=6; r q1_0 mix3 ONLY=q1_0 WAVES=6; r iq1s mix3 ONLY=iq1s WAVES=6
python3 -c "
import json
for n in('cut','iq2xs','q1_0','iq1s'):
    d=json.load(open('mix/re-%s.json'%n));print(n,d['model'],'rc',d['rc'])"
