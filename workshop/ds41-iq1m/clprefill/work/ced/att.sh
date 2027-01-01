#!/bin/bash
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=4 TMPDIR=$PWD/tmp; 
for r in 0 1; do SUMMARY=$PWD/ced/att$r.json systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast ced/att pre37/mod 1000 144 24 $r $PWD/pre39/mod > ced/att$r.log 2>&1 </dev/null; echo "ratio $r rc=$?"; grep -E "bitEq|keys|^att|vj_ds41_tile" ced/att$r.log | cut -c1-160; done
