#!/bin/bash
# exact.sh MODDIR : 8-bit products with the packed inputs at the very end of an allocation (simulator)
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=6 VJ_ALLOW_GPU=1 WAVES=${WAVES:-2}; X="systemd-run --user --scope -q -p MemoryMax=6500M taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast"
o=q8mix/exact-$(basename $1); $X q8mix/probe_exact pre39/mod $PWD/$1 > $o-mix.log 2>&1 </dev/null; echo "mix rc=$?"; $X q8mix/jobs_exact pre39/mod $PWD/$1 > $o-jobs.log 2>&1 </dev/null; echo "jobs rc=$?"; grep -hiE "^RESULT|q8mix |q8jobs|fault|outside|live memory|behind" $o-mix.log $o-jobs.log | cut -c1-300
