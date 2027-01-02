#!/bin/bash
# exact.sh PROBE MODDIR : all dense shapes, 64 tokens, packed inputs at the very end of an allocation (simulator)
cd /srv/dev/projects/ds41-iq1m/clprefill/work; export SIM_WORKERS=2 SIM_NOPAUSE=1 SIM_MEM_GB=5 VJ_ALLOW_GPU=1 TOK=64
o=q16/exact-$(basename $(dirname $1))-$(basename $2).log; systemd-run --user --scope -q -p MemoryMax=6500M taskset -c 0-8,12-20 nice -n19 /srv/dev/projects/irongate/sim/forecast $1 pre39/mod $PWD/$2 > $o 2>&1 </dev/null; echo "$o rc=$?"; grep -E "^RESULT|^q8dot|SIMULATOR FAILED|FATAL" $o | cut -c1-260
