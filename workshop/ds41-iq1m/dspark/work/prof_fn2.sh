#!/bin/bash
set -u
cd /srv/dev/projects/ds41-iq1m/dspark/work
export HOME=$PWD
/opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d prof_hc/fn2 -o fn2 -- ./hs/hc_fn2_probe ./build /srv/dev/projects/ds41-iq1m/iq1s/work/dbench/in > prof_hc/fn2.out 2>&1
echo fn2_rc=$?
