#!/bin/bash
set -u
cd /srv/dev/projects/ds41-iq1m/dspark/work
export HOME=$PWD
mkdir -p prof_hc/pad prof_hc/fn
/opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d prof_hc/pad -o pad -- ./hs/hc_pad_probe ./hs /srv/dev/projects/ds41-iq1m/iq1s/work/dbench/in > prof_hc/pad.out 2>&1
echo pad_rc=$?
/opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d prof_hc/fn -o fn -- ./hs/hc_fn_probe ./hs /srv/dev/projects/ds41-iq1m/iq1s/work/dbench/in > prof_hc/fn.out 2>&1
echo fn_rc=$?
ls -la prof_hc/pad prof_hc/fn
