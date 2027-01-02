#!/bin/bash
set -u
cd /srv/dev/projects/ds41-iq1m/dspark/work
export HOME=$PWD
/opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d prof_hc/gp -o gp -- ./hs/gemv_pad_probe ./hs /srv/dev/projects/ds41-iq1m/iq1s/work/dbench/in > prof_hc/gp.out 2>&1
echo gp_rc=$?
