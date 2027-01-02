#!/bin/bash
set -u
cd /srv/dev/projects/ds41-iq1m/dspark/work
export HOME=$PWD
/opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d prof_hc/opt -o opt -- ./hs/hc_opt_probe x /srv/dev/projects/ds41-iq1m/iq1s/work/dbench/in > prof_hc/opt.out 2>&1
echo opt_rc=$?
ls -la prof_hc/opt
