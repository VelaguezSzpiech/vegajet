#!/bin/bash
set -u
cd /srv/dev/projects/ds41-iq1m/dspark/work
export HOME=$PWD
/opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d prof_hc/dummy -o dummy -- ./hs/dummy_probe > prof_hc/dummy.out 2>&1; echo dummy_rc=$?
/opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d prof_hc/hcs -o hcs -- ./hs/hc_site2_probe ./hs/hc_old ./build > prof_hc/hcs.out 2>&1; echo hcs_rc=$?
ls -la prof_hc/dummy prof_hc/hcs
