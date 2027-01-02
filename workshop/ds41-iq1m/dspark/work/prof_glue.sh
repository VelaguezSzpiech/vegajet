#!/bin/bash
set -u
cd /srv/dev/projects/ds41-iq1m/dspark/work
export HOME=$PWD
/opt/rocm/bin/rocprofv3 --kernel-trace --output-format csv -d prof_hc/glue -o glue -- ./hs/glue_probe > prof_hc/glue.out 2>&1
echo glue_rc=$?
