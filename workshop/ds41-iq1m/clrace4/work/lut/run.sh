#!/bin/bash
# run.sh TAG KERNEL K JOBS ROWS: forecast of base and table kernel (detached through bg.sh by the caller)
H=/srv/dev/projects/ds41-iq1m; cd $H/clrace4/work/lut; export SIM_WORKERS=3 SIM_NOPAUSE=1 SIM_MEM_GB=4 SUMMARY=$PWD/$1.json TMPDIR=$H/clrace4/work/tmp
exec /srv/dev/projects/irongate/sim/forecast ./probe ${BMOD:-$H/clpipe/work/b04/mod} ${LMOD:-$PWD/mod} "${@:2}"
