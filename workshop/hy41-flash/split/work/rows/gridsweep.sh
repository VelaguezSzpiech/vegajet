#!/bin/bash
# gridsweep.sh FMT GRID...   balance's gate/up for 4 rows with other group counts (argument of the launch); probe copy with GRID from the environment
cd /srv/dev/projects/hy41-flash/split/work/rows; L=/srv/dev-bulk/builds/hy41/balance/lut1; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O; f=$1; shift
for g in $*; do GRID=$g SIM_TRACES=$O/tr/gu$f-g$g REPS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 timeout 600 /srv/dev/projects/irongate/sim/forecast $O/gridprobe $L/mod --only $f --batch 1 --kmin 4 --kmax 4 > g$f-$g.log 2>&1; echo "== $f grid $g"; grep "gu_s64_rows_$f " g$f-$g.log | cut -c1-260; done
