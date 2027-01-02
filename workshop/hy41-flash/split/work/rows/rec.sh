#!/bin/bash
# rec.sh   traces of gate/up for 4 rows (GuS64 order), formats 23 and 16, through sim.sh
cd /srv/dev/projects/hy41-flash/split/work/rows; L=/srv/dev-bulk/builds/hy41/balance/lut1; O=/srv/dev-bulk/builds/hy41/split9/tr; export TMPDIR=$O
for f in $*; do SIM_TRACES=$O/gu$f REPS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 bash ../../../sim.sh timeout 900 /srv/dev/projects/irongate/sim/forecast $L/hy41_gu_s64_rows_probe $L/mod --only $f --batch 1 --kmin 4 --kmax 4 > gu$f.log 2>&1 & done; wait; echo done
