#!/bin/bash
# sim.sh   balance's gate/up for k rows (GuS64 layout) against k one-row GuS64 launches: bits and time, all formats, newest simulator; then plain2's router and choice for k rows
cd "$(dirname "$(readlink -f "$0")")"; L=/srv/dev-bulk/builds/hy41/balance/lut1; D=/srv/dev/projects/hy41-flash; export TMPDIR=/srv/dev-bulk/builds/hy41/draft2
(cd $D/plain2/work && $D/sim.sh timeout 900 python3 -B rows_sim.py) > split.log 2>&1; echo "rc $?" >> split.log
for f in 23 21 22 16 18; do
  REPS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 SUMMARY=$PWD/s64-$f.json $D/sim.sh timeout 1700 /srv/dev/projects/irongate/sim/forecast $L/hy41_gu_s64_rows_probe $L/mod --only $f --batch 1 > s64-$f.log 2>&1; echo "rc $?" >> s64-$f.log
done
