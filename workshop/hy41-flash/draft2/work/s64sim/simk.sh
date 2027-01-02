#!/bin/bash
# simk.sh   gu_s64_rows per k alone (sim.sh of this folder gives the mean over k = 1..4 only)
cd "$(dirname "$(readlink -f "$0")")"; L=/srv/dev-bulk/builds/hy41/balance/lut1; export TMPDIR=/srv/dev-bulk/builds/hy41/draft2
for k in 4 3 2; do for f in 23 21 22 16 18; do
  REPS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 SUMMARY=$PWD/k$k-$f.json ../../../sim.sh timeout 900 /srv/dev/projects/irongate/sim/forecast $L/hy41_gu_s64_rows_probe $L/mod --only $f --batch 1 --kmin $k --kmax $k > k$k-$f.log 2>&1; echo "rc $?" >> k$k-$f.log
  echo "k $k fmt $f $(grep -h '^vj_hy41_gu_s64_rows' k$k-$f.log | cut -c1-100)"
done; done
