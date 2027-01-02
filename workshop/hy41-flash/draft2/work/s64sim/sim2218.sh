#!/bin/bash
# sim2218.sh   the mixed format 22/18 (one layer): bits for k = 1..4, then k = 4 alone
cd "$(dirname "$(readlink -f "$0")")"; L=/srv/dev-bulk/builds/hy41/balance/lut1; export TMPDIR=/srv/dev-bulk/builds/hy41/draft2 REPS=1 SIM_WORKERS=4 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1
SUMMARY=$PWD/s64-2218.json ../../../sim.sh timeout 1700 /srv/dev/projects/irongate/sim/forecast $L/hy41_gu_s64_rows_probe $L/mod --only 2218 --batch 1 > s64-2218.log 2>&1; echo "rc $?" >> s64-2218.log
for k in 4 3 2; do SUMMARY=$PWD/k$k-2218.json ../../../sim.sh timeout 900 /srv/dev/projects/irongate/sim/forecast $L/hy41_gu_s64_rows_probe $L/mod --only 2218 --batch 1 --kmin $k --kmax $k > k$k-2218.log 2>&1; echo "rc $?" >> k$k-2218.log; done
grep -hE "CHECK|^vj_hy41_gu|^rc" s64-2218.log k?-2218.log | cut -c1-120
