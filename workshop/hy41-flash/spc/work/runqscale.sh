#!/bin/bash
# CPU simulator only. Run after D's certification is released, respecting sim default pause.
set -eu
cd /srv/dev/projects/hy41-flash/spc/src
B=$DEV_BULK/builds/hy41/s1227b/spc
export TMPDIR=$B/tmp
for q in 5 8; do
 log=../work/qscale-$q.log
 SUMMARY=$B/qscale/sim$q.json ../../sim.sh timeout 300 /srv/dev/projects/irongate/sim/forecast $B/probe $B/qscale/vj_hy41_pre_far.hsaco 512 3 $q > "$log" 2>&1
 tail -3 "$log"
done
