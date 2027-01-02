#!/bin/bash
# oncecheck.sh NAME   gate, rounding and barrier checks of split9/NAME against today's modules
cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split9; M=/srv/dev-bulk/builds/hy41/draft2/eng9/mod
for f in 16 18 21 22 23 22_18; do n=vj_hy41_gu_s64_rows_$f; echo "$f | $(python3 tools/hy41_fp_check.py $O/$1/${n}_o.hsaco:${n}_o $M/$n.hsaco:$n 2>&1 | tail -1 | cut -c1-14) | barrier $(python3 tools/hy41_barrier_check.py $O/$1/${n}_o.hsaco 2>&1 | tail -1) | $(python3 -B tools/vj_strict_gate.py --max-vgpr 40 $O/$1/${n}_o.hsaco | grep ^vj)"; done
