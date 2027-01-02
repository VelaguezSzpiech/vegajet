#!/bin/bash
# joincheck.sh NAME   gate, barrier and rounding checks of split9/NAME (rounding against the gate/up module and the old down module)
cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split9/$1
for f in 23_23 21_23 18_21 22_21 22_18 16_18 2218_21; do j=vj_hy41_join_$f; g=vj_hy41_gu_s64_${f%_*}; [ $f = 2218_21 ] && g=vj_hy41_gu_s64_22_18; case $f in *_23) d=vj_hy41_down_row1_iq4xs;; *_21) d=vj_hy41_down_row1_iq3s;; *) d=vj_hy41_down_unit_iq3xxs;; esac
echo "$f barrier $(python3 tools/hy41_barrier_check.py $O/$j.hsaco 2>&1 | tail -1) | rounding against both $(python3 ../work/rows/fpunion.py $O/$j.hsaco:$j $O/$g.hsaco:$g $O/$d.hsaco:$d 2>&1 | tail -1) | $(python3 -B tools/vj_strict_gate.py --max-vgpr 40 $O/$j.hsaco | grep ^vj)"; done
