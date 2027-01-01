#!/bin/bash
# down_sweep.sh A...   decode cost constants for the share of the work: build and forecast each
cd /srv/dev/projects/hy41-flash/ffn/codepack; O=/srv/dev-bulk/builds/hy41/ffn/rows
for a in "$@"; do export OUT=$O/sweep$a; DEF="-DVJ_DR_DECODE=${a}u" timeout 300 ../../light.sh ../work/rows/down_build.sh > ../work/rows/sweep$a.build 2>&1; ../work/rows/sums.sh $OUT; MODS=$OUT ../work/rows/down_sim.sh sweep$a > /dev/null; echo "$a $(grep -E 'PASS|FAIL' ../work/rows/sweep$a.log)"; done; echo done
