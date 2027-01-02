#!/bin/bash
# walk_build.sh   dense k-row objects with walk12 into rows/walk/mod, then the probe
cd /srv/dev/projects/hy41-flash/ffn/codepack; O=/srv/dev-bulk/builds/hy41/ffn/rows
for k in ${KS:-1 2 3 4}; do OUT=$O/walk KS=$k ../../light.sh ../work/rows/build.sh || exit 1; done
../work/rows/sums.sh $O/walk/mod; ../../light.sh ../work/rows/probe.sh || exit 1; python3 -B ../work/rows/regs.py $O/walk/mod/*.hsaco | grep -E "walk"
T=../../split/src/tools; M=/srv/dev-bulk/builds/hy41/ffn
for k in 1 2 3 4; do python3 -B $T/hy41_barrier_check.py $O/walk/mod/rows_k$k.hsaco | grep walk12; python3 -B $T/hy41_fp_check.py $O/walk/mod/rows_k$k.hsaco:vj_hy41_rows_walk12_k$k $M/join/mod-next/ffn_in.hsaco:vj_hy41_ffn_in | tail -1; done
echo WALK BUILD DONE
