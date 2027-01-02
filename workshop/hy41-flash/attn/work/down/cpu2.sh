#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/attn/src; O=/srv/dev-bulk/builds/hy41/attn/down/cpu; mkdir -p $O; export TMPDIR=$O
F="-std=c++20 -O2 -w -march=native -ffp-contract=off -DHY41_EMU -I. -x c++"
g++ $F -c tests/test_hy41_gu_pull_cpu.cpp -o $O/pmain.o
for g in 23 21 18 22 16; do x=; [ $g = 22 ] && x=-DVJ_HY_IQ2_DICT; g++ $F $x -DGU_FMT=$g -c tests/hy41_gu_pull_gu.cpp -o $O/pull$g.o; g++ $O/pmain.o $O/pull$g.o -o $O/p$g; nice -n 19 $O/p$g; done
