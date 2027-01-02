#!/bin/bash
set -e; cd /srv/dev/projects/hy41-flash/plain2/src; O=/srv/dev-bulk/builds/hy41/plain2/rows; mkdir -p $O/emu; export TMPDIR=$O
E="g++ -std=c++20 -O2 -w -DHY41_EMU -I. -x c++ -c"
for k in first2 first2_rows; do $E -DVJ_HY_VGPR=48 ops/kernels/vj_hy41_split_$k.hip -o $O/emu/$k.o; done
for k in pick2 pick2_rows; do $E -ffp-contract=off ops/kernels/vj_hy41_split_$k.hip -o $O/emu/$k.o; done
g++ -std=c++20 -O2 -w -DHY41_EMU -I. tests/test_hy41_split_rows.cpp $O/emu/*.o -o $O/test_rows
[ "$1" = build ] || timeout 900 $O/test_rows $1
