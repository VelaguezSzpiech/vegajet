#!/bin/bash
# walk8-test.sh   @walk8 on the CPU with the kernel sources: outputs, cells, coverage, order of arrival. Three cards, 1 to 4 rows.
set -e; cd /srv/dev-bulk/builds/hy41/decode3/w-early; O=/srv/dev-bulk/builds/hy41/decode3/walk8; mkdir -p $O/emu $O/tmp; export TMPDIR=$O/tmp; L=/srv/dev/projects/hy41-flash/light.sh
G="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -DHY41_EMU -I."; E="$G -x c++ -c"
for k in first2 first2_rows; do [ -f $O/emu/$k.o ] || $L $E -DVJ_HY_VGPR=48 ops/kernels/vj_hy41_split_$k.hip -o $O/emu/$k.o; done
for k in pick2 pick2_rows; do [ -f $O/emu/$k.o ] || $L $E -ffp-contract=off ops/kernels/vj_hy41_split_$k.hip -o $O/emu/$k.o; done
for v in 2 4; do [ -f $O/emu/walk$v.o ] || $L $E -DVJ_HY_WALK_N=${v}u -DVJ_HY_WALK_P=1u -DVJ_HY_VGPR=64 -DVJ_HY_NAME=vj_hy41_split_first2_walk$v ops/kernels/vj_hy41_split_first_walk.hip -o $O/emu/walk$v.o; done
$L $G tests/test_hy41_split_rows.cpp $O/emu/*.o -o $O/test_rows; echo built
for k in ${1:-1 2 3 4}; do $L timeout 1500 $O/test_rows $k; done
