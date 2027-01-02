#!/bin/bash
# emu.sh  the one-row kernels on the CPU emulator, one build per kernel. Through ../../light.sh
cd /srv/dev/projects/hy41-flash/kexp/src; O=/srv/dev-bulk/builds/hy41/kexp/emu; mkdir -p $O; rc=0
t() { n=$1; shift; g++ -std=c++20 -O1 -w -DHY41_EMU -I. "$@" tests/test_hy41_row1_emu.cpp -o $O/$n 2> $O/$n.err || { head -12 $O/$n.err; rc=1; return; }; echo "== $n"; $O/$n || { echo "exit $?"; rc=1; }; }
[ "$1" = exp ] || { t nb12 -DVJ_HY_FMTS=5; t nb12a2 -DVJ_HY_AHEAD=2; t bf16 -DVJ_HY_FMTS=2; t nb24 -DVJ_HY_NB=24; }
for f in 23 21; do for d in 0 1; do t e$f$d -DTEST_EXP -DVJ_HY_FMT=$f -DVJ_HY_DOWN=$d; done; done; exit $rc
