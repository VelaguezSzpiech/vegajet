#!/bin/bash
# cpu.sh: random orders of gate/up and down groups on the emulator, all six pairs of the model
set -eu
cd /srv/dev/projects/hy41-flash/attn/src; O=/srv/dev-bulk/builds/hy41/attn/down/cpu; mkdir -p $O; export TMPDIR=$O
F="-std=c++20 -O2 -w -march=native -ffp-contract=off -DHY41_EMU -I. -x c++"
g++ $F -c tests/test_hy41_down_sets_cpu.cpp -o $O/main.o
for g in 23 21 18 22 16; do x=; [ $g = 22 ] && x=-DVJ_HY_IQ2_DICT; g++ $F $x -DGU_FMT=$g -c tests/hy41_down_sets_gu.cpp -o $O/gu$g.o; done
for d in 23 21 18; do g++ $F -DDOWN_FMT=$d -c tests/hy41_down_sets_down.cpp -o $O/down$d.o; done
for d in 23 21 18; do g++ $F -DVJ_HY_DOT4 -DDOWN_FMT=$d -c tests/hy41_down_sets_down.cpp -o $O/int$d.o; done
for p in 23-23 21-23 22-21 18-21 16-18 22-18; do for k in down int; do echo "$k: $(g++ $O/main.o $O/gu${p%-*}.o $O/$k${p#*-}.o -o $O/t$k$p && nice -n 19 $O/t$k$p)"; done; done
