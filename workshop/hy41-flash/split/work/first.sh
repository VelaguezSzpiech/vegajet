#!/bin/bash
# first.sh   Test of --first and the engine with it (split7). Compiles: through ../../light.sh.
set -e; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split7; export TMPDIR=$O; D=/srv/dev-bulk/builds/hy41/synth
g++ -std=c++20 -O1 -w -I. tests/test_hy41_first_case.cpp -o $O/test_first; mkdir -p $O/t; $O/test_first $D/card42.hyg $D/card42.hyg $O/t
G="g++ -std=c++20 -w -fno-var-tracking --param ggc-min-expand=10 --param ggc-min-heapsize=32768 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
$G -O1 -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o; g++ -o $O/hy41_engine $O/obj/*.o -lpthread -ldl; echo engine
