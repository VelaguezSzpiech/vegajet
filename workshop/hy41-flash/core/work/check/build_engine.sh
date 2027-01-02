#!/bin/bash
# builds the run program from the lane's source: engine, runtime, gate table
set -e; cd /srv/dev/projects/hy41-flash/core/src; O=/srv/dev-bulk/builds/hy41/core; X=$O/judge-evidence; export TMPDIR=$O
F="-std=c++20 --param ggc-min-expand=15 --param ggc-min-heapsize=180000 -O2 -Wall -Wextra -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
for s in "$@"; do case $s in engine) g++ $F -c tools/hy41_engine.cpp -o $X/hy41_engine.o;; rt) g++ $F -c core/kfd_runtime.cpp -o $X/kfd_runtime.o;; gate) g++ $F -c core/hsaco_gate.cpp -o $X/hsaco_gate.o;; esac; echo "$s built"; done
