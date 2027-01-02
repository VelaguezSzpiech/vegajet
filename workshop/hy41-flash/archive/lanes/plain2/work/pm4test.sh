#!/bin/bash
# CPU test of the command programs, built and run (called through light.sh). pm4test.sh [TEST]
set -e; cd /srv/dev/projects/hy41-flash/plain2/src; O=/srv/dev-bulk/builds/hy41/plain2; T=${1:-test_hy41_pm4}; export TMPDIR=$O
F="--param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -g0 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
[ $O/cmake/generated/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt ] || cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
for f in kfd_runtime hsaco_bundle hsaco_gate grid_planner vram_planner; do n=1; for h in core/$f.cpp core/kfd_{device,ahead,pm4,pm4_queue}.hpp; do [ $O/obj/$f.o -nt $h ] || n=0; done; [ $n = 1 ] || g++ $F -c core/$f.cpp -o $O/obj/$f.o; done
g++ $F -c tests/$T.cpp -o $O/$T.o
g++ -o $O/$T $O/$T.o $O/obj/{kfd_runtime,hsaco_bundle,hsaco_gate,grid_planner,vram_planner}.o -lpthread -ldl
timeout 300 $O/$T
