#!/bin/bash
# dxprobe.sh   links the probe of the down rows kernel; its gate table is built from this tree
set -eu; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split9; export TMPDIR=$O; mkdir -p $O/obj
[ -f $O/cmake/generated/hsaco_gates.inc ] && [ $O/cmake/generated/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt ] || cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
F="-std=c++20 -O2 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
L="kfd_runtime hsaco_bundle gpu_select host_preflight hsaco_gate grid_planner vram_planner"; for f in $L; do [ $O/obj/$f.o -nt core/$f.cpp ] && [ $O/obj/$f.o -nt $O/cmake/generated/hsaco_gates.inc ] || g++ $F -w -c core/$f.cpp -o $O/obj/$f.o; done
g++ $F -w tools/hy41_down_x64_rows_probe.cpp $(for f in $L; do echo $O/obj/$f.o; done) -Wl,--gc-sections -lpthread -ldl -o $O/dxprobe; echo linked
