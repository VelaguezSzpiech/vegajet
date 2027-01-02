#!/bin/bash
# Kernels and probe of the gap test. Compiles only, called through heavy.sh.
set -e; cd /srv/dev/projects/hy41-flash/plain2/src; export OUT=/srv/dev-bulk/builds/hy41/plain2; export TMPDIR=$OUT; O=$OUT; mkdir -p $O/mod $O/obj
KERNELS="vj_hy41_gap vj_kfd_base" tools/hy41_build.sh kernels
[ $O/cmake/generated/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt ] || cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
F="--param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"; mkdir -p $O/pobj
for f in kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner gguf_reader; do g++ $F -c core/$f.cpp -o $O/pobj/$f.o; done
g++ $F -c tools/hy41_gap.cpp -o $O/pobj/hy41_gap.o; g++ -o $O/hy41_gap $O/pobj/*.o -lpthread -ldl
$O/hy41_gap --cpu
