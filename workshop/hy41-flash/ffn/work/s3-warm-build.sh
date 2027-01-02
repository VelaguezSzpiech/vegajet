#!/bin/bash
# probe.sh   the probe with its own kernel table (ops/kernels/hsaco_gates.txt of this tree). Through ../../light.sh, from ffn/codepack.
set -e; O=/srv/dev-bulk/builds/hy41/ffn; export TMPDIR=$O/rows; J=$O/join/merged3/obj; Q=$O/rows/obj; mkdir -p $Q
cmake -S . -B $O/rows/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
F="-std=c++20 -O2 -I. -I$O/rows/cmake/generated -Iinclude -I/usr/include/libdrm"
g++ $F -w -c core/hsaco_gate.cpp -o $Q/hsaco_gate.o; S=$O/s3/obj; mkdir -p $S; [ $S/kfd_runtime.o -nt core/kfd_runtime.cpp ] || g++ $F -w -c core/kfd_runtime.cpp -o $S/kfd_runtime.o
g++ $F -Wall -Wextra -Wno-missing-field-initializers tools/hy41_warm_probe.cpp $S/kfd_runtime.o $J/{hsaco_bundle,gpu_select,host_preflight,grid_planner,vram_planner}.o $Q/hsaco_gate.o -Wl,--gc-sections -lpthread -ldl -o $O/s3/warm_probe
