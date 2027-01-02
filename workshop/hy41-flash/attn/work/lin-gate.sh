#!/bin/bash
# lin-gate.sh: gate table and hsaco_gate.o of attn/src after a change of hsaco_gates.txt (through ../../light.sh)
set -eu; cd /srv/dev/projects/hy41-flash/attn/src; O=/srv/dev-bulk/builds/hy41/attn; G=$O/cmake/generated; I="-I. -I$G -Iinclude -I/usr/include/libdrm"
cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON > $O/cmake.log 2>&1; touch $G/hsaco_gates.inc; sleep 1
for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do g++ -std=c++20 -O2 -w $I -c core/$f.cpp -o $O/obj/$f.o; done
