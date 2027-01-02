#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/spa/src
B=/srv/dev-bulk/builds/hy41; O=$B/s1227b/spa/merge-run; P=$B/prod; export TMPDIR=$O/tmp
if [[ ! -e $O/obj/hsaco_gate.o || ops/kernels/hsaco_gates.txt -nt $O/obj/hsaco_gate.o ]]; then
 cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON >$O/tmp/cmake.log 2>&1
 ../../heavy.sh g++ -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c core/hsaco_gate.cpp -o $O/obj/hsaco_gate.o
fi
base=($O/obj/engine.o $P/obj/prompt.o $O/obj/hsaco_gate.o $P/obj/grid_planner.o)
g++ -o $O/replay_all "${base[@]}" $B/prefill/lists/after/gguf.o $B/prefill/order/kfd.o -lpthread -ldl
g++ -o $O/hy41_all "${base[@]}" $P/obj/{gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o -lpthread -ldl
