#!/bin/bash
# engine.sh   gates generated again, strict gate on the two modules, engine built and linked (not run)
W=/srv/dev-bulk/builds/hy41/decode3/w-en2; O=/srv/dev-bulk/builds/hy41/decode3/en2; cd $W; export TMPDIR=$O; mkdir -p $O/obj; set -e
cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do g++ -std=c++20 -O2 -w -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c core/$f.cpp -o $O/obj/$f.o; done
g++ -std=c++20 -O1 -w -I. -Iinclude -I$O/cmake/generated tests/test_hy41_module_gate.cpp $O/obj/{hsaco_gate,hsaco_bundle,grid_planner}.o -o $O/test_gate
for m in /srv/dev-bulk/builds/hy41/decode3/hand-en2/mod/*.hsaco; do $O/test_gate $m || echo "GATE FAIL $m"; done
g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o
g++ $O/obj/{hy41_engine,gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $O/hy41_engine; echo engine built
