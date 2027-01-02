#!/bin/bash
# ebuild.sh   engine with @dmri from w-early (branch hy41/decode3-draft); through ../../../heavy.sh
set -e; cd /srv/dev-bulk/builds/hy41/decode3/w-early; O=/srv/dev-bulk/builds/hy41/decode3/dmri; mkdir -p $O/obj $O/cmake; export TMPDIR=$O OUT=$O
G="g++ -std=c++20 -w -fno-var-tracking --param ggc-min-expand=10 --param ggc-min-heapsize=32768 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
bash tools/hy41_build.sh gates
for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do $G -O2 -c core/$f.cpp -o $O/obj/$f.o; done
$G -O1 -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o; g++ -o $O/hy41_engine $O/obj/*.o -lpthread -ldl; echo engine built
