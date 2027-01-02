#!/bin/bash
# build31.sh   card program of 1e9e7784 (worktree w6) into eng31; modules and code lists are copies of decode3/climb8
B=/srv/dev-bulk/builds/hy41/draft2; O=$B/eng31; cd $B/w6 || exit 1; [ -z "$(git status --short core tools ops)" ] || { echo "sources changed"; exit 1; }; git log --oneline -1; export TMPDIR=$O/tmp
F="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
timeout 900 $F -Wall -Wextra -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o || exit 1
for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do timeout 600 $F -w -c core/$f.cpp -o $O/obj/$f.o || exit 1; done
g++ -o $O/hy41_engine $O/obj/*.o -lpthread -ldl || exit 1; sha256sum $O/hy41_engine; echo rc=0
