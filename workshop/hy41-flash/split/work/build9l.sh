#!/bin/bash
# build9l.sh   split9 in small steps, each through light.sh (compiles under 480 MiB)
cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split9; mkdir -p $O/obj $O/mod $O/t $O/cmake; export TMPDIR=$O OUT=$O; L="bash ../../light.sh timeout 300"
G="g++ -std=c++20 -w -fno-var-tracking --param ggc-min-expand=10 --param ggc-min-heapsize=32768 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"
$L g++ -std=c++20 -O1 -w -I. tests/test_hy41_real_arms.cpp core/gguf_reader.cpp -o $O/test_lists && echo lists
$L bash tools/hy41_build.sh gates || exit 1
for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do $L $G -O2 -c core/$f.cpp -o $O/obj/$f.o || exit 1; done
$L $G -O1 -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o && g++ -o $O/hy41_engine $O/obj/*.o -lpthread -ldl && echo engine slide $(grep -c VJ_VA_SLIDE $O/hy41_engine)
$L g++ -std=c++20 -O2 -w -I. tests/test_hy41_split_wait.cpp core/gguf_reader.cpp -o $O/test_waits && echo waits
$L g++ -std=c++20 -O1 -w -I. tools/hy41_arm_list.cpp core/gguf_reader.cpp -o $O/arm_list && echo arm_list
