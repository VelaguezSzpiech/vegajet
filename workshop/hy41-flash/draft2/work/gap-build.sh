#!/bin/bash
# gap-build.sh   queue test, engine object and stand-in of w4 for the CPU replay (no card program)
B=/srv/dev-bulk/builds/hy41/draft2; O=$B/gap; cd $B/w4; export TMPDIR=$O; I="-I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"; G="g++ --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O2"
for f in kfd_runtime gguf_reader hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do $G -w $I -c core/$f.cpp -o $O/obj/$f.o || exit 1; done
$G -w $I tests/test_hy41_ahead_queue.cpp $O/obj/{kfd_runtime,hsaco_bundle,hsaco_gate,vram_planner,grid_planner}.o -o $O/test_queue -lpthread -ldl || exit 1
g++ -std=c++20 -O2 -w $I tests/test_hy41_row_decode.cpp -o $O/test_dec && timeout 100 $O/test_dec || exit 1
timeout 300 $O/test_queue || exit 1
$G -Wall -Wextra $I -c tools/hy41_engine.cpp -o $O/obj/hy41_engine.o || exit 1
$G -w $I -c tests/hy41_replay_kfd.cpp -o $O/replay_kfd.o && g++ $O/obj/{hy41_engine,gguf_reader}.o $O/replay_kfd.o -lpthread -ldl -o $O/replay
echo rc=$?
