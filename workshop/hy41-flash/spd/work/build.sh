#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/spd/src
b=$DEV_BULK/builds/hy41; o=$b/s1227b/spd; export TMPDIR=$o/tmp
mkdir -p $o/obj
flags=(--param ggc-min-expand=5 --param ggc-min-heapsize=16384 -std=c++20 -O1 -w -I. -I$b/decode3/climb8/cmake/generated -Iinclude -I/usr/include/libdrm)
for test in serve prefix; do
  ../../heavy.sh g++ "${flags[@]}" tests/test_hy41_${test}.cpp -o $o/test_$test
  $o/test_$test
done
if [[ ${1:-} == tests ]]; then exit; fi
MEM=2500M ../../heavy.sh g++ "${flags[@]}" -DHY41_WITH_PROMPT tools/hy41_engine.cpp -c -o $o/obj/engine.o
p=$b/prod/obj
../../heavy.sh g++ -o $o/hy41_all $o/obj/engine.o $p/{prompt,gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl
../../heavy.sh g++ -o $o/replay_all $o/obj/engine.o $p/{prompt,hsaco_gate,grid_planner}.o $b/prefill/lists/after/gguf.o $b/prefill/order/kfd.o -lpthread -ldl
