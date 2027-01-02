#!/bin/bash
set -euo pipefail
cd "$DEV_PROJECTS/hy41-flash/spg/src"
b=$DEV_BULK/builds/hy41; o=$b/s1227b/spg; m=$b/s1227b/spd/merge3; p=$b/prod
export TMPDIR=$o/tmp
f=(-std=c++20 -I. -I"$m/cmake/generated" -Iinclude -I/usr/include/libdrm -O1 -DHY41_SESSION_CACHE)
if [[ ${1:-all} == all ]]; then
MEM=2500M ../../heavy.sh g++ "${f[@]}" -w --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -DHY41_WITH_PROMPT tools/hy41_engine.cpp -c -o "$o/engine.o"
fi
../../heavy.sh g++ "${f[@]}" -Wall -Wextra -c core/hy41_sessions.cpp -o "$o/sessions.o"
base=("$o/engine.o" "$o/sessions.o" "$m/obj/prompt.o" "$m/obj/hsaco_gate.o" "$p/obj/grid_planner.o")
g++ -o "$o/replay_all" "${base[@]}" "$b/prefill/lists/after/gguf.o" "$b/prefill/order/kfd.o" -lpthread -ldl -lcrypto
g++ -o "$o/hy41_all" "${base[@]}" "$p"/obj/{gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o -lpthread -ldl -lcrypto
