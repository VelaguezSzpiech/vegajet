#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/source"
export TMPDIR="$PWD/../build" LC_ALL=C
args=(-std=c++20 -O2 -ffp-contract=off -DHY41_WITH_PROMPT -I. -I../build/cmake/generated -Iinclude -I/usr/include/libdrm)
case ${1:-engine} in
libs)
 cmake -S . -B ../build/cmake -DVEGAJET_CPU_ONLY=ON
 for src in tools/hy41_prompt core/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}; do
   o=${src##*/}; g++ "${args[@]}" -c "$src.cpp" -o "../build/${o#hy41_}.o"
 done;;
engine)
 g++ "${args[@]}" -c tools/hy41_engine.cpp -o ../build/engine.o
 g++ -o ../build/hy41_flash ../build/{engine,prompt,gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -pthread -ldl;;
test)
 g++ "${args[@]}" -O1 -g1 -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie tests/test_hy41_wide_step.cpp -o ../build/test_wide
 ASAN_OPTIONS=detect_leaks=1 ../build/test_wide;;
release)
 g++ "${args[@]}" tests/test_hy41_wide_step.cpp -o ../build/test_release
 ../build/test_release;;
esac
echo "PASS $1"
