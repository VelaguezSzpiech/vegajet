#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
out=$(realpath -m "${1:?absolute build dir}")
mkdir -p "$out/obj"
export TMPDIR="$out"
cmake -S . -B "$out/cmake" -DVEGAJET_CPU_ONLY=ON
flags=(-std=c++20 -I. -I"$out/cmake/generated" -Iinclude -I/usr/include/libdrm)
for part in engine prompt; do
    g++ "${flags[@]}" -O1 --param ggc-min-expand=5 --param ggc-min-heapsize=16384 -DHY41_WITH_PROMPT -c "tools/hy41_$part.cpp" -o "$out/obj/$part.o"
done
for part in hsaco_gate grid_planner gguf_reader kfd_runtime hsaco_bundle gpu_select host_preflight vram_planner; do
    g++ "${flags[@]}" -O2 -c "core/$part.cpp" -o "$out/obj/$part.o"
done
g++ -o "$out/hy41_flash" "$out"/obj/{engine,prompt,hsaco_gate,grid_planner,gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o -lpthread -ldl
sha256sum "$out/hy41_flash"
