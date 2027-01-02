#!/bin/bash
set -eu
export TMPDIR=$PWD/build
base=$PWD/../../../cert-1229-1229/slots/serve/tag-host-a1/build
python3 -B build/manifest.py
(cd build && cmake -P manifest.cmake)
git -C source apply --check ../build/manifest.patch
g++ -std=c++20 -O2 -Isource -Isource/include -Ibuild/generated -c source/core/hsaco_gate.cpp -o build/hsaco_gate.o
g++ -std=c++20 -Isource build/runtime_gate.cpp build/hsaco_gate.o "$base"/obj/grid_planner.o -o build/runtime_gate
build/runtime_gate
cd source
g++ -std=c++20 -I. -I../build/generated -Iinclude -I/usr/include/libdrm -O1 -DHY41_WITH_PROMPT -c tools/hy41_engine.cpp -o ../build/engine.o
g++ -o ../build/hy41_flash ../build/engine.o ../../../build/prompt.o ../build/hsaco_gate.o "$base"/obj/{grid_planner,gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,vram_planner}.o -lpthread -ldl
echo 'PASS C++20'
