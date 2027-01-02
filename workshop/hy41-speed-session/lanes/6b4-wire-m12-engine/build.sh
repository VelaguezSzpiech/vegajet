#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build cpu
export TMPDIR="$PWD/build" LC_ALL=C
cd source
args=(-std=c++20 -O1 -ffp-contract=off -DHY41_WITH_PROMPT -I. -I../build/cmake/generated -Iinclude -I/usr/include/libdrm)
case ${1:-all} in
libs)
 cmake -S . -B ../build/cmake -DVEGAJET_CPU_ONLY=ON
 for src in tools/hy41_prompt core/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}; do
   o=${src##*/}; g++ "${args[@]}" -c "$src.cpp" -o "../build/${o#hy41_}.o"
 done;;
engine)
 g++ "${args[@]}" -c tools/hy41_engine.cpp -o ../build/engine.o
 g++ -o ../build/hy41_flash ../build/{engine,prompt,gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -pthread -ldl;;
room)
 dest=$(mktemp -d ../cpu/gen.XXXXXX)
 python3 -B /srv/dev/projects/vj-hy41-cert-1229/tools/hy41/slots/cpu_bounded.py . "$dest"
 perl -pi -e 's/slots::expected_taken\(c\)/raw_taken(c)/g' "$dest/cpu_room.cpp"
 mv "$dest"/cpu_* ../cpu/; rmdir "$dest"
 for unit in ../cpu/{cpu_room,cpu_prompt}.cpp core/gguf_reader.cpp /srv/dev/projects/hy41-flash/draft/work/standin/fake_kfd.cpp; do
   g++ "${args[@]}" -DVJ_CPU_STANDIN -ffunction-sections -fdata-sections -c "$unit" -o "../cpu/$(basename "$unit" .cpp).o"
 done
 g++ ../cpu/{cpu_room,cpu_prompt,gguf_reader,fake_kfd}.o -Wl,--gc-sections -lpthread -o ../cpu/room
 python3 -B ../check_room.py;;
test)
 g++ "${args[@]}" -g1 -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -no-pie tests/test_hy41_wide_step.cpp -o ../build/test_wide
 ASAN_OPTIONS=detect_leaks=1 ../build/test_wide;;
all) cd ..; for target in libs engine room test; do bash build.sh "$target"; done;;
esac
