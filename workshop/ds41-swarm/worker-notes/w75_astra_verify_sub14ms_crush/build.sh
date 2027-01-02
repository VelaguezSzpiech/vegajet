#!/bin/bash
set -eu
export TMPDIR=$PWD/tmp
exec 9<../locks/compile_1.lock
flock 9
B=$PWD/snapshot/build-gpu
cxx=(nice -n15 g++ -std=c++17 -O1 -DNDEBUG -DVEGAJET_VULKAN=0 -ffp-contract=off -fopenmp -I$B/generated -Isnapshot -Isnapshot/include)
libs=(-Wl,--start-group $B/libvegajet_models.a $B/libvegajet_core.a $B/libvj_planner.a -Wl,--end-group -ldl -pthread)
for target; do
case $target in
engine) "${cxx[@]}" -c snapshot/core/vm_engine.cpp -o tmp/engine.o;;
hot) "${cxx[@]}" -c snapshot/core/ds41_dispatch_hot.cpp -o tmp/hot.o;;
probe) "${cxx[@]}" probe.cpp tmp/engine.o tmp/hot.o "${libs[@]}" -o tmp/probe;;
*) "${cxx[@]}" snapshot/tests/$target.cpp tmp/engine.o tmp/hot.o "${libs[@]}" -o tmp/$target;;
esac
done
