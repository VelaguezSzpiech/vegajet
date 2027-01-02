#!/bin/bash
# scan-gate.sh: the engine's gate of src-scan over the handed-over module (through ../../light.sh)
set -eu; cd /srv/dev/projects/hy41-flash/attn/src-scan; W=/srv/dev-bulk/builds/hy41/attn/scangate; G=$W/cmake/generated; I="-I. -I$G -Iinclude"
cmake -S . -B $W/cmake -DVEGAJET_CPU_ONLY=ON > $W/cmake.log 2>&1
for f in hsaco_gate grid_planner vram_planner hsaco_bundle; do g++ -std=c++20 -O1 -w $I -c core/$f.cpp -o $W/$f.o; done
g++ -std=c++20 -O1 -w $I tools/hy41_gatecheck.cpp $W/{hsaco_gate,grid_planner,vram_planner,hsaco_bundle}.o -o $W/check
$W/check /srv/dev-bulk/builds/hy41/attn/handover/vj_hy41_stripe_index.hsaco
