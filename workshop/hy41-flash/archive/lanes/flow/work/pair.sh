#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/flow/src
export OUT=/srv/dev-bulk/builds/hy41/flow TMPDIR=/srv/dev-bulk/builds/hy41/flow
O=$OUT
KERNELS=vj_hy41_pair tools/hy41_build.sh kernels
python3 -B tools/vj_strict_gate.py --max-vgpr 48 --src ops/kernels/vj_hy41_pair.hip $O/mod/vj_hy41_pair.hsaco
for f in core/hsaco_gate tools/hy41_pair; do g++ -std=c++20 -O2 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm -c $f.cpp -o $O/obj/${f##*/}.o; done
g++ -o $O/hy41_pair $O/obj/{hy41_pair,gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl
$O/hy41_pair --dry
