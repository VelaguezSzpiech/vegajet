#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/flow/src
O=/srv/dev-bulk/builds/hy41/flow
export OUT=$O/bridge TMPDIR=$O
mkdir -p $OUT/mod
cp $O/mod/{vj_kfd_base,vj_hy41_step}.hsaco $OUT/mod/
KERNELS=vj_hy41_bridge tools/hy41_build.sh gates kernels
python3 -B tools/vj_strict_gate.py --max-vgpr 48 --src ops/kernels/vj_hy41_bridge.hip $OUT/mod/vj_hy41_bridge.hsaco
g++ -std=c++20 -ffp-contract=off -I. -w -DHY41_EMU -O2 tools/hy41_bridge.cpp -o $OUT/emu
$OUT/emu
for f in core/hsaco_gate tools/hy41_bridge; do g++ -ffp-contract=off -std=c++20 -O2 -I. -I$OUT/cmake/generated -Iinclude -I/usr/include/libdrm -c $f.cpp -o $OUT/obj/${f##*/}.o; done
g++ -o $OUT/probe $OUT/obj/{hy41_bridge,hsaco_gate}.o $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl
(cd $OUT/mod; awk '{print $1"  "$3}' SHA256SUMS|sha256sum -c -)
