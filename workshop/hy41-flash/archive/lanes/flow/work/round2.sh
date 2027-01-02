#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/flow/src
O=/srv/dev-bulk/builds/hy41/flow; export TMPDIR=$O
F=(-O2 -std=c++20 -I. -Iinclude -I/usr/include/libdrm -I$O/cmake/generated)
g++ "${F[@]}" tools/hy41_pair.cpp $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $O/pair2
$O/pair2 --dry
(cd $O/mod; awk '{print $1"  "$3}' SHA256SUMS|sha256sum -c -)
g++ "${F[@]}" tests/test_hy41_replay.cpp $O/obj/gguf_reader.o -o $O/replay2
$O/replay2
g++ "${F[@]}" -fsyntax-only tools/hy41_flow_probe.cpp
echo PASS-runner-compile
