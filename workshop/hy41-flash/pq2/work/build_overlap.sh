#!/bin/bash
# Probe of the overlap: modules, table of kernels, program. CPU only.
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); S=$(realpath $W/../src); R=/srv/dev/projects/hy41-flash; O=/srv/dev-bulk/builds/hy41/pq2; mkdir -p $O/obj
$W/build.sh split
[ -s $O/mod/vj_kfd_base.hsaco ] || cp /srv/dev-bulk/builds/hy41/prefill/engine_v7/mod/vj_kfd_base.hsaco $O/mod/
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS)
$R/light.sh cmake -S $S -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -n 2
F="-std=c++20 -O2 -I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"
$R/light.sh bash -c "set -e; g++ $F -Wall -Wextra -Wno-unused-parameter -Wno-misleading-indentation -c $S/tools/hy41_prefill_overlap.cpp -o $O/obj/overlap.o"
for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do $R/light.sh g++ $F -w -c $S/core/$f.cpp -o $O/obj/$f.o; done
$R/light.sh g++ -o $O/hy41_prefill_overlap $O/obj/*.o -lpthread -ldl
for n in 96 128; do timeout 60 $O/hy41_prefill_overlap --mod $O/mod --rows $n --dry; done
(cd $O; sha256sum hy41_prefill_overlap mod/*.hsaco > SHA256SUMS)
