#!/bin/bash
# whole prefill engine with --split and --two-rows into /srv/dev-bulk/builds/hy41/pq2/engine. CPU only. Steps: kernels engine dry (default: all)
set -euo pipefail
W=$(cd "$(dirname "$0")" && pwd); S=$(realpath $W/../src); R=/srv/dev/projects/hy41-flash; B=/srv/dev-bulk/builds/hy41/pq2; O=$B/engine; V=/srv/dev-bulk/builds/hy41/prefill/engine_v7/mod
mkdir -p $O/mod $O/obj; [ $# -gt 0 ] || set -- kernels engine dry
for step in "$@"; do case $step in
kernels) $W/build.sh split rows2
  (cd $V && awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c --quiet)
  cp $V/*.hsaco $O/mod/; cp $B/mod/vj_hy41_prefill_{split,rows2}.hsaco $O/mod/
  (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS);;
engine) $R/light.sh cmake -S $S -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -n 1; I="-I$S -I$O/cmake/generated -I$S/include -I/usr/include/libdrm"; rm -f $O/hy41_prefill_engine
  $R/light.sh g++ -std=c++20 -O2 -Wall -Wextra -Wno-unused-parameter $I -c $S/tools/hy41_prefill_engine.cpp -o $O/obj/hy41_prefill_engine.o
  for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do
    [ $O/obj/$f.o -nt $S/core/$f.cpp ] && [ $O/obj/$f.o -nt $O/cmake/generated/hsaco_gates.inc ] || $R/light.sh g++ -std=c++20 -O2 -w $I -c $S/core/$f.cpp -o $O/obj/$f.o; done
  $R/light.sh g++ -o $O/hy41_prefill_engine $O/obj/*.o -lpthread -ldl; grep -ca VJ_VA_SLIDE $O/hy41_prefill_engine;;
dry) . $W/engine_args.sh; mkdir -p $O/dump-dry; for n in 32 96 128; do for m in whole both; do echo "== $n $m"; engine_args $n $m $O/dump-dry; timeout 300 $R/light.sh $O/hy41_prefill_engine --dry "${A[@]}"; done; done;;
esac; done; echo "BUILD DONE $*"
