#!/bin/bash
# probe.sh gates | link     (through ../../../light.sh). g++ replaces the old program; if it fails the script stops here.
set -eu; cd /srv/dev/projects/hy41-flash/mtp3/src; O=/srv/dev-bulk/builds/hy41/mtp3; G=$O/cmake/generated; mkdir -p $O/obj $O/tmp $O/cmake; export TMPDIR=$O/tmp; I="-I. -I$G -Iinclude -I/usr/include/libdrm"; P="--param ggc-min-expand=5 --param ggc-min-heapsize=16384"
case $1 in
gates) cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON > $O/cmake.log 2>&1 || { tail -5 $O/cmake.log; exit 1; }; touch $G/hsaco_gates.inc
  for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do timeout 400 g++ $P -std=c++20 -O1 -w $I -c core/$f.cpp -o $O/obj/$f.o; done; echo gates done;;
link) test $O/obj/hsaco_gate.o -nt ops/kernels/hsaco_gates.txt
  timeout 400 g++ $P -std=c++20 -O1 -w -ffp-contract=off $I tools/$2.cpp $O/obj/{gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -lpthread -ldl -o $O/$2
  cp -u /srv/dev-bulk/builds/hy41/synth/real26/mod/{vj_kfd_base,vj_hy41_beside,vj_hy41_lin,vj_hy41_q8s_attn}.hsaco $O/mod/
  cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS; echo linked;;
esac
