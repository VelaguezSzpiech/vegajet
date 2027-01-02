#!/bin/bash
# time.sh: builds tools/hy41_attn_time.cpp with the KFD runtime -> /srv/dev-bulk/builds/hy41/attn/hy41_attn_time, and time.sh mod NAME: puts the current objects into mod/NAME  (through ../../light.sh)
set -eu; S=/srv/dev/projects/hy41-flash/attn/src; O=/srv/dev-bulk/builds/hy41/attn; R=/opt/rocm-6.4.1; mkdir -p $O/obj; cd $S
if [ "${1:-}" = mod ]; then mkdir -p $O/mod/$2; for k in window sparse index out; do cp $O/${SFX:-vj_hy41_$k}.hsaco $O/mod/$2/vj_hy41_$k.hsaco; done
  cp $(ls -t /srv/dev-bulk/builds/hy41/*/mod/vj_kfd_base.hsaco | head -1) $O/mod/$2/; cd $O/mod/$2; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS; exit; fi
G=$O/cmake/generated; [ $G/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt ] || cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON > /dev/null; I="-I. -I$G -Iinclude -I/usr/include/libdrm"
for f in gguf_reader kfd_runtime hsaco_bundle hsaco_gate gpu_select host_preflight grid_planner vram_planner; do [ $O/obj/$f.o -nt core/$f.cpp ] && [ $O/obj/$f.o -nt $G/hsaco_gates.inc ] || g++ -std=c++20 -O2 -w $I -c core/$f.cpp -o $O/obj/$f.o; done
g++ -std=c++20 -O2 -w -march=native -D__HIP_PLATFORM_AMD__ $I -isystem $R/include -c tools/hy41_attn_time.cpp -o $O/obj/hy41_attn_time.o
g++ -o $O/hy41_attn_time $O/obj/{hy41_attn_time,gguf_reader,kfd_runtime,hsaco_bundle,hsaco_gate,gpu_select,host_preflight,grid_planner,vram_planner}.o -L$R/lib -lamdhip64 -Wl,-rpath,$R/lib -lpthread -ldl
