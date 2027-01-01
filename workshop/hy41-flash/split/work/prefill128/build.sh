#!/bin/bash
# build.sh   probe and code objects of hy41_prefill_diag_probe; the hash list is written last
set -euo pipefail; W=/srv/dev-bulk/builds/hy41/split9/wk; S=/srv/dev-bulk/builds/hy41/split9; O=$S/p128; R=/srv/dev/projects/hy41-flash; export TMPDIR=$O; mkdir -p $O/mod $O/obj; rm -f $O/SHA256SUMS; cd $W
cp -f $O/j3.hsaco $O/c3.hsaco /srv/dev-bulk/builds/hy41/prefill/engine_v13/mod/vj_hy41_prefill_gemm.hsaco $S/engrt/mod/vj_kfd_base.hsaco $O/mod/
[ $O/cmake/generated/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt ] || $R/light.sh cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
F="-std=c++20 -O2 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"; L="kfd_runtime hsaco_bundle gpu_select host_preflight hsaco_gate grid_planner vram_planner"
for f in $L; do [ $O/obj/$f.o -nt core/$f.cpp ] && [ $O/obj/$f.o -nt $O/cmake/generated/hsaco_gates.inc ] || $R/light.sh timeout 100 g++ $F -w -c core/$f.cpp -o $O/obj/$f.o; done
$R/light.sh timeout 100 g++ $F -Wall -Wno-misleading-indentation tools/hy41_prefill_diag_probe.cpp $(for f in $L; do echo $O/obj/$f.o; done) -Wl,--gc-sections -lpthread -ldl -o $O/diag_probe
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
cd $O; sha256sum diag_probe layer30.bin mod/*.hsaco mod/SHA256SUMS > SHA256SUMS; echo built
