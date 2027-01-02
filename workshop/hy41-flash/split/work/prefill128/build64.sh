#!/bin/bash
# build64.sh   probe hy41_prefill_rows64_probe, modules and data in split9/p64; the hash list is written last
set -euo pipefail; S=/srv/dev-bulk/builds/hy41/split9; W=$S/wk; O=$S/p64; P=$S/p128; R=/srv/dev/projects/hy41-flash; V=/srv/dev-bulk/builds/hy41/prefill/engine_v15/mod; mkdir -p $O/mod $O/obj; export TMPDIR=$O PYTHONDONTWRITEBYTECODE=1; rm -f $O/SHA256SUMS; cd $W
cp -f $V/vj_hy41_prefill_gemm.hsaco $V/vj_hy41_prefill_attn.hsaco $V/vj_hy41_pq_cache.hsaco $P/dense/vj_hy41_prefill_dense.hsaco $P/dense/vals.hsaco $P/mod/c3.hsaco $P/mod/vj_kfd_base.hsaco $O/mod/; [ -e $O/layer30.bin ] || ln $P/layer30.bin $O/layer30.bin
[ -e $O/vals.bin ] || $R/light.sh timeout 100 python3 $R/split/work/prefill128/prep_vals.py $O/vals.bin
[ $O/cmake/generated/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt ] || $R/light.sh cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
F="-std=c++20 -O2 -I. -I$O/cmake/generated -Iinclude -I/usr/include/libdrm"; L="kfd_runtime hsaco_bundle gpu_select host_preflight hsaco_gate grid_planner vram_planner"
for f in $L; do [ $O/obj/$f.o -nt core/$f.cpp ] && [ $O/obj/$f.o -nt $O/cmake/generated/hsaco_gates.inc ] || $R/light.sh timeout 100 g++ $F -w -c core/$f.cpp -o $O/obj/$f.o; done
$R/light.sh timeout 100 g++ $F -Wall -Wno-misleading-indentation tools/hy41_prefill_rows64_probe.cpp $(for f in $L; do echo $O/obj/$f.o; done) -Wl,--gc-sections -lpthread -ldl -o $O/rows64_probe
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
cd $O; sha256sum rows64_probe layer30.bin vals.bin mod/*.hsaco mod/SHA256SUMS > SHA256SUMS; echo built
