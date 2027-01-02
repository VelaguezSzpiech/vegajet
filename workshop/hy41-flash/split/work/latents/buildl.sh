#!/bin/bash
# buildl.sh   probe hy41_prefill_latents_probe and its modules in split9/l64; the hash list is written last
set -euo pipefail; S=/srv/dev-bulk/builds/hy41/split9; W=$S/wk; O=$S/l64; H=$S/l64; R=/srv/dev/projects/hy41-flash; V=/srv/dev-bulk/builds/hy41/prefill/engine_v16/mod; mkdir -p $O/mod $O/obj; export TMPDIR=$O PYTHONDONTWRITEBYTECODE=1; rm -f $O/SHA256SUMS; cd $W
cmp ops/kernels/vj_hy41_prefill_vals_same.hip $R/split/work/latents/vj_hy41_prefill_vals_same.hip; cp -f $V/vj_hy41_prefill_attn.hsaco $S/p128/mod/c3.hsaco $S/p128/mod/vj_kfd_base.hsaco $S/at/vj_hy41_prefill_vals_same.hsaco $O/mod/
F="-std=c++20 -O2 -I. -I$H/cmake/generated -Iinclude -I/usr/include/libdrm"; L="kfd_runtime hsaco_bundle gpu_select host_preflight hsaco_gate grid_planner vram_planner"
[ $O/cmake/generated/hsaco_gates.inc -nt ops/kernels/hsaco_gates.txt ] || $R/light.sh cmake -S . -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
for f in $L; do [ $O/obj/$f.o -nt core/$f.cpp ] && [ $O/obj/$f.o -nt $O/cmake/generated/hsaco_gates.inc ] || $R/light.sh timeout 100 g++ $F -w -c core/$f.cpp -o $O/obj/$f.o; done
$R/light.sh timeout 100 g++ $F -Wall -Wno-misleading-indentation tools/hy41_prefill_latents_probe.cpp $(for f in $L; do echo $H/obj/$f.o; done) -Wl,--gc-sections -lpthread -ldl -o $O/latents_probe
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS); cd $O; sha256sum latents_probe mod/*.hsaco mod/SHA256SUMS > SHA256SUMS; echo built
