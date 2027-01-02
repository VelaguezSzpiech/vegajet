#!/bin/bash
# build_one.sh   one-card probe of the one launch (idea A) into /srv/dev-bulk/builds/hy41/decode3/wide. Kernel, probe: branch hy41/decode3-wide; card runtime: frozen split commit 20643f1c (w-kfd), as in heads64a.
set -euo pipefail; R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/decode3/w-one; K=/srv/dev-bulk/builds/hy41/decode3/w-kfd; O=/srv/dev-bulk/builds/hy41/decode3/once; V=/srv/dev-bulk/builds/hy41/prefill/engine_v18/mod; H=/srv/dev-bulk/builds/hy41/split9/h64/mod; mkdir -p $O/mod $O/obj; export TMPDIR=$O; rm -f $O/SHA256SUMS
cp -f $V/vj_hy41_prefill_expert.hsaco /srv/dev-bulk/builds/hy41/decode3/engine_wide1/mod/vj_hy41_prefill_wide.hsaco $O/isa/vj_hy41_prefill_one.hsaco $O/isa/vj_hy41_probe_junk.hsaco $H/vj_kfd_base.hsaco $O/mod/; rm -f $O/wide.bin
$R/light.sh cmake -S $S -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
F="-std=c++20 -O2 -I$O/cmake/generated -I$K -I$K/include -I$S -I/usr/include/libdrm"; L="kfd_runtime hsaco_bundle gpu_select host_preflight hsaco_gate grid_planner vram_planner"
for f in $L; do $R/light.sh timeout 100 g++ $F -w -c $K/core/$f.cpp -o $O/obj/$f.o; done
$R/light.sh timeout 100 g++ $F -Wall -Wno-misleading-indentation $S/tools/hy41_prefill_one_probe.cpp $(for f in $L; do echo $O/obj/$f.o; done) -Wl,--gc-sections -lpthread -ldl -o $O/one_probe
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
cd $O; sha256sum one_probe one.bin tiles.txt mod/*.hsaco mod/SHA256SUMS > SHA256SUMS; echo built
