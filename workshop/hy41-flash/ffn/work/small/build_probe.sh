#!/bin/bash
# build_probe.sh   one-card probe of the four small launches into /srv/dev-bulk/builds/hy41/ffn/smallw/probe. Today's modules: those of the traced engine.
set -euo pipefail; R=/srv/dev/projects/hy41-flash; S=/srv/dev-bulk/builds/hy41/ffn/small; O=/srv/dev-bulk/builds/hy41/ffn/smallw/probe; V=/srv/dev-bulk/builds/hy41/decode3/engine_trace1/mod; mkdir -p $O/mod $O/obj
cp -f $V/vj_kfd_base.hsaco $V/vj_hy41_prefill_{attn,step,moe}.hsaco $S/../smallw/small.hsaco $O/mod/; mv $O/mod/small.hsaco $O/mod/vj_hy41_prefill_small.hsaco; cp -f $S/../smallw/small.bin $O/
$R/light.sh cmake -S $S -B $O/cmake -DVEGAJET_CPU_ONLY=ON | tail -1
# card runtime with the one-card test: frozen split commit 20643f1c (w-kfd), as in the probe of the wide reads
K=/srv/dev-bulk/builds/hy41/decode3/w-kfd; mkdir -p $O/inc/core; cp -p $K/core/kfd_device.hpp $O/inc/core/; cp -p $K/core/kfd_runtime.cpp $O/inc/
F="-std=c++20 -O2 -I$O/inc -I$O/cmake/generated -I$S -I$K -I$S/include -I/usr/include/libdrm"; L="kfd_runtime hsaco_bundle gpu_select host_preflight hsaco_gate grid_planner vram_planner"
for f in $L; do [ $O/obj/$f.o -nt $S/core/$f.cpp ] && [ $O/obj/$f.o -nt $O/cmake/generated/hsaco_gates.inc ] || $R/light.sh timeout 100 g++ $F -w -c $([ $f = kfd_runtime ] && echo $O/inc/$f.cpp || echo $S/core/$f.cpp) -o $O/obj/$f.o; done
$R/heavy.sh timeout 200 g++ $F -Wall -Wno-misleading-indentation $S/tools/hy41_prefill_small_probe.cpp $(for f in $L; do echo $O/obj/$f.o; done) -Wl,--gc-sections -lpthread -ldl -o $O/small_probe
(cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
cd $O; sha256sum small_probe small.bin mod/*.hsaco mod/SHA256SUMS > SHA256SUMS; echo built
