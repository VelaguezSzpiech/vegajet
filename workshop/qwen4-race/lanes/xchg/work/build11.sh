#!/bin/bash
# Header-only test overlay; coordinator ec3f3c8c, including local index and selection changes.
set -euo pipefail
L=xchg; B=/srv/dev/projects/qwen4-race/lanes; D=/srv/dev/projects/qwen4-race/swarm; R=/srv/dev/opt/therock-7.12
X=/srv/dev-bulk/builds/qwen4-swarm/lanes/$L
export TMPDIR=$X
cd $B/$L/src
H=$X/headers; mkdir -p $H/tools/q4 $H/ops/kernels/q4
git archive ec3f3c8c tools/q4 ops/kernels/q4 | tar -xf - -C $H
git diff -U2 cd9f9bea -- tools/q4/q4_runtime.hpp | patch --fuzz=0 -p1 -d $H
cp tools/q4/q4_xchg.hpp $H/tools/q4/
cp ops/kernels/q4/q4_abi_xchg.hpp $H/ops/kernels/q4/
nice -n 19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -I$H -I. -I$R/include $D/vj_q4_swarm.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o $X/ab_$L
