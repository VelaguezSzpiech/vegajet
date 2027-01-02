#!/bin/bash
set -euo pipefail
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg; R=/srv/dev/opt/therock-7.12; D=/srv/dev/projects/qwen4-race/swarm
export TMPDIR=$O
H=$O/headers;mkdir -p $H
git -C src archive 00616fc5 tools/q4 ops/kernels/q4 | tar -xf - -C $H
git -C src diff -U1 0f150fb3 -- tools/q4/q4_runtime.hpp | patch --fuzz=1 -p1 -d $H
for src in work/dispatch12.cpp $D/vj_q4_swarm.cpp; do
 nice -n 19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -I$H -Isrc -I$R/include $src /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o $O/$(basename $src .cpp)
done
ulimit -c 0
nice -n 19 $O/dispatch12
