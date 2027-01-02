#!/bin/bash
set -euo pipefail
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg; R=/srv/dev/opt/therock-7.12; D=/srv/dev/projects/qwen4-race/swarm
export TMPDIR=$O
H=$O/headers;mkdir -p $H
git -C src archive ${BASE:-2ae4565f} tools/q4 ops/kernels/q4 | tar -xf - -C $H
git -C src diff -U1 fb3f72c8 -- tools/q4/q4_runtime.hpp | patch --fuzz=1 -p1 -d $H
cp src/tools/q4/q4_xchg.hpp $H/tools/q4/
rg 'RecordingTag ar_tag|!sent && ar_tag.split|if \(ar_tag.stripe|ar_tag.record|record_step\(shape,true\)|r = first; r < end;' $H/tools/q4/q4_runtime.hpp
ulimit -c 0
nice -n 19 python3 -B work/record19.py
nice -n 19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -I$H -Isrc -I$R/include $D/vj_q4_swarm.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o $O/ab_xchg
