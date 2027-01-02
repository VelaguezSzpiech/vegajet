#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export TMPDIR=$PWD/work/tmp PYTHONDONTWRITEBYTECODE=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft
R=/srv/dev/opt/therock-7.12
B=$PWD/work/tmp/base
mkdir -p "$B"
git -C src archive d2d44f06 tools/q4 ops/kernels/q4 | tar -x -C "$B"
cd src
nice -n19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -I"$B" -I. -I$R/include ../../../swarm/vj_q4_swarm.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o "$O/screen3"
for k in /srv/dev-bulk/builds/qwen4-swarm/attn/k7/*.co; do
  VEGAJET_ROCM_PATH=$R nice -n19 python3 -B tools/vj_strict_gate.py "$k"
done
echo 'PASS d2d44f06 host and k7 gate'
