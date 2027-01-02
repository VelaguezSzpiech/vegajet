#!/bin/bash
# Private integration headers only; branch integration stays with coordinator.
set -euo pipefail
cd "$(dirname "$0")/.."
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft; R=/srv/dev/opt/therock-7.12
export TMPDIR=$O/tmp PYTHONDONTWRITEBYTECODE=1
B=$O/round5/build
mkdir -p "$TMPDIR" "$B"
git -C src archive 308905ab tools/q4 ops/kernels/q4 | tar -x -C "$B"
git -C src diff 5b4f8b2a -- tools/q4 | (cd "$B";git apply -)
cd src
nice -n19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -I"$B" -I. -I$R/include ../../../swarm/vj_q4_swarm.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o "$O/round5/ab5"
for k in /srv/dev-bulk/builds/qwen4-swarm/attn/k7/*.co; do
  VEGAJET_ROCM_PATH=$R nice -n19 python3 -B tools/vj_strict_gate.py "$k"
done
echo 'PASS 308905ab host + draft and k7 gate'
