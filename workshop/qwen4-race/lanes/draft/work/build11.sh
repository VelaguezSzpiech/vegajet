#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round11; R=/srv/dev/opt/therock-7.12
export TMPDIR=${O%/round11}/tmp PYTHONDONTWRITEBYTECODE=1
B=$O/build;mkdir -p "$TMPDIR" "$B"
git -C src archive 2ae4565f tools/q4 ops/kernels/q4 | tar -x -C "$B"
git -C src diff be047579 -- tools/q4 | (cd "$B";git apply -)
cp ../../swarm/vj_q4_swarm.cpp "$B/bench.cpp"
(cd "$B";git apply --unidiff-zero -) < work/caps6.diff
cd src
nice -n19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -I"$B" -I. -I$R/include "$B/bench.cpp" /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o "$O/ab11"
for k in /srv/dev-bulk/builds/qwen4-swarm/attn/k7/*.co; do
  VEGAJET_ROCM_PATH=$R nice -n19 python3 -B tools/vj_strict_gate.py "$k"
done
echo 'PASS 2ae4565f host + balance and k7 gate'
