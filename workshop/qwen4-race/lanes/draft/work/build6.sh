#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round6; R=/srv/dev/opt/therock-7.12
export TMPDIR=${O%/round6}/tmp PYTHONDONTWRITEBYTECODE=1
B=$O/build;mkdir -p "$TMPDIR" "$B"
git -C src archive b76ba177 tools/q4 ops/kernels/q4 | tar -x -C "$B"
git -C src diff 13aa4065 -- tools/q4 | (cd "$B";git apply -)
# Private build only: cap parallelism of unmeasured repack and warmup. No changes to timed code.
cp ../../swarm/vj_q4_swarm.cpp "$B/bench.cpp"
(cd "$B";git apply --unidiff-zero -) < work/caps6.diff
cd src
nice -n19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -I"$B" -I. -I$R/include "$B/bench.cpp" /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o "$O/ab6"
for k in /srv/dev-bulk/builds/qwen4-swarm/attn/k7/*.co; do
  VEGAJET_ROCM_PATH=$R nice -n19 python3 -B tools/vj_strict_gate.py "$k"
done
echo 'PASS b76ba177 host + draft and k7 gate'
