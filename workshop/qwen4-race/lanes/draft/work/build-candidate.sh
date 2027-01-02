#!/bin/bash
# Build only; do not merge any git branches. Apply the draft changes to a private header snapshot.
set -euo pipefail
cd "$(dirname "$0")/.."
export TMPDIR=$PWD/work/tmp PYTHONDONTWRITEBYTECODE=1
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft
R=/srv/dev/opt/therock-7.12
B=$PWD/work/tmp/candidate
mkdir -p "$B"
git -C src archive d2d44f06 tools/q4 ops/kernels/q4 | tar -x -C "$B"
git -C src diff 2e9518d2 4b5d8bd4 -- tools/q4 | (cd "$B"; git apply -)
cd src
nice -n19 g++ -O2 -g1 -fno-omit-frame-pointer -rdynamic -std=c++20 -I"$B" -I. -I$R/include ../../../swarm/vj_q4_swarm.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -L$R/lib -lhsa-runtime64 -pthread -Wl,-rpath,$R/lib -o "$O/ab3"
echo 'PASS d2d44f06 + 9df1ceec + 31355ab4 + 4b5d8bd4 host'
