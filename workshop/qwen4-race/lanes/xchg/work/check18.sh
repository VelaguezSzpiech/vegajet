#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg; R=/srv/dev/opt/therock-7.12
export TMPDIR=$O OPENBLAS_NUM_THREADS=1 SIM_WORKERS=3
ulimit -c 0
nice -n 19 g++ -ffp-contract=off -std=c++20 -O2 -Isrc -I$R/include src/swarm-probe/draft_gather.cpp /srv/dev-bulk/builds/qwen4-swarm/*.o -pthread -o $O/check18
nice -n 19 $O/check18
nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Isrc -x hip -Wno-unused-value -DGPU_PROBE -std=c++20 src/swarm-probe/draft_gather.cpp -o $O/sim18 -Wl,-rpath,$R/lib
for m in 30 16; do
 tail -1 /srv/dev/projects/irongate/sim/VERSIONS
 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/sim18 $m
done
