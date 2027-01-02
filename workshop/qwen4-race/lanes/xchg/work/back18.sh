#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg; R=/srv/dev/opt/therock-7.12
export TMPDIR=$O OPENBLAS_NUM_THREADS=1 SIM_WORKERS=3
ulimit -c 0
nice -n 19 g++ -ffp-contract=off -fno-strict-aliasing -std=c++20 -O2 -Isrc src/swarm-probe/back_batch.cpp -o $O/check-back
nice -n 19 $O/check-back
nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Isrc -x hip -Wno-unused-value -DGPU_PROBE -std=c++20 src/swarm-probe/back_batch.cpp -o $O/sim-back -Wl,-rpath,$R/lib
for run in '30 2' '16 1' '30 0' '30 4'; do
 tail -1 /srv/dev/projects/irongate/sim/VERSIONS
 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/sim-back $run
done
