#!/bin/bash
set -e
cd "$(dirname "$0")"; export TMPDIR=$PWD/tmp; cd ../src
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/mix; R=/srv/dev/opt/therock-7.12
export SIM_WORKERS=3
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I. -x hip -Wno-unused-value -std=c++20 swarm-probe/mix_hc.cpp -o $O/hc -Wl,-rpath,$R/lib
for m in 30 16; do nice -n19 /srv/dev/projects/irongate/sim/forecast $O/hc $m; done
