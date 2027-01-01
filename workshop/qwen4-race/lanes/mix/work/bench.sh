#!/bin/bash
set -eu
cd "$(dirname "$0")"; cd ../src
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/mix; R=/srv/dev/opt/therock-7.12
mkdir -p $O/tmp; export TMPDIR=$O/tmp SIM_WORKERS=3 SIM_MEM_GB=6
tail -1 /srv/dev/projects/irongate/sim/VERSIONS
src=swarm-probe/mix_$1.cpp
../../kbuild.sh mix vj_q4_mix
nice -n19 g++ -DQ4_EMU -I. -O2 -ffp-contract=off -std=c++20 $src -o $O/check
nice -n19 $O/check
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I. -x hip -Wno-unused-value -std=c++20 $src -o $O/probe -Wl,-rpath,$R/lib
for m in 30 16; do nice -n19 /srv/dev/projects/irongate/sim/forecast $O/probe $m; done
