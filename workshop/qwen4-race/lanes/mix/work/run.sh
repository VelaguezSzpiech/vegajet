#!/bin/bash
set -e
cd "$(dirname "$0")"; export TMPDIR=$PWD/tmp; W=$PWD; cd ../src
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/mix; R=/srv/dev/opt/therock-7.12
export SIM_WORKERS=3
if [[ "$1" != forecast ]]; then
../../kbuild.sh mix vj_q4_mix
nice -n19 g++ -DQ4_EMU -I. -O2 -ffp-contract=off -std=c++20 swarm-probe/mix.cpp -o $O/check
nice -n19 $O/check
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I. -x hip -Wno-unused-value -std=c++20 swarm-probe/mix.cpp -o $O/probe -Wl,-rpath,$R/lib
fi
for m in 30 16; do for n in ${2:-512 128 2048 8192}; do nice -n19 /srv/dev/projects/irongate/sim/forecast $O/probe $m $n; done; done
