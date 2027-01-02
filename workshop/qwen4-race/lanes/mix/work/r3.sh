#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"; W=$PWD; cd ../src
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/mix; R=/srv/dev/opt/therock-7.12; S=/srv/dev/projects/irongate/sim
mkdir -p $O/tmp; export TMPDIR=$O/tmp SIM_WORKERS=3 SIM_MEM_GB=6
compile() { nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I. -x hip -Wno-unused-value -std=c++20 "$1" -o $O/$2 -Wl,-rpath,$R/lib; }
bench() { local f=$1; shift; echo "$f $* $(tail -1 $S/VERSIONS | cut -d' ' -f1)"; nice -n19 $S/forecast $O/$f "$@"; }
case "$1" in
base) compile swarm-probe/mix_hc.cpp b3; for m in 30 16; do bench b3 $m; done;;
up) compile $W/mix_up.cpp u3; for m in 30 16; do bench u3 $m; done;;
r1) compile $W/r1mix.cpp r3; for m in 30 16; do for n in 0 128 512 2048 8192; do bench r3 $m $n; done; done;;
head) compile swarm-probe/mix_head.cpp h3; for m in 30 16; do bench h3 $m; done;;
rest) compile $W/rest.cpp rest3; for m in 30 16; do echo M=$m; bench rest3 $m; done;;
*) exit 1;;
esac
