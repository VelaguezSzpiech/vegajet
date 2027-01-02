#!/bin/bash
set -eu
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/xchg; R=/srv/dev/opt/therock-7.12
export TMPDIR=$O OPENBLAS_NUM_THREADS=1 SIM_WORKERS=3
for k in "$@"; do
 nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Isrc -x hip -Wno-unused-value -std=c++20 work/$k.cpp -o $O/$k -Wl,-rpath,$R/lib
 for n in 30 16; do
  case $k in state) cards='12 10';; *) cards=1;; esac
  for v in $cards; do
   echo "$k M=$n V=$v"
   SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/$k $n $v
  done
 done
done
