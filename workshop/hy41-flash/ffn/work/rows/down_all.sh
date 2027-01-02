#!/bin/bash
# down_all.sh NAME   build kernels, checksums, probe, then the forecast; from anywhere
cd /srv/dev/projects/hy41-flash/ffn/codepack; O=/srv/dev-bulk/builds/hy41/ffn/rows; L=../../light.sh
{ timeout 300 $L ../work/rows/down_build.sh && ../work/rows/sums.sh $O/down && python3 -B ../work/rows/regs.py $O/down/*.hsaco && timeout 300 $L ../work/rows/down_probe.sh; } > ../work/rows/$1.build 2>&1 && ../work/rows/down_sim.sh $1 || echo "rc build" >> ../work/rows/$1.log
