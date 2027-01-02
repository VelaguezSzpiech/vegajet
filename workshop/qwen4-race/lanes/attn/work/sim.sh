#!/bin/bash
set -e
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/attn
R=/srv/dev/opt/therock-7.12
cd src
nice -n 19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I. -x hip -Wno-unused-value -std=c++20 swarm-probe/index.cpp -o $O/index -Wl,-rpath,$R/lib
for m in ${ROWS:-30 16}; do for i in ${MODES:-0 1 2}; do SIM_WORKERS=3 nice -n 19 /srv/dev/projects/irongate/sim/forecast $O/index $m $i >../work/f$m-$i.log 2>&1; done; done
