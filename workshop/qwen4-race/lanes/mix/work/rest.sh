#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"; export W=$PWD TMPDIR=$PWD/tmp SIM_WORKERS=3 SIM_MEM_GB=6; cd ../src
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/mix; R=/srv/dev/opt/therock-7.12
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I. -x hip -Wno-unused-value -std=c++20 $W/rest.cpp -o $O/rest -Wl,-rpath,$R/lib
for m in 30 16; do echo M=$m; nice -n19 /srv/dev/projects/irongate/sim/forecast $O/rest $m; done
