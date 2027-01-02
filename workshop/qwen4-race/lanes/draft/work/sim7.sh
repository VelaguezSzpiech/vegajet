#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round7
export TMPDIR=${O%/round7}/tmp PYTHONDONTWRITEBYTECODE=1 SIM_WORKERS=2
P=/srv/dev/projects/irongate/sim; R=/srv/dev/opt/therock-7.12
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I$O/base -Isrc -x hip -Wno-unused-value -std=c++20 work/head7.cpp -o "$O/sim" -Wl,-rpath,$R/lib
for n in 30 16; do for mode in 1 0; do
  echo "$(tail -1 $P/VERSIONS | cut -d' ' -f1) n=$n extras=$mode"
  nice -n19 "$P/forecast" "$O/sim" "$n" "$mode"
  if grep -q '^TIME INVALID' work/sim7.log;then exit 2;fi
done;done
echo FINISH
