#!/bin/bash
# The host-only predictor never alters dispatched kernels on a hit. For the
# optional price credit compare 29/30/31/32 rows in the most tile-sensitive head.
set -eu
cd "$(dirname "$0")/.."
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round10
export TMPDIR=${O%/round10}/tmp PYTHONDONTWRITEBYTECODE=1 SIM_WORKERS=2
P=/srv/dev/projects/irongate/sim; R=/srv/dev/opt/therock-7.12
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I$O/base -Isrc -x hip -Wno-unused-value -std=c++20 work/head8.cpp -o "$O/sim" -Wl,-rpath,$R/lib
for rows in 29 30 32 31; do
  echo "$(tail -1 $P/VERSIONS | cut -d' ' -f1) rows=$rows"
  nice -n19 "$P/forecast" "$O/sim" "$rows"
  if grep -q '^TIME INVALID' work/sim10.log;then exit 2;fi
done
echo FINISH
