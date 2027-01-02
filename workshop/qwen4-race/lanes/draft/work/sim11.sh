#!/bin/bash
# The host-only predictor never alters dispatched kernels on a hit. For the
# optional price credit compare 26 through 30 and 32 rows in the most tile-sensitive head.
set -eu
cd "$(dirname "$0")/.."
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round11
export TMPDIR=${O%/round11}/tmp PYTHONDONTWRITEBYTECODE=1 SIM_WORKERS=2
P=/srv/dev/projects/irongate/sim; R=/srv/dev/opt/therock-7.12
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I$O/base -Isrc -x hip -Wno-unused-value -std=c++20 work/head8.cpp -o "$O/sim" -Wl,-rpath,$R/lib
for rows in 30 28 27 29 32 26; do
  echo "$(tail -1 $P/VERSIONS | cut -d' ' -f1) rows=$rows"
  nice -n19 "$P/forecast" "$O/sim" "$rows"
  if grep -q '^TIME INVALID' work/sim11.log;then exit 2;fi
done
echo FINISH
