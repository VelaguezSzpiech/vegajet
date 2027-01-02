#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round8
export TMPDIR=${O%/round8}/tmp PYTHONDONTWRITEBYTECODE=1 SIM_WORKERS=2
P=/srv/dev/projects/irongate/sim; R=/srv/dev/opt/therock-7.12
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I$O/base -Isrc -x hip -Wno-unused-value -std=c++20 work/head8.cpp -o "$O/sim" -Wl,-rpath,$R/lib
for rows in 37 32 34; do
  echo "$(tail -1 $P/VERSIONS | cut -d' ' -f1) rows=$rows"
  nice -n19 "$P/forecast" "$O/sim" "$rows"
  if grep -q '^TIME INVALID' work/sim8.log;then exit 2;fi
done
echo FINISH
