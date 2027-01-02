#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft
mkdir -p "$O/tmp"
export TMPDIR=$O/tmp PYTHONDONTWRITEBYTECODE=1 SIM_WORKERS=3
P=/srv/dev/projects/irongate/sim
R=/srv/dev/opt/therock-7.12
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Iwork/tmp/base -Isrc -x hip -Wno-unused-value -std=c++20 work/forecast.cpp -o "$O/skew" -Wl,-rpath,$R/lib
for rows in 16 30; do
  for dist in 0 1 2 3; do
    echo "$(tail -1 "$P/VERSIONS" | cut -d' ' -f1) rows=$rows dist=$dist"
    nice -n19 "$P/forecast" "$O/skew" "$rows" "$dist"
    if grep -q 'TIME INVALID' work/skew.log;then exit 2;fi
  done
done
echo FINISH
