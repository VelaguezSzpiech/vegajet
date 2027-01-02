#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round9
export TMPDIR=${O%/round9}/tmp PYTHONDONTWRITEBYTECODE=1 SIM_WORKERS=2
P=/srv/dev/projects/irongate/sim; R=/srv/dev/opt/therock-7.12
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Isrc -x hip -Wno-unused-value -std=c++20 -DGPU_PROBE src/swarm-probe/draft_upload.cpp -o "$O/sim" -Wl,-rpath,$R/lib
for rows in 29 32; do for mode in 0 1; do
  echo "$(tail -1 $P/VERSIONS | cut -d' ' -f1) rows=$rows mode=$mode"
  nice -n19 "$P/forecast" "$O/sim" "$rows" "$mode"
  if grep -q '^TIME INVALID' work/sim9-final.log;then exit 2;fi
done;done
echo FINISH
