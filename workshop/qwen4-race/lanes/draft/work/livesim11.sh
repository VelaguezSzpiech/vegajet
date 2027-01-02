#!/bin/bash
# MTP head, all pending logits vs 16.
set -eu
cd "$(dirname "$0")/.."
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round11
export TMPDIR=${O%/round11}/tmp PYTHONDONTWRITEBYTECODE=1 SIM_WORKERS=2
P=/srv/dev/projects/irongate/sim; R=/srv/dev/opt/therock-7.12
nice -n19 $R/bin/hipcc --offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I$O/base -Isrc -x hip -Wno-unused-value -std=c++20 work/live11.cpp -o "$O/live" -Wl,-rpath,$R/lib
for rows in 20 24 16; do
  echo "$(tail -1 $P/VERSIONS | cut -d' ' -f1) rows=$rows"
  nice -n19 "$P/forecast" "$O/live" "$rows" 0
  if grep -q '^TIME INVALID' work/livesim11.log;then exit 2;fi
done
echo FINISH
