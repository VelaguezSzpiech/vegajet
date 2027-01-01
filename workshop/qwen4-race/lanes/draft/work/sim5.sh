#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
B=/srv/dev-bulk/builds/qwen4-swarm/lanes/draft/round5
P=/srv/dev/projects/irongate/sim
export TMPDIR=${B%/round5}/tmp SIM_WORKERS=2 PYTHONDONTWRITEBYTECODE=1
for run in 'forecast 16' 'querysim 52 52' 'querysim 52 30' 'querysim 30 30' 'querysim 30 16'; do
  echo "$(tail -1 "$P/VERSIONS" | cut -d' ' -f1) $run"
  nice -n19 "$P/forecast" "$B"/$run
  if grep -q 'TIME INVALID' work/sim5.log;then exit 2;fi
done
echo FINISH
