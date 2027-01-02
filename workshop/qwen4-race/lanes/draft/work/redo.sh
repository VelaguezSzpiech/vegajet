#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export TMPDIR=$PWD/work/tmp PYTHONDONTWRITEBYTECODE=1 SIM_WORKERS=3
P=/srv/dev/projects/irongate/sim
R=/srv/dev/opt/therock-7.12
F=(--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -Iwork/tmp/base -Isrc -x hip -Wno-unused-value -std=c++20)
nice -n19 $R/bin/hipcc "${F[@]}" work/forecast.cpp -o work/tmp/plan -Wl,-rpath,$R/lib
nice -n19 $R/bin/hipcc "${F[@]}" work/tail_probe.cpp -o work/tmp/tail_probe -Wl,-rpath,$R/lib
for run in 'plan 16' 'plan 30' 'tail_probe 16' 'tail_probe 30' 'plan 32' 'plan 60' 'plan 96' 'tail_probe 29' 'tail_probe 54'; do
 version=$(tail -1 "$P/VERSIONS" | cut -d' ' -f1)
 echo "$version $run"
 nice -n19 "$P/forecast" work/tmp/$run
 if grep -q 'TIME INVALID' work/redo.log;then exit 2;fi
done
echo FINISH
