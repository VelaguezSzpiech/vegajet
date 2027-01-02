#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"; W=$PWD; cd ../src
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/mix; R=/srv/dev/opt/therock-7.12; mkdir -p "$O/tmp"; export TMPDIR=$O/tmp SIM_WORKERS=3 SIM_MEM_GB=6
src=swarm-probe/mix_duo.cpp
F=(--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I. -x hip -Wno-unused-value -std=c++20)
nice -n19 $R/bin/hipcc "${F[@]}" --genco -DMIX_SCREEN $src -o $O/screen8.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/screen8.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/screen8.co
VEGAJET_ROCM_PATH=$R nice -n19 python3 tools/vj_strict_gate.py $O/screen8.co >$W/screen8.gate || { grep FAIL $W/screen8.gate; exit 1; }
grep -E 'mix_late|down_quarter|hc_five|hc_ahead|hc_twins(0|8)_3' $W/screen8.gate
nice -n19 $R/bin/hipcc "${F[@]}" -DMIX_SCREEN $src -o $O/screen8 -Wl,-rpath,$R/lib -pthread
nice -n19 $R/bin/hipcc "${F[@]}" $src -o $O/duo8 -Wl,-rpath,$R/lib
tail -1 /srv/dev/projects/irongate/sim/VERSIONS
for m in 30 16; do nice -n19 /srv/dev/projects/irongate/sim/forecast $O/duo8 $m; done
