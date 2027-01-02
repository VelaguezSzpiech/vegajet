#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"; W=$PWD; cd ../src
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/mix; R=/srv/dev/opt/therock-7.12; mkdir -p "$O/tmp"; export TMPDIR=$O/tmp
src=swarm-probe/mix_screen7.cpp
F=(--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I. -x hip -Wno-unused-value -std=c++20)
nice -n19 $R/bin/hipcc "${F[@]}" --genco $src -o $O/screen7.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/screen7.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/screen7.co
VEGAJET_ROCM_PATH=$R nice -n19 python3 tools/vj_strict_gate.py $O/screen7.co >$W/screen7.gate || { grep FAIL $W/screen7.gate; exit 1; }
grep -E 'mix_group32|mixdown|down_quarter|set_rows' $W/screen7.gate
nice -n19 $R/bin/hipcc "${F[@]}" $src -o $O/screen7 -Wl,-rpath,$R/lib -pthread
