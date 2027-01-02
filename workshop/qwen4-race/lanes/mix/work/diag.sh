#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"; export W=$PWD TMPDIR=$PWD/tmp SIM_WORKERS=3 SIM_MEM_GB=6; cd ../src
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/mix; R=/srv/dev/opt/therock-7.12
src=swarm-probe/mix_hc.cpp
F=(--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I. -x hip -Wno-unused-value -std=c++20)
nice -n19 $R/bin/hipcc "${F[@]}" --genco -DMIX_SCREEN $src -o $O/screen.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/screen.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/screen.co
VEGAJET_ROCM_PATH=$R nice -n19 python3 tools/vj_strict_gate.py $O/screen.co >$W/screen.gate || { grep FAIL $W/screen.gate; exit 1; }
grep -E 'mix_|hc_(down_quarter|up_rows)' $W/screen.gate
nice -n19 g++ -DQ4_EMU -I. -O2 -ffp-contract=off -std=c++20 $src -o $O/checkhc
nice -n19 $R/bin/hipcc "${F[@]}" -DMIX_SCREEN $src -o $O/screen -Wl,-rpath,$R/lib -pthread
nice -n19 $R/bin/hipcc "${F[@]}" $src -o $O/forecast_hc -Wl,-rpath,$R/lib
for m in 30 16 9 17 32; do nice -n19 $O/checkhc $m; done
# M=30,T=8 can stall the published timing model after 120 groups; only
# capture complete traces, then replay each with both timing clocks.
bash "$W/control.sh"
