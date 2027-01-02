#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"; W=$PWD; cd ../src
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/mix; R=/srv/dev/opt/therock-7.12; mkdir -p "$O/tmp"; export TMPDIR=$O/tmp SIM_WORKERS=3 SIM_MEM_GB=6
F=(--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I. -x hip -Wno-unused-value -std=c++20)
../../kbuild.sh mix vj_q4_mix
for test in swizzle twins; do
  nice -n19 g++ -O2 -DQ4_EMU -ffp-contract=off -I. -std=c++20 swarm-probe/mix_$test.cpp -o $O/check9
  nice -n19 $O/check9
done
for test in ple duo; do
  src=swarm-probe/mix_$test.cpp
  nice -n19 $R/bin/hipcc "${F[@]}" --genco -DMIX_SCREEN $src -o $O/$test.hsaco
  $R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/$test.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/$test.co
  VEGAJET_ROCM_PATH=$R nice -n19 python3 tools/vj_strict_gate.py $O/$test.co >$W/r9-$test.gate || { grep FAIL $W/r9-$test.gate; exit 1; }
  grep -E 'mix_late|down_quarter|hc_mixdown|hc_twins(0|8)_3|ple_rows|ple_stage' $W/r9-$test.gate
  nice -n19 $R/bin/hipcc "${F[@]}" -DMIX_SCREEN $src -o $O/screen9-$test -Wl,-rpath,$R/lib -pthread
done
nice -n19 $R/bin/hipcc "${F[@]}" swarm-probe/mix_duo.cpp -o $O/duo9 -Wl,-rpath,$R/lib
tail -1 /srv/dev/projects/irongate/sim/VERSIONS
for m in 30 16; do nice -n19 /srv/dev/projects/irongate/sim/forecast $O/duo9 $m; done
