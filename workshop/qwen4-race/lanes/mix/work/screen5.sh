#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"; W=$PWD; cd ../src
O=/srv/dev-bulk/builds/qwen4-swarm/lanes/mix; R=/srv/dev/opt/therock-7.12; export TMPDIR=$O/tmp
src=swarm-probe/mix_products.cpp
F=(--offload-arch=gfx906 -fuse-cuid=none -O3 -ffp-contract=off -I. -x hip -Wno-unused-value -std=c++20)
nice -n19 $R/bin/hipcc "${F[@]}" --genco $src -o $O/screen5.hsaco
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/screen5.hsaco --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/screen5.co
VEGAJET_ROCM_PATH=$R nice -n19 python3 tools/vj_strict_gate.py $O/screen5.co >$W/screen5.gate || { grep FAIL $W/screen5.gate; exit 1; }
grep -E 'mix_bf|mix_four|gemv_bf16_m4|router_logits_fold' $W/screen5.gate
nice -n19 $R/bin/hipcc "${F[@]}" $src -o $O/screen5 -Wl,-rpath,$R/lib -pthread
