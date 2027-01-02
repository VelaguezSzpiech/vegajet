#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export TMPDIR="$PWD" VEGAJET_ROCM_PATH=/srv/dev/opt/therock-7.12
src=/srv/dev-bulk/builds/m5n/release/src
r=$VEGAJET_ROCM_PATH
d=$src/ops/kernels/m5n
git -C "$src" diff --exit-code 60b8abcc -- ops tools/vj_strict_gate.py tools/m5n/compact_abi.txt tools/m5n/vj_m5n_engine.cpp
n=long20_vj_m5n_row_mix_i8
echo 'vj_m5n_row_mix_i8=280' > abi.txt
"$r/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -std=c++17 -I"$src" -DVJ_GEMV_ROWS=2 -DM5N_PACKED -DM5N_LONG_SWARM -I"$d" -x hip vj_m5n_row_mix_i8.hip -o "$n.hsaco"
"$r/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$n.hsaco" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$n.co"
"$r/lib/llvm/bin/llvm-objdump" -d --mcpu=gfx906 "$n.co" > row.isa
python3 -B "$src/tools/vj_strict_gate.py" --max-vgpr 48 --src vj_m5n_row_mix_i8.hip --kernarg-map abi.txt "$n.co" | tee row.gate
