#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HIP_PLATFORM=amd
export ROCM_PATH=${1:-/opt/rocm}
export VEGAJET_ROCM_PATH=$ROCM_PATH
export PATH=$ROCM_PATH/bin:$PATH
f=build/${2:-vj_hy41_indep_far}
hip=source/ops/kernels/vj_hy41_indep_far.hip
flock /srv/dev-bulk/vj-ds41-swarm/locks/compile_2.lock nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -std=c++20 -Isource -Isource/include "$hip" -o "$f.bundle" 2>&1 | tee "$f.build.log"
"$ROCM_PATH/llvm/bin/clang-offload-bundler" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$f.bundle" --output="$f.hsaco" --unbundle
/opt/rocm/llvm/bin/llvm-readelf -sWn "$f.hsaco" > "$f.readelf"
"$ROCM_PATH/llvm/bin/llvm-objdump" -d --mcpu=gfx906 "$f.hsaco" > "$f.objdump"
python3 -B source/tools/vj_strict_gate.py --max-vgpr 40 --max-lds 12288 --gate-bin-dir build --kernarg-map build/abi.map --require-abi-set --src "$hip" "$f.hsaco" | tee "$f.gate.log"
