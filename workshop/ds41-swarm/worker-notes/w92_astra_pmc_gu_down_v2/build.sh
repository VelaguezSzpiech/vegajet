#!/bin/bash
set -eu
export TMPDIR=$PWD ROCM_PATH=$HOME/therock-7.12 PYTHONDONTWRITEBYTECODE=1
exec 9<../locks/compile_0.lock
flock 9
for k in "$@"; do
 src=gu_compact; [[ $k == down* ]] && src=down_v5
 out=hsaco/vj_ds41_verify_pmc_$k.hsaco
 nice -n 15 "$ROCM_PATH/bin/hipcc" --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -Iwork -DVJ_VERIFY_PMC -DVJ_VERIFY_MAXM=${k: -1} -mllvm -disable-machine-licm work/ops/kernels/vj_ds41_verify_$src.hip -o "$k.bundle"
 "$ROCM_PATH/llvm/bin/clang-offload-bundler" --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$k.bundle" --output="$out" --unbundle
 "$ROCM_PATH/llvm/bin/llvm-objdump" -d --mcpu=gfx906 "$out" > "$k.s"
done
python3 work/tools/vj_strict_gate.py --audit hsaco/*hsaco
python3 work/tools/vj_strict_gate.py --gate-bin-dir ../repo/build-gpu --kernarg-map work/ops/kernels/vj_ds41_verify_pmc.abi --max-vgpr 40 hsaco/*hsaco
