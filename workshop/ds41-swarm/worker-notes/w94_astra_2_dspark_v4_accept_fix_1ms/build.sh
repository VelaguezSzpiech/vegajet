#!/bin/bash
set -eu
export TMPDIR=$PWD ROCM_PATH=$HOME/therock-7.12
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
exec 9</tmp/vj-compile-0.lock
for k in "$@"; do
 s=vj_dspark_v4_$k
 flock 9
 nice -n15 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -mllvm -disable-machine-licm -Isrc -o $s.bundle src/ops/kernels/$s.hip
 flock -u 9
 clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$s.bundle --output=hsaco/$s.hsaco --unbundle
 python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 hsaco/$s.hsaco || echo FAIL-$k
done
