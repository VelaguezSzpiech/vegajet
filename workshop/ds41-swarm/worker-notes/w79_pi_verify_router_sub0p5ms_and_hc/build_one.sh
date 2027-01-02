#!/bin/bash
set -euo pipefail
export TMPDIR=$PWD/tmp ROCM_PATH=/srv/dev/opt/therock-7.12 HIP_PLATFORM=amd
export PATH=$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH
repo=/srv/dev-bulk/vj-ds41-swarm/repo
name=$1; src=$2; shift 2
exec 9<../locks/compile_0.lock
flock 9
nice -n 15 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I. -I"$repo" -I"$repo/ops/kernels" "$@" -o tmp/$name.bundle work/ops/kernels/$src
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=tmp/$name.bundle --output=tmp/$name.hsaco --unbundle
