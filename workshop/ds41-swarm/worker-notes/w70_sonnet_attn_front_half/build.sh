#!/bin/bash
# usage: build.sh <name> [extra hipcc flags]  -> out/<name>.hsaco from src/<name>.hip
set -e
W=/srv/dev-bulk/vj-ds41-swarm/w70_sonnet_attn_front_half
R=/srv/dev-bulk/vj-ds41-swarm/repo
n=$1; shift
/srv/dev/opt/therock-7.12/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I $R -I $R/ops/kernels "$@" -o $W/out/$n.bundle $W/src/$n.hip
/srv/dev/opt/therock-7.12/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$W/out/$n.bundle --output=$W/out/$n.hsaco --unbundle
