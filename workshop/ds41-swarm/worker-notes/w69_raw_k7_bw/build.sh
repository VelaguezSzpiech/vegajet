#!/bin/bash
set -euo pipefail
export VJ_ALLOW_GPU=0 PYTHONDONTWRITEBYTECODE=1
ROOT=/srv/dev-bulk/vj-ds41-swarm
HIPCC=/srv/dev/opt/therock-7.12/bin/hipcc
BUNDLER=/srv/dev/opt/therock-7.12/llvm/bin/clang-offload-bundler
[ -x "$BUNDLER" ] || BUNDLER=/srv/dev/opt/therock-7.12/lib/llvm/bin/clang-offload-bundler
$HIPCC --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -I $ROOT/repo \
  -DVJ_DS41_K7_V2_BUILD=1 -DVJ_DS41_RAW_K7=1 -o build.bundle vj_ds41_k7_v3.hip
$BUNDLER --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --unbundle \
  --inputs=build.bundle --outputs=vj_ds41_raw_k7.hsaco
