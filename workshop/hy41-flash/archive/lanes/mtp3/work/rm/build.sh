#!/bin/bash
# build.sh KERNEL...   one module each into the lane's mod folder (through ../../../light.sh)
set -eu; cd /srv/dev/projects/hy41-flash/mtp3/src; O=/srv/dev-bulk/builds/hy41/mtp3; R=/srv/dev/opt/therock-7.12; mkdir -p $O/mod $O/tmp; export VEGAJET_ROCM_PATH=$R TMPDIR=$O/tmp
for k in "$@"; do rm -f $O/mod/$k.hsaco
  timeout 400 $R/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. -x hip ops/kernels/$k.hip -o $O/$k.bundle
  $R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/$k.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/mod/$k.hsaco; rm $O/$k.bundle
  python3 -B tools/vj_strict_gate.py --max-vgpr 64 --src ops/kernels/$k.hip $O/mod/$k.hsaco; done
