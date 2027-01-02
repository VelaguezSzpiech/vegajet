#!/bin/bash
# rk-build.sh [STEP|SITE|ENGRAM|HEAD ...]   modules of vj_hy41_rk.hip into rk/mod, with the strict gate (through ../../light.sh)
set -eu; B=/srv/dev-bulk/builds/hy41/decode3; cd /srv/dev/projects/hy41-flash/decode3/src; O=$B/rk; R=/srv/dev/opt/therock-7.12; mkdir -p $O/mod $O/tmp; export VEGAJET_ROCM_PATH=$R TMPDIR=$O/tmp
for k in "${@:-STEP SITE ENGRAM HEAD}"; do for K in $k; do T=$R; F=-ffp-contract=off; case $K in SITE|HEAD) F=;; esac; [ $K = SITE -o $K = HEAD ] && T=/opt/rocm-6.4.1; n=vj_hy41_rk_$(echo $K | tr A-Z a-z)_m; rm -f $O/mod/$n.hsaco
  ROCM_PATH=$T timeout 400 $T/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 $F -std=c++17 -I. -DVJ_RK_$K -x hip ops/kernels/vj_hy41_rk.hip -o $O/$n.bundle
  $R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/$n.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/mod/$n.hsaco
  python3 -B tools/vj_strict_gate.py --max-vgpr 64 --src ops/kernels/vj_hy41_rk.hip $O/mod/$n.hsaco || true; done; done
