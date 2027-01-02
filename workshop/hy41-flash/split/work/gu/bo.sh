#!/bin/bash
# bo.sh NAME FMT -DFLAGS   today's kernel (once.hip of the worktree) -> split9/gu/NAME.hsaco
set -eu; cd /srv/dev-bulk/builds/hy41/split9/wk; O=/srv/dev-bulk/builds/hy41/split9/gu; n=$1 f=$2; shift 2; R=/srv/dev/opt/therock-7.12; export VEGAJET_ROCM_PATH=$R TMPDIR=$O
timeout 100 $R/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. -DVJ_HY_GFMT=$f -DVJ_HY_UFMT=$f -DVJ_HY_VGPR=48 -DVJ_HY_OVERLAP_U=1 -DVJ_HY_NAME=vj_hy41_gu_s64_rows_${f}_o "$@" -x hip ops/kernels/vj_hy41_gu_s64_once.hip -o $O/last.bundle
$R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/last.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/$n.hsaco
echo "$n $(sha256sum $O/$n.hsaco | cut -c1-12) $(/opt/rocm-6.4.1/llvm/bin/llvm-readelf --notes $O/$n.hsaco | grep -E 'vgpr_count|sgpr_count|spill|private_segment_fixed' | tr -s ' ' | tr '\n' ' ')"
