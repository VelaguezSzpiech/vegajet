#!/bin/bash
# dxbuild.sh NAME FMTS -DFLAGS   down for rows in x64 tiles -> split9/NAME (last.bundle is overwritten each time, nothing is deleted)
set -eu; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split9/$1; F=$2; shift 2; mkdir -p $O; T=${TC:-/opt/rocm-6.4.1}; export TMPDIR=$O
for f in $F; do n=vj_hy41_down_x64_rows_$f; ROCM_PATH=$T $T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -ffp-contract=off -I. -DVJ_HY_FMT=$f -DVJ_HY_NAME=$n "$@" -x hip ops/kernels/vj_hy41_down_x64_rows.hip -o $O/last.bundle
 $T/llvm/bin/clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/last.bundle --output=$O/$n.hsaco; $T/llvm/bin/llvm-objdump -d $O/$n.hsaco > $O/$n.isa
 echo "$n $(stat -c %s $O/$n.hsaco) $(/opt/rocm-6.4.1/llvm/bin/llvm-readelf --notes $O/$n.hsaco | grep -E 'vgpr_count|sgpr_count|vgpr_spill|sgpr_spill|private_segment_fixed' | tr -s ' ' | tr '\n' ' ')"; done
cd $O; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS
