#!/bin/bash
# gubuild.sh NAME FMTS -DFLAGS...   gate/up rows modules of this tree into split9/NAME (one-row modules linked from balance)
set -e; cd /srv/dev/projects/hy41-flash/split/src; O=/srv/dev-bulk/builds/hy41/split9/$1; F=$2; shift 2; mkdir -p $O; R=/srv/dev/opt/therock-7.12; export VEGAJET_ROCM_PATH=$R TMPDIR=$O
cp -n /srv/dev-bulk/builds/hy41/balance/lut1/mod/*.hsaco $O/
for f in $F; do n=vj_hy41_gu_s64_rows_$f; $R/bin/hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. -DVJ_HY_GFMT=${f%_*} -DVJ_HY_UFMT=${f#*_} -DVJ_HY_VGPR=${VGPR:-40} -DVJ_HY_OVERLAP_U=1 -DVJ_HY_NAME=$n "$@" -x hip ops/kernels/vj_hy41_gu_s64_rows.hip -o $O/$n.bundle
 $R/lib/llvm/bin/clang-offload-bundler --type=o --unbundle --input=$O/$n.bundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output=$O/$n.hsaco; rm $O/$n.bundle
 echo "$n $(stat -c %s $O/$n.hsaco) $(/opt/rocm-6.4.1/llvm/bin/llvm-readelf --notes $O/$n.hsaco | grep -E 'vgpr_count|sgpr_count|vgpr_spill|sgpr_spill|private_segment_fixed' | tr -s ' ' | tr '\n' ' ')"; done
cd $O; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c %s $f) $f"; done > SHA256SUMS
