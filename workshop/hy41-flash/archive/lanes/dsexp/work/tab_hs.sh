#!/bin/bash
# pack1_hs.sh OUTDIR NAME FLAGS... : compile one packed expert kernel to our lane build tree.
set -eu
D=$1; n=$2; shift 2
B=/srv/dev-bulk/builds/hy41/dsexp/pack4/hs/$D
O=$B
mkdir -p "$O"
R=/opt/rocm-6.4.1
export ROCM_PATH=$R PATH=$R/bin:$R/llvm/bin:$PATH
cd /srv/dev/projects/hy41-flash/dsexp/src
nice $R/bin/hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 "$@" \
  -o "$O/$n.bundle" ops/kernels/vj_hy41_exp_row1.hip
clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 \
  --input="$O/$n.bundle" --output="$O/$n.hsaco" --unbundle
rm -f "$O/$n.bundle"
llvm-objdump -d "$O/$n.hsaco" > "$O/$n.isa"
( cd "$O"; printf '%s %s %s\n' "$(sha256sum "$n.hsaco" | cut -d' ' -f1)" "$(stat -c%s "$n.hsaco")" "$n.hsaco" > SHA256SUMS )
llvm-readelf --notes "$O/$n.hsaco" | grep -E '\.name: +vj|vgpr_count|vgpr_spill|sgpr_spill|group_segment_fixed|private_segment_fixed|sgpr_count' | tr -s ' ' | tr '\n' ' '; echo
