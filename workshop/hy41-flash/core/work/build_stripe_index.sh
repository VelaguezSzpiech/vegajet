#!/bin/bash
# Build vj_hy41_stripe_index.hsaco from core ops (must include attn's vj_hy41_stripe_query/stripe_scan),
# strict-gate it, install into core/mod and update SHA256SUMS. Usage: build_stripe_index.sh [--install]
set -euo pipefail
S=/srv/dev/projects/hy41-flash/core/src; O=/srv/dev-bulk/builds/hy41/core; W=$O/obj/stripe_index
R=/opt/rocm-6.4.1
mkdir -p $W
cd $S
export ROCM_PATH=$R PATH=$R/bin:$R/llvm/bin:$PATH
$R/bin/hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -ffp-contract=off -x hip ops/kernels/vj_hy41_stripe_index.hip -o $W/vj_hy41_stripe_index.bundle
clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$W/vj_hy41_stripe_index.bundle --output=$W/vj_hy41_stripe_index.hsaco
rm $W/vj_hy41_stripe_index.bundle
python3 -B tools/vj_strict_gate.py --skip-manifest $W/vj_hy41_stripe_index.hsaco
$R/llvm/bin/llvm-readelf --notes $W/vj_hy41_stripe_index.hsaco | grep -E '\.name: +vj|vgpr_count|vgpr_spill|sgpr_spill|group_segment_fixed' > $W/notes.txt
cat $W/notes.txt
sha256sum $W/vj_hy41_stripe_index.hsaco
if [ "${1:-}" = "--install" ]; then
  cp $W/vj_hy41_stripe_index.hsaco $O/mod/vj_hy41_stripe_index.hsaco
  (cd $O/mod; for f in *.hsaco; do echo "$(sha256sum $f | cut -d' ' -f1) $(stat -c%s $f) $f"; done > SHA256SUMS)
  echo "installed into $O/mod and SHA256SUMS updated"
fi
