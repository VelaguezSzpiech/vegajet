#!/bin/bash
O=/srv/dev-bulk/builds/hy41/decode3/verify; cd /srv/dev-bulk/builds/hy41/decode3/w-early; export TMPDIR=$O/tmp ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
for k in 2 3 4; do hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -ffp-contract=off -DVJ_HY_K=$k -x hip /srv/dev/projects/hy41-flash/decode3/work/verify/half.hip -o $O/h$k.bundle || exit 1
clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/h$k.bundle --output=$O/half_k$k.hsaco; llvm-readelf --notes $O/half_k$k.hsaco | grep -E '\.name: +vj|vgpr_count|gpr_spill'; done
