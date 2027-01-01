#!/bin/bash
set -eu
cd /srv/dev/projects/hy41-flash/spe/src
export B=/srv/dev-bulk/builds/hy41/s1227b/spe${SUB:-}
export TMPDIR=$B/tmp ROCM_PATH=/opt/rocm PATH=/opt/rocm/bin:/opt/rocm/llvm/bin:$PATH
for m in "$@"; do
 n=vj_hy41_prefill_$m
 hipcc --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=fast -std=c++17 -I. -x hip ops/kernels/$n.hip -o $B/$m.bundle
 clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$B/$m.bundle --output=$B/$n.hsaco
 llvm-objdump -d --mcpu=gfx906 $B/$n.hsaco > $B/$m.isa
 python3 -B -c 'from tools.hy41_prefill_objects import inspect; import pathlib,sys; sys.exit(not inspect(pathlib.Path(sys.argv[1]),"llvm-readelf"))' $B/$n.hsaco
done
