#!/bin/sh
# mk.sh OUT [extra clang flags]: quick compile of the gdp kernels (no gates)
out=$1; shift
T=/srv/dev/opt/therock-7.12
$T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none "$@" -I ../src -o $out.bundle ../src/ops/kernels/vj_m5n_gdp.hip 2>/dev/null
$T/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$out.bundle --output=$out --unbundle
