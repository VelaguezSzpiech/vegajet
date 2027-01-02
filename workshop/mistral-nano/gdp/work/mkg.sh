#!/bin/sh
# mkg.sh OUT [flags]: compile vj_gemv_q8_fused and run the repo gate
out=$1; shift; T=/srv/dev/opt/therock-7.12
$T/bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none "$@" -I ../src -o $out.bundle ../src/ops/kernels/vj_gemv_q8_fused.hip 2>&1 | grep error
$T/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$out.bundle --output=$out --unbundle
./build-gpu/vj_hsaco_gate $out 2>&1 | tail -2
