#!/bin/bash
set -euo pipefail
export O=/srv/dev-bulk/builds/hy41/ffn/site8 TMPDIR=/srv/dev-bulk/builds/hy41/ffn/site8
mkdir -p $O
export ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -DVJ_HY_SITE4 -x hip ops/kernels/vj_hy41_site.hip -o $O/site4.bundle
clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/site4.bundle --output=$O/site4.hsaco
llvm-objdump -d $O/site4.hsaco >$O/site4.isa
python3 -IB tools/vj_strict_gate.py --max-vgpr 64 --max-lds 32768 $O/site4.hsaco
