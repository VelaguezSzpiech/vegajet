#!/bin/bash
set -euo pipefail
export O=/srv/dev-bulk/builds/hy41/ffn/round11 TMPDIR=/srv/dev-bulk/builds/hy41/ffn/round11
export ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 -x hip ops/kernels/vj_hy41_ffn_out_site.hip -o $O/os.bundle
clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/os.bundle --output=$O/os.hsaco
llvm-objdump -d $O/os.hsaco >$O/os.isa
python3 -IB tools/vj_strict_gate.py --max-vgpr 64 --max-lds 32768 $O/os.hsaco
