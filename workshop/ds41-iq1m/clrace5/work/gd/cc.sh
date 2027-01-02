#!/bin/bash
# cc.sh OUT SRC FLAGS...
cd "$(dirname "$0")"; C=/opt/rocm-6.4.1; export TMPDIR=$PWD/../tmp ROCM_PATH=$C PATH=$C/bin:$C/lib/llvm/bin:$PATH; o=$1; s=$2; shift 2
nice -n19 hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -std=c++17 -I../../src -I../../src/include "$@" -o $o.b $s && clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$o.b --output=$o.hsaco --unbundle && $(find ../gbuild -name vj_hsaco_gate -type f | head -1) $o.hsaco | tail -1 | cut -c1-220
