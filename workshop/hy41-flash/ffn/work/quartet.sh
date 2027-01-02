#!/bin/bash
set -euo pipefail
export O=/srv/dev-bulk/builds/hy41/ffn/quartet
mkdir -p "$O"; export TMPDIR=$O ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
for n in "$@"; do
 flags=(); src=site
 case $n in quartet) flags=(-DVJ_HY_SITE4 -DVJ_HY_QUARTET);; site4) flags=(-DVJ_HY_SITE4);; out_site) src=ffn_out_site;; site) ;; *) exit 2;; esac
 hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 "${flags[@]}" -x hip ops/kernels/vj_hy41_$src.hip -o $O/$n.bundle
 clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/$n.hsaco
 llvm-objdump -d $O/$n.hsaco >$O/$n.isa
 python3 -IB tools/vj_strict_gate.py --max-vgpr 64 --max-lds 32768 $O/$n.hsaco
 sha256sum $O/$n.hsaco
done
