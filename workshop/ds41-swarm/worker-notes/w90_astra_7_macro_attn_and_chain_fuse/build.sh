#!/bin/bash
set -eu
export TMPDIR=$PWD HIP_PLATFORM=amd
for k in "$@"; do
 f=vj_ds41_verify_$k; src=$f; flags=()
 if [[ $k == csa_splitkv_m ]]; then src=vj_ds41_csa; flags=(-DVJ_DS41_CSA_PART=6); fi
 if [[ $k == csa_attn_m ]]; then src=vj_ds41_csa; flags=(-DVJ_DS41_CSA_PART=5); fi
 o=hsaco/$f.hsaco
 nice -n 15 ../bin/hipcc --genco --offload-arch=gfx906 -O3 -fuse-cuid=none -Isrc "${flags[@]}" src/ops/kernels/$src.hip -o "$f.bundle"
 /srv/dev/opt/therock-7.12/lib/llvm/bin/clang-offload-bundler --type=o --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$f.bundle" --output="$o" --unbundle
 rm "$f.bundle"
 python3 /srv/dev-bulk/vj-ds41-swarm/repo/tools/vj_strict_gate.py --max-vgpr 40 --abi-header src/ops/kernels/vj_ds41_verify_attn_abi.hpp --kernarg-map src/ops/kernels/vj_ds41_verify_macro.abi "$o" || exit 1
done
