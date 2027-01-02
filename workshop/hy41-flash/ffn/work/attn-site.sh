#!/bin/bash
set -euo pipefail
export O=/srv/dev-bulk/builds/hy41/ffn/attn-site
mkdir -p $O; export TMPDIR=$O ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
for n in "$@"; do
 f=(); if [[ $n != 8 ]]; then f=(-DVJ_HY_ATTN_SITE_NB=$n -DVJ_HY_NAME=vj_hy41_attn_site$n); fi
 src=ops/kernels/vj_hy41_ffn_out_site.hip
 if [[ ${EMU:-0} == 1 ]]; then
  g++ -std=c++20 -O2 -I. -w -DHY41_EMU "${f[@]}" -x c++ -c $src -o $O/$n.o
  continue
 fi
 hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 "${f[@]}" -x hip $src -o $O/$n.bundle
 clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/$n.hsaco
 llvm-objdump -d $O/$n.hsaco >$O/$n.isa
 python3 -IB tools/vj_strict_gate.py --max-vgpr 64 --max-lds 32768 $O/$n.hsaco
 python3 -IB proofs/hy41_ffn_pick_shared/rounding.py $O/$n.isa
done
