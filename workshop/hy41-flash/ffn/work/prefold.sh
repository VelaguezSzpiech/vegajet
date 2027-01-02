#!/bin/bash
set -euo pipefail
export O=/srv/dev-bulk/builds/hy41/ffn/prefold
mkdir -p $O; export TMPDIR=$O ROCM_PATH=/opt/rocm-6.4.1 PATH=/opt/rocm-6.4.1/bin:/opt/rocm-6.4.1/llvm/bin:$PATH
for n in "$@"; do
 src=prefold; flags=(-DVJ_HY_NB=$n -DVJ_HY_NAME=vj_hy41_prefold$n); lim=48
 if [[ $n == site ]]; then src=site; flags=(-DVJ_HY_SITE4 -DVJ_HY_PREFOLDED); lim=64; fi
 if [[ ${EMU:-0} == 1 ]]; then
  g++ -std=c++20 -O2 -I. -w -DHY41_EMU "${flags[@]}" -x c++ -c ops/kernels/vj_hy41_$src.hip -o $O/$n.o
  continue
 fi
 hipcc --genco --offload-arch=gfx906 -O3 -I. -fuse-cuid=none -std=c++17 "${flags[@]}" -x hip ops/kernels/vj_hy41_$src.hip -o $O/$n.bundle
 clang-offload-bundler --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input=$O/$n.bundle --output=$O/$n.hsaco
 llvm-objdump -d $O/$n.hsaco >$O/$n.isa
 python3 -IB tools/vj_strict_gate.py --max-vgpr $lim --max-lds 32768 $O/$n.hsaco
 if [[ $n != site ]]; then python3 -IB proofs/hy41_ffn_pick_shared/rounding.py $O/$n.isa; fi
done
