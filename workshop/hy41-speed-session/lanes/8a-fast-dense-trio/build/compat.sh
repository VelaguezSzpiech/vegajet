#!/bin/bash
set -eu
export TMPDIR="$PWD/build" TMP="$PWD/build" TEMP="$PWD/build" HOME="$PWD/build" HIP_PLATFORM=amd HCC_AMDGPU_TARGET=gfx906 GPU_TARGETS=gfx906
llvm=$(dirname "$(readlink -f "$(which hipcc)")")/../llvm/bin
cd source
check() {
  k=vj_hy41_$1; shift
  for d in before after; do
    o="$TMPDIR/compat/$d/$k"
    hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -I"$TMPDIR/compat/$d" -I. "$@" ops/kernels/$k.hip -o "$o.bundle"
    "$llvm/clang-offload-bundler" --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$o.bundle" --output="$o.hsaco"
    "$llvm/llvm-objcopy" --dump-section .text="$o.text" "$o.hsaco"
  done
  cmp "$TMPDIR/compat/before/$k.text" "$TMPDIR/compat/after/$k.text" && echo "identical .text: $k"
}
check split_first_walk & p=$!
check split_own & q=$!
check split_last & r=$!
check out_flat & s=$!
check split_pick2 -DVJ_PICK_GLU
wait "$p"; wait "$q"; wait "$r"; wait "$s"
