#!/bin/bash
set -eu
export TMPDIR="$PWD/build" TMP="$PWD/build" TEMP="$PWD/build" HOME="$PWD/build" HIP_PLATFORM=amd HCC_AMDGPU_TARGET=gfx906 GPU_TARGETS=gfx906
out=$TMPDIR/${1:-.}; mkdir -p "$out"
shift || :
cd source
build() {
  k=vj_hy41_$1_m12
  hipcc --genco --offload-arch=gfx906 -O3 -ffp-contract=off -mllvm -disable-machine-licm -I. ops/kernels/$k.hip -o "$out/$k.bundle" || return 1
  "$(dirname "$(readlink -f "$(which hipcc)")")/../llvm/bin/clang-offload-bundler" --type=o --unbundle --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --input="$out/$k.bundle" --output="$out/$k.hsaco"
  llvm-readelf-18 -n "$out/$k.hsaco" > "$out/$k.note"
  llvm-objdump-18 --mcpu=gfx906 -h -d "$out/$k.hsaco" > "$out/$k.asm"
  echo "$k $(grep -E 'vgpr_count|sgpr_count|spill|segment_fixed_size' "$out/$k.note" | xargs) text=$((16#$(awk '$2==".text"{print $3}' "$out/$k.asm"))) barriers=$(grep -c s_barrier "$out/$k.asm" || :)"
}
if (($# == 0)); then set -- rows_q8s16 rows_q8s8 rmq split_first2_walk4; fi
pids=(); for k in "$@"; do build "$k" & pids+=("$!"); done
for p in "${pids[@]}"; do wait "$p"; done
