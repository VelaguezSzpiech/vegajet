#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# Give scored single-entry attention/FFN outputs distinct names. Only package identical ISA.
set -euo pipefail
cd "$(dirname "$0")/.."
D=$HY_BUILDS/astra3; R=$VEGAJET_ROCM_PATH; E=$HY_BUILDS/split9/engg
O=$D/out-$(IFS=-; echo "$*"); mkdir "$O"; mkdir "$O/mod"; export TMPDIR=$O
family=${1:0:1}
cp "$E/pack-krow-attn.txt" "$O/list.txt"
for arm in "$@"; do
  [[ $arm =~ ^[of][234][0-9]+$ && ${arm:0:1} == "$family" ]]
  k=${arm:1:1}; flags=()
  if [[ $family == f ]]; then
    old=vj_hy41_rows_lane8_k$k; flags=(-mllvm -structurizecfg-skip-uniform-regions)
    python3 -B tools/hy41_climb_fo_gen.py "$arm" "$O/$arm.hip"
  else
    old=vj_hy41_rows_q8s16_k$k
    python3 -B tools/hy41_climb_out_gen.py "${arm:2}" "$k" "$O/$arm.hip"
  fi
  new=${old}_va3$family; file=vj_hy41_va3${family}_${old#vj_hy41_}.hsaco; out=$O/mod/$file
  grep -Fx "$new tiled" ops/kernels/hsaco_gates.txt
  "$R/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. -DVJ_HY_K=$k "${flags[@]}" -D$old=$new -x hip "$O/$arm.hip" -o "$O/$arm.bundle"
  "$R/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$O/$arm.bundle" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out"
  "$D/cmake/vj_hsaco_gate" "$out"
  python3 -B tools/hy41_hazard_check.py "$out"
  python3 -B tools/hy41_barrier_check.py "$out"
  python3 -B tools/hy41_fp_check.py "$out:$new" "$E/mod/rows_k$k.hsaco:$old"
  for i in "$out" "$D/$arm/rows_k$k.hsaco"; do
    "$R/lib/llvm/bin/llvm-objcopy" --dump-section .text="$O/${i##*/}.text" "$i" "$O/copy.o"
  done
  cmp "$O/$file.text" "$O/rows_k$k.hsaco.text"
  awk -v a="$old" -v b="$new" '$2==a{$2=a"<"b;n++}1; END{if(n!=1)exit 1}' "$O/list.txt" > "$O/list.new"
  mv "$O/list.new" "$O/list.txt"
  echo "$(sha256sum "$out"|cut -d' ' -f1) $(stat -c %s "$out") $file" >> "$O/mod/SHA256SUMS"
done
