#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
cd "$(dirname "$0")/.."
D=$HY_BUILDS/astra3; R=$VEGAJET_ROCM_PATH; E=$HY_BUILDS/split9/engg
O=$D/va3w; mkdir -p "$O/mod"; export TMPDIR=$O
cp "$E/pack-krow-attn.txt" "$O/list.txt"
: > "$O/mod/SHA256SUMS"
for arm in w212320 w44128; do
  k=${arm:1:1};old=vj_hy41_split_first2_walk$k;new=${old}_va3w;file=vj_hy41_va3w_split_first2_walk$k.hsaco;out=$O/mod/$file
  vg=84; if [[ $k == 2 ]]; then vg=48; fi
  python3 -B tools/hy41_climb_walk_gen.py "$arm" "$O/$arm.hip"
  ROCM_PATH=$R "$R/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. -DVJ_HY_WALK_N=${k}u -DVJ_HY_WALK_P=1u -DVJ_HY_VGPR=$vg -DVJ_HY_NAME=$old -D$old=$new -x hip "$O/$arm.hip" -o "$O/$arm.bundle"
  "$R/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$O/$arm.bundle" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out"
  "$D/cmake/vj_hsaco_gate" "$out"
  python3 -B tools/hy41_hazard_check.py "$out"
  python3 -B tools/hy41_barrier_check.py "$out"
  python3 -B tools/hy41_fp_check.py "$out:$new" "$E/mod/$old.hsaco:$old"
  for i in "$out" "$D/$arm/$old.hsaco"; do
    "$R/llvm/bin/llvm-objcopy" --dump-section .text="$O/${i##*/}.text" "$i" "$O/copy.o"
  done
  cmp "$O/$file.text" "$O/$old.hsaco.text"
  awk -v a="$old" -v b="$new" '$2==a{$2=a"<"b;n++}1; END{if(n!=1)exit 1}' "$O/list.txt" > "$O/list.new"
  mv "$O/list.new" "$O/list.txt"
  echo "$(sha256sum "$out"|cut -d' ' -f1) $(stat -c %s "$out") $file" >> "$O/mod/SHA256SUMS"
done
