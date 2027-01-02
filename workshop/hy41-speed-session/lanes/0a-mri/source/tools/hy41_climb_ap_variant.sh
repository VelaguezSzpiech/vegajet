#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
# From repo root after building vj_hsaco_gate; one named object per draft projection.
set -euo pipefail
D=$HY_BUILDS/astra3; R=$VEGAJET_ROCM_PATH; E=$HY_BUILDS/split9/engg
O=$D/va3p; mkdir -p "$O/mod"; export TMPDIR=$O
cp "$E/pack-krow-attn.txt" "$O/list.txt"; : > "$O/mod/SHA256SUMS"
for arm in a5 b3; do
  if [[ $arm == a5 ]]; then op=q; waves=1280; else op=value; waves=640; fi
  old=vj_hy41_draft_${op}_r3; new=${old}_va3p; file=vj_hy41_va3p_draft_${op}_r3.hsaco; out=$O/mod/$file
  python3 -B tools/hy41_climb_ap_gen.py "$arm" "$O/$arm.hip"
  "$R/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. -D$old=$new -x hip "$O/$arm.hip" -o "$O/$arm.bundle"
  "$R/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$O/$arm.bundle" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out"
  "$D/cmake/vj_hsaco_gate" "$out"
  python3 -B tools/hy41_hazard_check.py "$out"
  python3 -B tools/hy41_barrier_check.py "$out"
  python3 -B tools/hy41_fp_check.py "$out:$new" "$E/mod/vj_hy41_draft_split.hsaco:$old"
  for i in "$out" "$D/$arm/$old.hsaco"; do
    "$R/lib/llvm/bin/llvm-objcopy" --dump-section .text="$O/${i##*/}.text" "$i" "$O/copy.o"
  done
  cmp "$O/$file.text" "$O/$old.hsaco.text"
  echo "SPREAD $old<$new $waves -" >> "$O/list.txt"
  echo "$(sha256sum "$out"|cut -d' ' -f1) $(stat -c %s "$out") $file" >> "$O/mod/SHA256SUMS"
done
