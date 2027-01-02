#!/bin/bash
set -euo pipefail
D=/srv/dev-bulk/builds/hy41/astra/down
obj=/opt/rocm-6.4.1/llvm/bin/llvm-objcopy
for num in 51 52 53; do
 dir=$D/hand-$num/mod
 (cd "$dir"; awk '{print $1"  "$3}' SHA256SUMS | sha256sum -c -)
 for file in "$dir"/*.hsaco; do
  fmt=${file##*_};fmt=${fmt%.hsaco}; v=g1_bp
  case $num-$fmt in 51-21|52-16) v=g1_p;; 53-21) v=g1_bep;; esac
  for sec in .text .rodata; do
   "$obj" --dump-section "$sec=$D/a7orig" "$D/$v/vj_hy41_gu_s64_sl_$fmt.hsaco" "$D/a7tmp"
   "$obj" --dump-section "$sec=$D/a7ship" "$file" "$D/a7tmp"
   cmp "$D/a7orig" "$D/a7ship"
  done
  echo "PASS $num $fmt $v"
 done
done
