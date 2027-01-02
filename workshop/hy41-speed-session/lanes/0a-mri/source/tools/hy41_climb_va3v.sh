#!/bin/bash
# SPDX-License-Identifier: AGPL-3.0-only
set -euo pipefail
cd "$(dirname "$0")/.."
D=$HY_BUILDS/astra3; R=$VEGAJET_ROCM_PATH; E=$HY_BUILDS/split9/engg
suffix=${1:-va3v}
case $suffix in
 va3v) arms=(r378 r479 l351 l451);;
 va3z) arms=(i296 i396 i496 z17);;
 *) exit 2;;
esac
O=$D/$suffix; mkdir -p "$O/mod"; export TMPDIR=$O
cp "$E/pack-krow-attn.txt" "$O/list.txt"
: > "$O/mod/SHA256SUMS"
for arm in "${arms[@]}"; do
  k=${arm:1:1}; flags=(-mllvm -structurizecfg-skip-uniform-regions)
  if [[ $arm == r* ]]; then
    op=rmq; mod=vj_hy41_rmq; old=${mod}_k$k; flags=(-mllvm -disable-machine-licm "${flags[@]}")
  elif [[ $arm == z* ]]; then
    op=sum; mod=vj_hy41_draft_split; old=vj_hy41_draft_sum4_r3; flags=(-DHY41_DRAFT_SEPARATE_APPEND "${flags[@]}")
    echo "SPREAD $old 1408 -" >> "$O/list.txt"
  elif [[ $arm == i* ]]; then
    op=in; mod=vj_hy41_rmi; old=${mod}_in4_k$k
  else
    op=val; mod=vj_hy41_rmi; old=${mod}_val_k$k
  fi
  new=${old}_$suffix; file=vj_hy41_${suffix}_${old#vj_hy41_}.hsaco; out=$O/mod/$file
  python3 -B tools/hy41_climb_${op}_gen.py "$arm" "$O/$arm.hip"
  "$R/bin/hipcc" --offload-arch=gfx906 --genco -fuse-cuid=none -O3 -ffp-contract=off -std=c++17 -I. "${flags[@]}" -D$old=$new -x hip "$O/$arm.hip" -o "$O/$arm.bundle"
  "$R/lib/llvm/bin/clang-offload-bundler" --type=o --unbundle --input="$O/$arm.bundle" --targets=hipv4-amdgcn-amd-amdhsa--gfx906 --output="$out"
  "$D/cmake/vj_hsaco_gate" "$out"
  python3 -B tools/hy41_hazard_check.py "$out"
  python3 -B tools/hy41_barrier_check.py "$out"
  python3 -B tools/hy41_fp_check.py "$out:$new" "$E/mod/$mod.hsaco:$old"
  scored=$mod; if [[ $arm == z* ]]; then scored=$old; fi
  for i in "$out" "$D/$arm/$scored.hsaco"; do
    "$R/lib/llvm/bin/llvm-objcopy" --dump-section .text="$O/${i##*/}.text" "$i" "$O/copy.o"
  done
  cmp "$O/$file.text" "$O/$scored.hsaco.text"
  awk -v a="$old" -v b="$new" '$2==a{$2=a"<"b;n++}1; END{if(n!=1)exit 1}' "$O/list.txt" > "$O/list.new"
  mv "$O/list.new" "$O/list.txt"
  echo "$(sha256sum "$out"|cut -d' ' -f1) $(stat -c %s "$out") $file" >> "$O/mod/SHA256SUMS"
done
if [[ $suffix == va3z ]]; then exec python3 -B tools/hy41_climb_sum_check.py z17; fi
python3 -B - "$D" <<'PY'
import sys,json,pathlib
D=pathlib.Path(sys.argv[1]);load=lambda v:json.loads((D/v/'results.json').read_text())
def totals(c,variants):
 total=0
 for base in ['r','l']:
  ref=load(base+'base')
  for k,w in [(2,16),(3,14),(4,31)]:
   db=load(variants.get(base+str(k),base+'base'));assert db['version']==ref['version']
   for l,n in ((0,12),(2,30)):
    key=f'{c}-{k}-{l}';us,h=db['cases'][key];assert h==ref['cases'][key][1];total+=us*n*w/75
 return total
a,b=([totals(c,{v[:2]:v for v in vs}) for c in range(3)] for vs in ([],['r378','r479','l351','l451']))
print('SIMULATED',a,b,'gain',max(a)-max(b),'score',12275+max(b)-max(a));assert max(a)-max(b)>=15
PY
