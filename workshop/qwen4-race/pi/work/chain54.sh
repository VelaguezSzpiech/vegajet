#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
repo(){ git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> "$@"; }
step(){
 local n=$1 pattern=$2 opt=$3 msg=$4
 if grep -q " $n PASS " NOTES.md; then return; fi
 if [[ $n != qsa54 ]]; then
  test -z "$(repo status --porcelain)"
  repo merge --no-edit qwen4/fused
  test ! -e "$n" && test ! -e "$n.rc" || exit 3
  repo apply -p1 "../work/$n.patch"
  repo diff --check
  bash probe45.sh check "$n"
 fi
 date; echo "$n checking"
 while [ ! -s "$n.rc" ]; do sleep 8; done
 grep -E 'exit |FAIL|Assertion|ALL .*PASS' "$n.log" || :
 grep -qx 0 "$n.rc"
 awk -v p="$pattern" '$1~p{print; n++; if ($2>40 || $5!=0) bad++} END{exit (!n||bad)}' "$n/build.log"
 python3 ../../fused/work/waves.py "$n/vj_q4_full_attn.co" | grep -E "$pattern" > "$n.waves"
 awk '{print; if ($4<28 || $4>40) bad++} END{exit (!NR||bad)}' "$n.waves"
 repo diff --check
 repo commit -am "$msg"
 printf '\n- %s %s PASS (build, strict gate, both emulators, scratch 0; waves.py reserved %s VGPR). Coordinator E=$W/%s/vj_q4_engine, compare VJ_Q4_OLD_%s=1.\n' "$(repo rev-parse --short HEAD)" "$n" "$(awk '{print $4}' "$n.waves" | sort -u | paste -sd, -)" "$n" "$opt" >> NOTES.md
}
step qsa54 'vj_q4_qsa_(blocks|select)' QSA 'Split sparse index scoring into waves and select exact top blocks by radix'
step scores54 vj_q4_sparse_scores SPARSE_SCORES 'Score a full contiguous sparse key quartet per wave'
step values54 vj_q4_sparse_values SPARSE_VALUES 'Pair strided sparse value quartets without reducing decode parallelism'
step prefill54 'vj_q4_qsa_(prefill|blocks)' QSA_PREFILL 'Share each sparse prefill query across four scoring waves'
