#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
repo(){ git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> "$@"; }
n=$1; k=$2; pattern=$3; opt=$4; msg=$5
if grep -q " $n PASS " NOTES.md; then exit 0; fi
if [[ $n != hc850 ]]; then
 test -z "$(repo status --porcelain)"
 repo merge --no-edit qwen4/fused
 test ! -e "$n" && test ! -e "$n.rc" || exit 3
 repo apply -p2 -C1 "../work/$n.patch"
 repo diff --check
 bash probe45.sh check "$n"
fi
date; echo "$n checking"
while [ ! -s "$n.rc" ]; do sleep 8; done
grep -E 'exit |FAIL|Assertion|ALL .*PASS' "$n.log" || :
grep -qx 0 "$n.rc"
awk -v p="$pattern" '$1~p{print; n++; if ($2>40 || $5!=0) bad++} END{exit (!n||bad)}' "$n/build.log"
python3 ../../fused/work/waves.py "$n/vj_q4_$k.co" | grep -E "$pattern" > "$n.waves"
awk '{print; if ($4<28 || $4>40) bad++} END{exit (!NR||bad)}' "$n.waves"
repo diff --check
repo commit -am "$msg"
printf '\n- %s %s PASS (build, strict gate, both emulators, scratch 0; waves.py reserved %s VGPR). Coordinator E=$W/%s/vj_q4_engine, compare VJ_Q4_OLD_%s=1.\n' "$(repo rev-parse --short HEAD)" "$n" "$(awk '{print $4}' "$n.waves" | sort -u | paste -sd, -)" "$n" "$opt" >> NOTES.md
