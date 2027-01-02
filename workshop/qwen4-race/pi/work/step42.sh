#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
repo(){ git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> "$@"; }
n=$1; pattern=$2; msg=$3; opt=$4
if grep -q " $n PASS " NOTES.md; then exit 0; fi
if [ "$n" != up437 ]; then
 test -z "$(repo status --porcelain)"
 repo merge --no-edit qwen4/fused
 test ! -e "$n" && test ! -e "$n.rc" || exit 3
 repo apply -C1 "../work/$n.patch"
 repo diff --check
 bash probe31.sh check "$n"
fi
date; echo "$n checking"
while [ ! -s "$n.rc" ]; do sleep 8; done
grep -E 'exit |FAIL|Assertion|ALL .*PASS' "$n.log" || :
grep -qx 0 "$n.rc"
awk -v p="$pattern" '$1~p{print; n++; if ($2>40 || $5!=0) bad++} END{exit (!n||bad)}' "$n/build.log"
repo diff --check
if [ "$n" = inputs42 ]; then repo add tools/q4/q4_draft_inputs.hpp; fi
repo commit -am "$msg"
printf '\n- %s %s PASS (build, strict gate, both emulators). Coordinator: E=$W/%s/vj_q4_engine for payloads above. Compare default to %s.\n' "$(repo rev-parse --short HEAD)" "$n" "$n" "$opt" >> NOTES.md
