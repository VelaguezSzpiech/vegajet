#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
repo(){ git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> "$@"; }
step(){
 local name=$1 msg=$2
 if grep -q " $name PASS " NOTES.md; then return; fi
 if [ "$name" != out436 ]; then
   test -z "$(repo status --porcelain)"
   repo merge --no-edit qwen4/fused
   test ! -e "$name" && test ! -e "$name.rc" || exit 3
   repo apply -C2 "../work/$name.patch"
   repo diff --check
   bash run28.sh check "$name"
 fi
 date; echo "$name checking"
 while [ ! -s "$name.rc" ]; do sleep 10; done
 grep -E 'exit |FAIL|Assertion|ALL .*PASS' "$name.log" || :
 grep -qx 0 "$name.rc"
 repo diff --check
 repo commit -am "$msg"
 printf '\n- %s %s PASS (build, strict gate, both emulators). Coordinator: E=$W/%s/vj_q4_engine for payloads above.\n' "$(repo rev-parse --short HEAD)" "$name" "$name" >> NOTES.md
}
step out436 'q4: share activation tiles across check outputs with masked TP shard tails'
step down436 'q4: stage HC check activation pairs across four outputs and prefetch the second pair'
date; echo COMPLETE
