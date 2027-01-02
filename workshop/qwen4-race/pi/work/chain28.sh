#!/bin/bash
set -eu
export TMPDIR=$PWD PYTHONDONTWRITEBYTECODE=1
repo(){ git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> "$@"; }
step(){
 local name=$1 msg=$2
 if grep -q " $name PASS " NOTES.md; then return; fi
 if [ "$name" != gdn28 ]; then
   test -z "$(repo status --porcelain)"
   repo merge --no-edit qwen4/fused
   test ! -e "$name" && test ! -e "$name.rc" || exit 3
   repo apply "../work/$name.patch"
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
step gdn28 'q4: spread one-row convolution and GDN over 16 waves per head'
step set28 'q4: issue both Q8 stripes directly per wave for one-row sibling projections'
step out28 'q4: stream one-row Q8 attention outputs directly, masking the second stripe'
step router28 'q4: reuse wave-local softmax and top-k for the last raw router group'
step slots628 'q4: prefetch all Q6_K slot activations and synchronize quantization within each wave'
step slots528 'q4: use the same wave-local activation pipeline for Q5_K slots'
date; echo COMPLETE
