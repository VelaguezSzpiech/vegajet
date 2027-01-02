#!/bin/bash
# bounds_all2.sh : idxscan with the split index (scan), alone (scan1) and with csarows (all): fixed order, nothing lost, every address inside its buffer
cd "$(dirname "$0")"; export MOD=mod/r5; bad=0; n=0
for p in 32761 32764 32768 65532 65536 262128 524288 1047920 1048570; do for m in 1 2 3 4 5 6; do
  N=1 bash order2.sh $p $m off >/dev/null; for a in scan scan1 all; do rm -f tmp/lo2/$p.$m.$a.tsv.buf; o=$(N=3 bash order2.sh $p $m $a 2>&1 | grep -E "PASS|FAIL|RECORDER" | cut -c1-120 | sort -u | tr '\n' ';'); r=$(python3 tidy/tests/bounds_check.py tmp/lo2/$p.$m.$a.tsv.buf tmp/lo2/$p.$m.off.tsv.buf 2>&1 | grep -vE "^launches|^synth" | tail -3)
   n=$((n+1)); if [[ $o$r == *FAIL* || $o$r == *RECORDER* || $r != *"PASS bounds"* || $(grep -o PASS <<<"$o" | wc -l) != 2 ]]; then bad=$((bad+1)); echo "$p $m $a: $o $r"; fi; done; rm -f tmp/lo2/$p.$m.*; done; done
echo "bounds_all2: cases $n bad $bad"
