#!/bin/bash
# bounds_all.sh : addresses of every launch, all row counts, edges of the long range and of the index; the last case must FAIL
cd "$(dirname "$0")"; B=../src/tests/bounds_check.py; bad=0
for p in 32761 32764 32768 65532 65536 262128 524288 1047920 1048570; do for m in 1 2 3 4 5 6; do
  N=1 bash order.sh $p $m off >/dev/null; for a in chain chain+split; do rm -f tmp/lo/$p.$m.$a.tsv.buf; o=$(N=3 bash order.sh $p $m $a | grep -E "PASS|FAIL|RECORDER" | cut -c1-90 | sort | uniq | tr '\n' ';'); r=$(python3 $B tmp/lo/$p.$m.$a.tsv.buf tmp/lo/$p.$m.off.tsv.buf 2>&1 | grep -vE "^launches|^not|^synth" | tr '\n' ';'); echo "$p rows $m $a: $r $o"; [[ $r == PASS* && $o != *FAIL* && $o != *RECORDER* ]] || bad=1; done; done; done
N=1 bash order.sh 262128 6 chain+split past >/dev/null; if python3 $B tmp/lo/262128.6.chain+splitpast.tsv.buf | tail -1 | grep -q "^FAIL"; then echo "PASS counter-test: queries over the end of the stage are refused"; else bad=1; fi
[[ $bad == 0 ]] && echo "ALL bounds_all PASS" || echo "bounds_all FAIL"
