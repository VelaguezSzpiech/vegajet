#!/bin/bash
set -eu
if ! grep -q ' hc842 PASS ' NOTES.md; then
 while [ ! -s hc842.rc ]; do sleep 8; done
 grep -qx 0 hc842.rc
 grep -E 'exit |FAIL|Assertion' hc842.log
 awk '$1=="vj_q4_hc_raw_first_m8" {print; ok=($2<=40 && $5==0)} END{exit !ok}' hc842/build.log
 git -C ../src diff --check
 git -C ../src -c user.name='Qwen4 pi' -c user.email=<email> commit -am 'q4: issue both eight-row mixer activation reads before the weight tile'
 printf '\n- %s hc842 PASS (build, strict gate, both emulators). E=$W/hc842/vj_q4_engine; compare VJ_Q4_OLD_HC8=1.\n' "$(git -C ../src rev-parse --short HEAD)" >> NOTES.md
fi
bash step37.sh set1642 '^vj_q4_set16_pair$' 'q4: share both K stripes across sixteen set projections at a single barrier' VJ_Q4_OLD_SET16=1
bash step37.sh up842 '^vj_q4_prefill_up_q[45]k$' 'q4: issue eight grouped prefill gate/up pairs in parallel per task tile' VJ_Q4_OLD_PREFILL_UP=1
