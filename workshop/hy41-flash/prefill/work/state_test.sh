#!/bin/bash
# state_test.sh   the new stops of engine_v15 around kept decodings, on the CPU with the stand-in (its zeros end in rc 5 when a run gets to the end). SHIM = library that makes every kept decoding 1.5 s late.
cd /srv/dev/projects/hy41-flash/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/engine_v15; X=/srv/dev/projects/hy41-flash/prefill/state-test; SHIM=$1; rm -rf $X; mkdir -p $X; bad=0
unset VJ_REAL_READS; export CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 SLIDE_K=3
run() {      # name, budget, expected rc, expected line, [environment]
  STATE=$X; BUDGET=$2; . ./engine_args15.sh; engine_args 64 de $O/dump-dry; rc=0; env ${5:-A=1} ../../heavy.sh timeout 1500 $O/replay "${A[@]}" > $X.log 2>&1 || rc=$?
  ok=ok; [ $rc = $3 ] && grep -qE "$4" $X.log || { ok=WRONG; bad=1; tail -3 $X.log | cut -c1-200; }; echo "TEST $1: rc $rc (expected $3): $ok"; grep -hE '^(STATE|NO PROGRESS|JUDGE UNF|FATAL)|shown by a start before' $X.log | sed 's/^/     /' | cut -c1-200; }
run "no state at all, enough time" 100000 5 '^STATE read: 8 kept .*new decodings kept: [1-9]'
run "everything kept, enough time" 100000 5 '^STATE read: [1-9][0-9]* kept .*new decodings kept: 0'
run "everything kept, one-piece check not repeated" 100000 5 'shown by a start before this one'
run "slow state" 100000 8 '^STATE TOO SLOW' LD_PRELOAD=$SHIM
run "everything kept, no time" 1 8 '^NO PROGRESS'
f=$(find $X -name nudge3 | head -1); rm "$f"
run "one nudge missing" 100000 5 'new decodings kept: 1$'
f=$(find $X -name nudge3 | head -1); truncate -s 1000000 "$f"
run "one nudge cut short" 100000 1 'damaged file'
rm -rf $X/*; run "state folder empty, no time" 1 8 '^NO PROGRESS'
rm -rf $X $X.log; [ $bad = 0 ] && echo "STATE TEST PASS" || echo "STATE TEST FAIL"
