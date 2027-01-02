#!/bin/bash
# state_test.sh   the new stops of engine_v18 around kept decodings, on the CPU with the stand-in (its zeros end in rc 5 when a run gets to the end). SHIM = library that makes every kept decoding 1.5 s late.
cd /srv/dev/projects/hy41-flash/prefill/work; O=/srv/dev-bulk/builds/hy41/prefill/engine_v18; X=/srv/dev/projects/hy41-flash/prefill/state-test18; SHIM=$1; rm -rf $X; mkdir -p $X; bad=0
unset VJ_REAL_READS; export CWSR=20930560 MODINDEX=$O/index.txt VJ_VA_SLIDE=1 VJ_ALLOW_GPU=1 VJ_CODE_VRAM=1 VJ_VRAM_KERNARG=1 SLIDE_K=3
run() {      # name, budget, expected rc, expected line, [environment]
  STATE=$X/${S:-s1}; DEC=$X/dec; mkdir -p $STATE $DEC; BUDGET=$2; . ./engine_args18.sh; engine_args 64 de $O/dump-dry --full64; rc=0; env ${5:-A=1} ../../heavy.sh timeout 1500 ${P:-$O/replay} "${A[@]}" > $X.log 2>&1 || rc=$?
  ok=ok; [ $rc = $3 ] && grep -qE "$4" $X.log || { ok=WRONG; bad=1; tail -3 $X.log | cut -c1-200; }; echo "TEST $1: rc $rc (expected $3): $ok"; grep -hE '^(DECODINGS de|STATE|NO PROGRESS|JUDGE UNF|FATAL)|shown by a start before' $X.log | sed 's/^/     /' | cut -c1-200; }
run "no state at all, enough time" 100000 5 '^STATE read: 8 kept .*new decodings kept: [1-9]'
run "everything kept, enough time" 100000 5 '^STATE read: [1-9][0-9]* kept .*new decodings kept: 0'
run "everything kept, one-piece check not repeated" 100000 5 'shown by a start before this one'
run "slow state" 100000 8 '^STATE TOO SLOW' LD_PRELOAD=$SHIM
run "everything kept, no time" 1 8 '^NO PROGRESS'
# decodings of another engine: the same program with a few bytes behind it counts as another one
for i in 2 3; do cp $O/replay $X/replay$i; echo $i >> $X/replay$i; done; pl=$(find $X/dec -name plain) n1=$(find $X/dec -name nudge1)
flip() { python3 -I -c "import sys; f=open(sys.argv[1],'r+b'); f.seek(int(sys.argv[2])); b=f.read(1)[0]; f.seek(-1,1); f.write(bytes([b^1]))" "$1" $2; }
P=$X/replay2 S=s2 run "other engine, plain repeated" 100000 5 '^DECODINGS de plain of engine .* repeated in full by this engine: equal bit by bit'
P=$X/replay2 S=s2 run "other engine, started again" 100000 5 'new decodings kept: 0'; ! grep -q 'repeated in full' $X.log || { echo "WRONG: repeated once more"; bad=1; }
rm -r $X/s2; P=$X/replay2 S=s2 run "other engine, one nudge repeated" 100000 5 '^DECODINGS de nudge 1 of engine .* repeated in full by this engine: equal bit by bit'; [ $(grep -c 'repeated in full' $X.log) = 2 ] || { echo "WRONG: not exactly plain and one nudge"; bad=1; }
flip $n1 5000; P=$X/replay2 S=s2 run "nudge changed after its proof" 100000 1 'is not the one that was repeated'
P=$X/replay3 S=s3 run "other engine, nudge has one other bit" 100000 1 'nudge 1 of engine .*: DIFFERS'; flip $n1 5000
flip $pl 5000; P=$X/replay3 S=s4 run "other engine, plain has one other bit" 100000 1 'plain of engine .*: DIFFERS'; flip $pl 5000
flip $pl 14; P=$X/replay3 S=s5 run "made with other decode code" 100000 1 'REFUSED kept decoding'; flip $pl 14
f=$(find $X -name nudge3 | head -1); rm "$f"
run "one nudge missing" 100000 5 'new decodings kept: 1$'
f=$(find $X -name nudge3 | head -1); truncate -s 1000000 "$f"
run "one nudge cut short" 100000 1 'damaged file'
rm -rf $X/*; run "state folder empty, no time" 1 8 '^NO PROGRESS'
rm -rf $X $X.log; [ $bad = 0 ] && echo "STATE TEST PASS" || echo "STATE TEST FAIL"
