#!/bin/bash
# chain18.sh   coordinator only: the ONE verdict series of engine_v18: full64, 64 rows. German with planted errors, code (rule per text), then yard1 to yard4 (yardstick, sum over the four), last the old tool prompt as information only.
# One text per job, one job at a time. START at 54 C memory or less; once a part of this series has passed 79 C junction, all following parts at 50 C or less (read from the logs, so also after a new start).
# rc 6 (time of one job used up) goes on under the next letter; finished decodings are kept.
# EVERY OTHER STOP ENDS THE CHAIN. After heat, a lost connection or a closed queue it says the cause and which part comes next. The coordinator looks, clears NO-CARDS and starts the chain again. This script never touches NO-CARDS.
# A finished verdict is NEVER repeated: a text with PASS is skipped in a new start; a FAIL (also one that stands in the log of a stopped part) ends the series at once, the other texts are not run any more.
# DISK: after each finished text its decodings move to the bulk drive (move_state.py) before the next text starts. Floors: 12 GB free on /srv/dev, 10 GB on /srv/dev-bulk. The decodings shared by all texts stay in prefill/decodings.
W=/srv/dev/projects/hy41-flash/prefill/work; cd $W
S18=/srv/dev/projects/hy41-flash/prefill/state18; B18=/srv/dev-bulk/builds/hy41/prefill/state18; O=/srv/dev-bulk/builds/hy41/prefill/engine_v18; FLOOR=12
hot() { curl -s -m 5 http://127.0.0.1:7799/api | python3 -I -c 'import json,sys; print(int(max(x["memory"] for x in json.load(sys.stdin)["cards"])))' 2>/dev/null; }
cool() { cat cards/v18-b64-full64-*.log 2>/dev/null | grep -hE '^(peak memory|STOPPED at junction)' | sed -E 's/.*junction [A-Za-z]+ \[//; s/\].*//' | tr ', ' '\n\n' | awk 'BEGIN{m=0} $1+0>m{m=$1+0} END{print (m>79 ? 50 : 54)}'; }
one() { local n=$1 t=$2 N=$3 r m i c; c=$(cool); m=
  for i in $(seq 180); do m=$(hot); [ -n "$m" ] && [ "$m" -le $c ] && break; m=; sleep 10; done; [ -n "$m" ] || { echo "cards not cool enough ($c C) after 30 minutes"; return 4; }
  echo "== $N $(date +%T), start limit $c C"; BUDGET=$([[ $t = tool || $t = yard* ]] && echo 68 || echo 58) ./step_engine18.sh $n $t $N --full64 > cards/$N.out 2>&1; r=$?
  grep -hE 'RAS|^JUDGE   .* (round|pos) [0-9]+|once more in one piece|old rule A|^JUDGE [a-z0-9+]* way [a-z0-9]* rows [0-9]*|forced:|NEW at|^LOCAL [a-z0-9]* rows|worst of all sound|above the limit|GREY|remark|cross-check|PROGRAM ERROR|^YARD|^YARDSTICK|REMARK|INFORMATION|^PASS|RESULT|REFUSED|refused|^EXPECTED|still open|^STATE|peak memory' cards/$N.out | sort -u | cut -c1-300 | head -60; echo "rc=$r"; tail -n 1 ../../CARD-LOG.tsv | cut -c1-120
  [ $r = 0 ] || return $r; python3 -B ../../loop.py prefill RESULT $N 0 0 "$t, $n rows: PASS by the fixed rule" 2>&1 | tail -1 | cut -c1-120; }
parts() { local n=$1 t=$2 p r N why
  for p in a b c d e f g h i j k l m n o p q r s t u v w x y z; do N=v18-b64-full64-$t-$p; [ ! -e cards/$N.log ] || continue      # letters of earlier starts stay used
    one $n $t $N; r=$?
    if [ $r = 6 ] && [ -e cards/$N.log ] && grep -q '^JUDGE UNFINISHED' cards/$N.log; then
      VJ_LANE=prefill ../../card.sh explain $N "planned stop, time of one job used up (JUDGE UNFINISHED), finished decodings kept, next part goes on" > /dev/null 2>&1
      python3 -B ../../loop.py prefill RESULT $N 0 0 "$t, $n rows: part $p, time of one job used up, goes on" 2>&1 | tail -1 | cut -c1-120; continue; fi
    [ $r != 0 ] && [ $r != 5 ] && [ -e cards/$N.log ] || return $r
    why=$(python3 -I after_stop.py $t $r cards/$N.log cards/$N.out); echo "CHAIN STOPPED at $N, $why"
    if [[ $why = final:* ]]; then [ $t = tool ] || printf 'FAIL\t0,1,2\t%s\t%s\ttext-%s\t--full64\n' $n $N $t >> STEPS8.tsv; return 5; fi
    if [[ $why = heat:* || $why = lost:* || $why = closed:* ]]; then echo "NEXT: look at the cause ($W/cards/$N.log and .out), then"
      echo "  cd $W && VJ_LANE=prefill ../../card.sh explain $N \"CAUSE AND WHAT WAS CHECKED\""; [ ! -e NO-CARDS ] || echo "  clear NO-CARDS by hand, it says: $(cat NO-CARDS)"
      echo "  ./chain18.sh   goes on with $t under the next letter, start limit $(cool) C, finished decodings are kept"; else echo "NEXT: the coordinator decides"; fi
    return $r; done; echo "$t: all 26 letters used"; return 6; }
[ $# = 0 ] || { echo "no arguments: one series, full64, 64 rows"; exit 2; }
[ ! -e NO-CARDS ] || { echo "NO-CARDS is set, only the coordinator clears it: $(cat NO-CARDS)"; exit 4; }
[ -s false_alarm.txt ] || { echo "false_alarm.txt is missing (rate of the finished power table, goes into the report): no start"; exit 3; }
# third lock (coordinator, 2026-12-26): the series waits for the measurement of the exact way 24. START-OK is written only on the coordinator's direct word for this series, DENSE-OK alone opens nothing
[ -e /srv/dev/projects/hy41-flash/prefill/work/SERIES-GO ] || { echo "SERIES-GO is missing: only the coordinator creates it"; exit 4; }
[ -s START-OK ] || { echo "START-OK is missing: the series starts only on the direct word of the coordinator (it waits for way 24)"; exit 3; }
[ -e DENSE-OK ] && [ -e YARDSTICK-OK ] || { echo "DENSE-OK or YARDSTICK-OK is missing: no start"; exit 3; }
[ "$(tail -1 state_test18.log 2>/dev/null)" = "STATE TEST PASS" ] && [ state_test18.log -nt $O/hy41_prefill_engine ] || { echo "state test has not passed with this engine: no start"; exit 3; }
# the yardstick applies only to an engine whose head is shown to be unchanged: proof for this source and these kernels, with the planted change seen
[ "$(grep -c '^HEADPROOF .* equal in whole, exact64 and full64' head_proof.log)" = 2 ] && grep -q '^planted: FATAL: HEAD DIFFERS' head_proof.log && git -C ../src diff --quiet 87bfce4d -- tools/hy41_prefill_engine.cpp core ops/kernels || { echo "head not shown to be unchanged for this source: no start"; exit 3; }
./modsame.sh engine_v17 engine_v18 || { echo "kernels are not those of the speed load: no start"; exit 3; }
! grep -qP '^FAIL\t0,1,2\t64\tv18-[^\t]*\t(text-|yardstick)[^\t]*\t--full64$' STEPS8.tsv || { echo "a text has already failed: the series is over, no repeat"; exit 5; }
# all parts of a text must give the same verdict and the same counts, also when the chain is started again
same() { [ $1 = tool ] || [ "$(cat cards/v18-b64-full64-$1-?.log | grep -E "^(JUDGE $1 way full64 rows 64: |YARD $1 way full64 )" | sort -u | wc -l)" = $([[ $1 = yard* ]] && echo 2 || echo 1) ] || { echo "$1: the parts give different verdict lines, mistake in the program: stop, the coordinator decides"; return 1; }; }
away() { [ -e $S18/$1 ] || return 0; nice -n 19 ionice -c3 python3 -I move_state.py $S18 $B18 $1 || { echo "$1 is judged, but its decodings are not moved: stop"; return 8; }; }
for t in de code yard1 yard2 yard3 yard4 tool; do
  if grep -qP "^PASS\t0,1,2\t64\tv18-[^\t]*\ttext-$t\t--full64$" STEPS8.tsv || { [ $t = tool ] && grep -qs '^INFORMATION tool' cards/v18-b64-full64-tool-*.out; }; then same $t || exit 1; echo "== $t is already judged, not repeated"; away $t || exit 8; continue; fi
  # a text of 130 rows keeps about 4 GB, the short ones under 0.5: the floor must hold when the text is done. A part reads only the folder of its own text
  free=$(df -BG --output=avail /srv/dev/projects | tail -1 | tr -dc 0-9); need=$((FLOOR + 1)); [[ $t = de || $t = code || -n "$(find $S18/$t -type f -print -quit 2>/dev/null)" ]] || need=$((FLOOR + 4))
  [ $free -ge $need ] || { echo "only $free GB free on /srv/dev, $need needed before $t (floor $FLOOR): no start"; exit 8; }
  export STATE=$S18/$t; mkdir -p $STATE; parts 64 $t; r=$?; echo "== 64 $t --full64: rc=$r"; [ $r = 0 ] || exit $r; same $t || exit 1; away $t || exit 8; done
grep -hE '^(YARDSTICK|REMARK|Condition|Belongs)' cards/yardstick-v18-b64-full64-yard4-*.txt; echo "DONE: series over, see above"
