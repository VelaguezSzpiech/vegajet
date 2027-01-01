#!/bin/sh
# Card block of the fused engine: block.sh BUILD. Each job stays below 300 s; no job starts if it could end after 38 minutes.
R=/srv/dev/projects/qwen4-race; b=$1; o=$R/fused/work/run_$(date +%H%M); W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; mkdir -p $o; t0=$(date +%s)
E="$b/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
T="$E --ranks 3 --devices 0,1,2 --chunk 32 --chats 1 --tokens 97"
job() {  # NAME MAXSEC cmd...
  n=$1; m=$2; shift 2
  [ $(( $(date +%s) + m )) -gt ${END:-$((t0 + 2280))} ] && { echo "$n: skipped, no time left"; return 1; }
  CARDS=${CARDS:-0,1,2} $R/gq3.sh $(case $n in fused-*) echo $n;; *) echo fused-$n;; esac) $m "$@" > $o/$n.log 2>&1; rc=$?
  echo "$(date +%T) $n: exit $rc"
  # A wait that ran into its limit means a broken exchange: stop everything.
  grep -q "timed out" $o/$n.log && { tail -3 $o/$n.log; echo "STOP: wait timed out in $n"; exit 2; }
  return $rc
}
text() { grep '^ids:' $o/$1.log | head -2 | cmp -s - $o/two.txt && echo "$1: same text as base" || echo "$1: DIFFERENT TEXT or no output"; }
F=${FLAGS---no-merge}
job check 150 $E $F --ranks 3 --devices 0,1,2 --verify-batch --chats 4 --tokens 16 --chunk 16 || { tail -5 $o/check.log; exit 1; }
grep -q PASS $o/check.log || echo "NOTE: one row and many rows disagree, see check.log"
job profile 90 $E $F --ranks 3 --devices 0,1,2 --prefill 32 --chunk 32 --tokens 48 --profile
job fused-base 290 $T $F --baseline $R/fused/work/base.ids || { tail -5 $o/fused-base.log; exit 1; }
job cache 200 $E $F --ranks 3 --devices 0,1,2 --cache-test $R/fused/work/base.ids --tokens 48 --chunk 32 --chats 1
job suite_dp3 290 $E $F --ranks 1 --dp 3 --devices 0,1,2 --suite --chats 24 --chunk 32
job suite_tp3 290 $E $F --ranks 3 --devices 0,1,2 --suite --chats 24 --chunk 32
echo "logs: $o, $(( ($(date +%s) - t0) / 60 )) min"
grep -HE "^decode|DIFFERS|MEASURED|from the cache|^runs" $o/*.log | sed "s|$o/||" | cut -c1-200
