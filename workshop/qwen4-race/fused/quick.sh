#!/bin/sh
# quick.sh BUILD NAME: one row against many rows, all paths against rounding, raw profile, step profile, speeds of two prompts. About 4 minutes of card time.
R=/srv/dev/projects/qwen4-race; b=$1; o=$R/fused/work/quick_$2; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; mkdir -p $o
E="$b/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ranks 3 --devices 0,1,2 --chunk 32"
job() { n=$1; m=$2; shift 2; [ $(( $(date +%s) + m )) -gt ${END:-9999999999} ] && { echo "$n: skipped, no time left"; return; }
  $R/gq3.sh fused-$n $m "$@" > $o/$n.log 2>&1; echo "$(date +%T) $n: exit $?"; grep -q "timed out" $o/$n.log && { echo "STOP: a wait timed out in $n"; exit 2; }; }
job check 120 $E --verify-batch --chats 4 --tokens 16 --chunk 16; grep -h VERIFY-BATCH $o/check.log
job profile 60 $E --prefill 32 --tokens 48 --profile; grep -E "us  |span|MEASURED" $o/profile.log | cut -c1-120 | head -22
job steps 60 $E --step-profile; grep -E "STEP|us  |span" $o/steps.log | cut -c1-90 | grep -vE " [0-9]{1,2}\.[0-9] us|  [0-9]\.[0-9] us" | head -60
job path 90 $E --path-test $R/fused/work/p26.ids --tokens 96; grep PATH $o/path.log | sed -E 's/score change //' | cut -c1-170
grep -E -m1 "^([0-9]+ ){20}[0-9]+ *$" $R/fused/work/base.ids > $o/p.ids; awk 'NF==32' $R/fused/work/base.ids >> $o/p.ids
job base 120 $E --chats 1 --tokens 97 --baseline $o/p.ids; grep -E "^decode" $o/base.log | cut -c1-110
