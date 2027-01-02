#!/bin/sh
# next_block.sh BUILD NAME (env END=epoch): quick.sh, then the paths on the odd 28-token prompt and the speeds of all short prompts; writes the raw texts for llama.cpp.
R=/srv/dev/projects/qwen4-race; b=$1; n=$2; o=$R/fused/work/quick_$n; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; mkdir -p $o
[ "$(cat $b/build.rc $b/test_q4_tp3.rc $b/test_q4_emu.rc | tr -d '\n')" = 000 ] || { echo "build not cleared by gate and tests"; exit 1; }
sh $R/fused/quick.sh $b $n || exit
E="$b/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ranks 3 --devices 0,1,2 --chunk 32"
job() { j=$1; m=$2; shift 2; [ $(( $(date +%s) + m )) -gt ${END:-9999999999} ] && { echo "$j: skipped, no time left"; return; }
  $R/gq3.sh fused-$j $m "$@" > $o/$j.log 2>&1; echo "$(date +%T) $j: exit $?"; }
job path28 90 $E --path-test $R/fused/work/p28.ids --tokens 96; grep PATH $o/path28.log | cut -c1-170
awk 'NF<200' $R/fused/work/base.ids > $o/short.ids
job short 180 $E --chats 1 --tokens 97 --baseline $o/short.ids; grep -E "DIFFERS" $o/short.log | sort | uniq -c
