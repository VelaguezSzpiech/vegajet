#!/bin/sh
# prof.sh BUILD NAME [flags]: stage times of raw decoding on three cards. Never starts if it could pass END (HH:MM).
R=/srv/dev/projects/qwen4-race; b=$1; n=$2; shift 2; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL
[ $(( $(date +%s) + 90 )) -gt $(date -d ${END:-13:21} +%s) ] && { echo "$n: no time left"; exit 1; }
CARDS=0,1,2 $R/gq3.sh fused-prof-$n 90 $b/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file \
  --ranks 3 --devices 0,1,2 --prefill 32 --chunk 32 --tokens 48 --profile "$@" > $R/fused/work/prof_$n.log 2>&1; echo "$n exit $?"; tail -45 $R/fused/work/prof_$n.log | cut -c1-160
