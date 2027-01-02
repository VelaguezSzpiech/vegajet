#!/bin/sh
# adapt.sh DIR IDS TOKENS LOOKUP LIMIT MAXSEC: 1 and 2 drafts fixed, then up to LIMIT chosen per round
R=/srv/dev/projects/qwen4-race; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; L=$R/fused/work/look/adapt2-$(basename $2 .ids)-$4-$5.log
$R/gq3.sh fused-adapt $6 $1/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ranks 3 --devices 0,1,2 --chunk 32 --chats 1 --max-seq 4096 --tokens $3 --mtp-depth 3 --adaptive $5 --lookup $4 --baseline $2 > $L 2>&1; echo "$(basename $L) exit $?"
awk '/^== chats/{split($5,a,",");m=a[1]} /^decode/{s[m]+=$8;n[m]++;t[m]+=$5;k[m]+=$2;if(!(m in lo)||$8<lo[m])lo[m]=$8;if($8>hi[m])hi[m]=$8} END{for(m in s)printf "mtp %s: %.1f-%.1f, mean %.1f, all tokens over all time %.1f (%d)\n",m,lo[m],hi[m],s[m]/n[m],k[m]*1e3/t[m],n[m]}' $L | sort
grep -E "DIFFERS|differ from|heat pauses|error" $L | cut -c1-160; grep "^adaptive" $L | awk 'NR%3==1' | cut -c1-190
