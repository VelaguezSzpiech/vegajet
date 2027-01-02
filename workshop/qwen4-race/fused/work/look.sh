#!/bin/sh
# look.sh DIR IDS TOKENS LOOKUP DEPTH: raw and MTP with and without copied drafts
R=/srv/dev/projects/qwen4-race; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL
for l in 0 $4; do echo "== $2, up to $l copied"; $R/gq3.sh fused-look 110 $1/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ranks 3 --devices 0,1,2 --chunk 32 --chats 1 --max-seq 4096 --tokens $3 --mtp-depth $5 --lookup $l --baseline $2 > $R/fused/work/look/last-$(basename $2 .ids)-$l.log 2>&1
grep -E "^== chats|^decode|^copied|DIFFERS|differ|die|rror" $R/fused/work/look/last-$(basename $2 .ids)-$l.log | cut -c1-190; done
