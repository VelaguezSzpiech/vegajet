#!/bin/sh
# drafts.sh BUILD: 7 drafts in every round, confidence and outcome of each into work/look/drafts-*.log
cd /srv/dev/projects/qwen4-race/fused; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL
for x in "quick_all29/short 260 170" "quick_all29/long 400 60" "look/both 400 80"; do set -- $1 $x; VJ_Q4_DRAFT_ALL=1 ../gq3.sh fused-drafts $4 $PWD/$1/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ranks 3 --devices 0,1,2 --chunk 32 --chats 1 --max-seq 4096 --tokens $3 --mtp-depth 1 --adaptive 7 --baseline $PWD/work/$2.ids > work/look/drafts-$(basename $2).log 2>&1; echo "$2 exit $?"; done
grep -h "differ from" work/look/drafts-*.log; grep -hc "^draft log" work/look/drafts-*.log
