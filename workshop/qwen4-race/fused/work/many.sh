#!/bin/sh
# many.sh DIR IDS TOKENS CHATS LOOKUP MAXSEC: several chats at once over three cards, plain and with drafts
cd /srv/dev/projects/qwen4-race/fused; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; L=work/look/many-$(basename $2 .ids)-$4-$5.log
../gq3.sh fused-many $6 $PWD/$1/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ranks 3 --devices 0,1,2 --chunk 32 --chats $4 --max-seq 2048 --tokens $3 --lookup $5 --many $PWD/$2 > $L 2>&1; echo "$(basename $L) exit $?"; grep -E "chats|per round|DIFF|die|rror" $L | grep -v "^vj_q4" | cut -c1-230
