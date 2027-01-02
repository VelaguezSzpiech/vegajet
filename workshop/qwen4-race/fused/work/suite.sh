#!/bin/sh
# suite.sh BUILD NAME: many chats, one engine over three cards against one engine per card
R=/srv/dev/projects/qwen4-race; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; o=$R/fused/work/quick_$2; mkdir -p $o
A="--gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --devices 0,1,2 --suite --chats 24 --chunk 32"
$R/gq3.sh fused-timing-suite 290 $1/vj_q4_engine $A --ranks 3 > $o/tp3.log 2>&1; echo "one engine over three cards: exit $?"
$R/gq3.sh fused-timing-suite 290 $1/vj_q4_engine $A --ranks 1 --dp 3 > $o/dp3.log 2>&1; echo "one engine per card: exit $?"
