#!/bin/sh
# tile.sh BUILD "chats:r,g,s" ...: kernel times of many chats with given limits
R=/srv/dev/projects/qwen4-race; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; o=$R/fused/work/quick_tile; mkdir -p $o; b=$1; shift
for t in "$@"; do c=${t%%:*}; export VJ_Q4_TILE4=${t#*:}; l=$o/c$c-$VJ_Q4_TILE4.log
$R/gq3.sh fused-profile 60 $b/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ranks 3 --devices 0,1,2 --chunk 32 --chats $c --prefill 32 --tokens 24 --profile > $l 2>&1; echo "== $c rows, limits $VJ_Q4_TILE4, exit $?"; grep -h MEASURED $l | sed 's/.*decode=/decode=/' | cut -c1-70
grep " us  " $l | grep -E "router|gemv_(set_)?m[0-9]+_q8/" | awk '{n=$0; sub(/.*n=/,"",n); sub(/\).*/,"",n); printf "%8.1f us %3d x %6.1f %s\n",$1,n,n?$1/n:0,$3}'; done
