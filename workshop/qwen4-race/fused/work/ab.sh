#!/bin/sh
# ab.sh BUILD ROWS SWITCH...: decode step time with everything new and with each switch set, twice, no kernel profiler
cd /srv/dev/projects/qwen4-race/fused; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; b=$1; c=$2; shift 2
for i in 1 2; do for s in none "$@"; do
printf '%s rows, %s: ' $c $s; env $s=1 ../gq3.sh fused-ab 60 /srv/dev/projects/qwen4-race/fused/build$b/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ranks 3 --devices 0,1,2 --chunk 32 --chats $c --prefill ${PRE:-32} --tokens 97 2>&1 | grep MEASURED | sed 's/.*\(prefill=[0-9.]* tok\)/\1/' | cut -c1-55; done; done
