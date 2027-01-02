#!/bin/sh
# abmtp.sh BUILD SWITCH...: mean speed raw / 1 / 2 / 3 drafts on two short prompts with everything new and with each switch set, twice
R=/srv/dev/projects/qwen4-race; W=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; b=$1; shift
for i in 1 2; do for s in none "$@"; do printf '%s: ' $s
env $s=1 $R/gq3.sh fused-ab 60 $R/fused/build$b/vj_q4_engine --gguf $W/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ple-gguf $W/Qwen4-35B-A3B-engram-Q8_0.gguf_file --ranks 3 --devices 0,1,2 --chunk 32 --chats 1 --tokens 97 --baseline $R/fused/work/ab2.ids 2>&1 | awk '/^== chats/{split($5,a,",");m=a[1]} /^decode/{s[m]+=$8;n[m]++} END{for(m=0;m<4;m++)printf "%.1f ",n[m]?s[m]/n[m]:0; print ""}'; done; done
