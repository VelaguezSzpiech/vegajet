#!/bin/sh
# One-card runs, each three times, for a baseline with repeats = 3. NOT started here. When the cards are free:
#   CARDS=0 /srv/dev/projects/qwen4-race/gq3.sh q4-claude-repeat 200 /srv/dev/projects/qwen4-race/gate/work/repeat_runs.sh > claude/work/bench/repeat.log
cd /srv/dev/projects/qwen4-race/claude; B=${B:-build2}; D=/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL; P=work/bench
one=chats=1,n=96,prompts=$P/b_chat.ids; many=chats=8,n=64,prompts=$P/b_chat.ids
exec $B/vj_q4_engine --main $D/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ngram $D/Qwen4-35B-A3B-engram-Q8_0.gguf_file --kernels $B --quiet \
  --ctx 4096 --prompts $P/b_chat.ids --run $one --run $one,mtp=1 --run $one,mtp=2 --run $one,mtp=3 --run $many \
  --run $one --run $one,mtp=1 --run $one,mtp=2 --run $one,mtp=3 --run $many --run $one --run $one,mtp=1 --run $one,mtp=2 --run $one,mtp=3 --run $many \
  --run chats=1,n=32,profile=1,prompts=$P/b_chat.ids
