#!/bin/sh
# First run on a card: correctness (plain = drafts, one chat = many chats), then a profile. One card, one load.
cd /srv/dev/projects/qwen4-race/claude; B=${B:-build2}; D=${D:-/srv/ai/models/qwen/Qwen4-35B-A3B-UD-Q4_K_XL}; P=work/bench
exec $B/vj_q4_engine --main $D/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --ngram $D/Qwen4-35B-A3B-engram-Q8_0.gguf_file --kernels $B \
  --ctx 4096 --prompts $P/texts.ids "$@" \
  --run chats=3,n=24 --run chats=3,n=24,mtp=2 --run chats=1,n=24,mtp=2,prompts=$P/texts.ids \
  --run chats=1,n=96,prompts=$P/b_chat.ids --run chats=1,n=96,mtp=1,prompts=$P/b_chat.ids --run chats=1,n=96,mtp=2,prompts=$P/b_chat.ids \
  --run chats=1,n=96,mtp=3,prompts=$P/b_chat.ids --run chats=8,n=64,prompts=$P/b_chat.ids \
  --run chats=1,n=32,profile=1,prompts=$P/b_chat.ids --run chats=8,n=32,profile=1,prompts=$P/b_chat.ids
