#!/bin/bash
# long.sh --cpu | NAME "KIND: reason" : chat5, three chats in one load. 1: a1, a2. 2: from 12,288 kept words of a story (real text, read before by clrace3), 3,700 new words in tiles to 15,988, then 500 and
# 36 words six a step behind 16,384; state against the whole text from there read at once. 3: chat 1 again, must start clean. Rules: read_long.py, fixed before the run.
cd "$(dirname "$0")"; export TEXTS=long.txt CHAT="a1,a2;L1,L2,L3;a1,a2" READ= CHECK=state2 STATE=2:/srv/dev-bulk/datasets/ds41-iq1m-clctx/p12k WORDS=100 READER=read_long.py ABOUT="${ABOUT:-A long chat that passes 16,384 words and a second chat behind it: checks that nothing is lost and nothing is left over}"; exec bash chat5.sh "$@"
