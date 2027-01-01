#!/bin/bash
# replayall.sh   the last part of final.sh: index, replay of all arms, replays with false marks
cd /srv/dev/projects/hy41-flash/decode3/work/draftstep;
python3 index.py; grep "draft_\(site\|duo\|skip\)" index.txt
. ./arms.sh; F=$T@first8; r() { echo "$S@first8" | sed "s/8hs/8hs$1/"; }; export MODINDEX=$PWD/index.txt
STEPS=300 ./replay.sh final "$P,$T,$F,$(r),$(r j),$(r jk),$(r jkw),$(r jkw)@dmri" > replay-final.out 2>&1; grep -a "address check\|FATAL\|FAKE skip\|MEASURED SKIP\|^rc=\|FAIL\|given" replay-final.log | sed 's/ffn+dense[^ ]*@soon/ARM/' | cut -c1-220
grep -a "MEASURED DRAFT entry\|MEASURED VERIFY" replay-final.log | tail -3 | cut -c1-500
for x in t u c a; do SKIP_LIE=$x STEPS=120 ./replay.sh lie$x "$P,$(r jk)" > /dev/null 2>&1; echo "false mark $x: $(grep -a "FATAL\|^rc=" replay-lie$x.log | tr '\n' ' ' | cut -c1-200)"; done
echo "final done"
