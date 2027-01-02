#!/bin/bash
# replayskip.sh   as replayall.sh, without @copy: the replay's text repeats itself, with @copy hardly any draft step runs
cd /srv/dev/projects/hy41-flash/decode3/work/draftstep; . ./arms.sh; F=$T@first8; r() { echo "$S@first8" | sed "s/8hs/8hs$1/;s/@copy//"; }; export MODINDEX=$PWD/index.txt
STEPS=300 ./replay.sh final2 "$P,${T/@copy/},${F/@copy/},$(r),$(r j),$(r jk),$(r jkw),$(r jkw)@dmri" > /dev/null 2>&1; grep -a "address check\|FATAL\|FAKE skip\|MEASURED SKIP\|^rc=\|FAIL\|MEASURED DRAFT entry" replay-final2.log | sed 's/ffn+dense[^ ]*@soon/ARM/' | cut -c1-330
echo "EXACT lines $(grep -ac '^EXACT' replay-final2.log)"
for x in t u c a; do SKIP_LIE=$x STEPS=120 ./replay.sh lie$x "$P,$(r jk)" > /dev/null 2>&1; echo "false mark $x: $(grep -a "FATAL\|^rc=" replay-lie$x.log | tr '\n' ' ' | cut -c1-200)"; done
