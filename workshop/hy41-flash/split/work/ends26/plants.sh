#!/bin/bash
# plants.sh   every planted mistake must end the dry run with the message of its own check, unplanted copies must pass; then the lists of ways 20 22 26 30 (and exact64) at 1920 tokens, three cards, byte for byte against those of 523d4287 (split10/be)
cd /srv/dev/projects/hy41-flash/split/work/ends26; B=/srv/dev-bulk/builds/hy41/split10; S=/srv/dev-bulk/builds/hy41/split9/pw; export RS=rs-plants; echo "source $(git -C $S rev-parse HEAD)" > plants.log; bad=0
try() { local way=$1 k=$2 want=$3 o p f r=BAD; o=$(ENG=$B/mut/engine VJ_PLANT26=$k DRY="64 speed --$way" ./engine26.sh dry 2>&1); p=$(grep -m1 ^PLANTED <<< "$o"); f=$(grep -m1 -E "FATAL|^DRY PASS" <<< "$o" | cut -c1-220)
  if [ $k = 0 ]; then grep -q "^DRY PASS" <<< "$o" && r=ok; else [ -n "$p" ] && grep -qE "FATAL.*$want" <<< "$f" && ! grep -q "^DRY PASS" <<< "$o" && r=ok; fi; [ $r = ok ] || bad=$((bad+1)); echo "$r way $way plant $k | $p | $f" >> plants.log; }
while read -r way k want; do try $way $k "$want"; done < plantlist
echo "PLANTS bad=$bad of $(grep -c . plantlist)" >> plants.log
D=/tmp/claude-1000/s/575465957431/scratchpad/lists; rm -rf $D; mkdir -p $D/old $D/new
for x in old:mutold new:mut; do VJ_DUMP26=$D/${x%:*} ARMTOK=1920 ENG=$B/${x#*:}/engine DRY="64 arms --arm-list exact64,same8small,attend,attsmall,bundle" ./engine26.sh dry 2>&1 | grep -E "^DRY PASS|FATAL|^rc" | cut -c1-60 >> plants.log; done
for w in same8small attend attsmall bundle exact64; do cmp $D/old/$w $D/new/$w >> plants.log 2>&1 && echo "LISTS $w equal, $(stat -c %s $D/new/$w) bytes $(sha256sum < $D/new/$w | cut -c1-16)" >> plants.log || echo "LISTS $w DIFFER" >> plants.log; done; echo ALLDONE >> plants.log
