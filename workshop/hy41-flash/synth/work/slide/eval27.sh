#!/bin/bash
# eval27.sh [NAME]   Bits against real26a, tokens, speed lines, cold/warm table
R=/srv/dev/projects/hy41-flash/synth/work; n=${1:-real27slide}; D=/srv/dev-bulk/builds/hy41/synth/dumps; L=$R/cards/$n.log
grep -hE "START|address slide|FATAL|address check" $L | cut -c1-160
for t in en de code tool zero own; do cmp -s $D/real26a/$t.hyg $D/$n/$t.hyg && echo "BITS $t equal ($(stat -c %s $D/$n/$t.hyg) bytes)" || echo "BITS $t DIFFERENT OR MISSING"; done
for t in one few en de code tool zero own new long; do [ "$(grep "^case $t: .*out:" $R/cards/real26a.log)" = "$(grep "^case $t: .*out:" $L)" ] && echo "TOKENS $t equal" || echo "TOKENS $t DIFFERENT"; done
[ "$(grep '^case new: .*out:' $L | sed 's/^case new//')" = "$(grep '^case again: .*out:' $L | sed 's/^case again//')" ] && echo "TOKENS again equal to new" || echo "TOKENS again DIFFERENT"
grep -hE "MEASURED.*case (new|long)|MEASURED entry" $L | sed -E 's/ffn\+[^ ]*//' | cut -c1-200
grep -E "^MRI layer=.*_again" $L | while read -r a l p c u rest; do q=${p%_again}; echo "$l $q $c cold $(grep -E "^MRI $l $q $c " $L | head -1 | grep -oE 'us=[0-9.]+') warm $u"; done
