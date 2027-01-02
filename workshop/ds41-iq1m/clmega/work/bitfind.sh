#!/bin/bash
# bitfind.sh TEST MASK  removes one bit at a time from MASK and runs each remaining bit alone: which switch makes TEST abort
cd /srv/dev/projects/ds41-iq1m/clmega/src; T=../work/t/$1; M=$(($2))
r(){ VJ_FLOW_OPT=$1 timeout 60 $T >/tmp/claude-1000/s/004247853335/scratchpad/bf 2>&1 && echo ok || echo "ABORT $(grep -oE '[a-z0-9_]+\.cpp:[0-9]+' /tmp/claude-1000/s/004247853335/scratchpad/bf | tail -1)"; }
echo "full: $(r $M)"
for i in $(seq 0 31); do b=$((1<<i)); [ $((M & b)) = 0 ] && continue; a=$(r $b); w=$(r $((M & ~b))); [ "$a" = ok ] || echo "bit $i alone: $a"; [ "$w" = "$(r $M)" ] || echo "without bit $i: $w"; done
