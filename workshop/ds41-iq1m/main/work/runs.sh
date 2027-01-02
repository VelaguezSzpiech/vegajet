#!/bin/bash
# Prints the card runs of all lanes since the last call, with their last results.
cd /srv/dev/projects/ds41-iq1m; s=main/work/.runs; a=$(cat $s 2>/dev/null || echo 9); wc -l < CARD-LOG.tsv > $s
tail -n +$((a+1)) CARD-LOG.tsv | while IFS=$'\t' read -r t l n c rc h pk f; do echo "## $t $l $n $c $rc $h"; grep -aE 'MEASURED|FAIL|rror|PASS|what\(\)' $f | grep -av evicted_ms=0 | tail -${N:-7} | cut -c1-240; done
echo; tail -qn1 */work/rounds.log | grep "rc="; for l in flow attn csa experts xdown astra dspark dshead dsdense dsmoe; do systemctl --user is-active ds41-lane-$l.service ds41-lane-$l.scope | grep -qx active || echo "NOT RUNNING $l"; n=$(git -C $l/src log --oneline iq1m/main..HEAD --no-merges | wc -l); [ $n = 0 ] || { echo "$l: $n commits ahead"; git -C $l/src log --format='   %h %s' iq1m/main..HEAD --no-merges | head -3 | cut -c1-150; }; done
