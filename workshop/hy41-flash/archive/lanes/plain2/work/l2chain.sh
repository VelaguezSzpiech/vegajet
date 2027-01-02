#!/bin/bash
# waits for l2_first; submits l2_trace only if rc=0, all six EXACT lines (two cases, three arms) are there and each says 0 differ
C=../../CARD-LOG.tsv; row() { /usr/bin/awk -F'\t' -v n=$1 '$2=="plain2" && $3==n{print $5}' $C | tail -n 1; }
for i in $(seq 1080); do r=$(row l2_first); [ -n "$r" ] && break; sleep 10; done
[ "$r" = rc=0 ] || { echo "l2_first: ${r:-no result after 3 hours}: STOP"; exit 1; }
/usr/bin/grep '^EXACT' cards/l2_first.log; n=$(/usr/bin/grep -c '^EXACT' cards/l2_first.log); ok=$(/usr/bin/grep -cE '^EXACT.*: 0 of [1-9][0-9]* best logits differ' cards/l2_first.log)
[ "$n" -ge 6 ] && [ "$n" = "$ok" ] || { echo "EXACT: $ok of $n lines without difference: STOP"; exit 1; }
./l2run.sh l2_trace trace </dev/null >l2_trace.out 2>&1; r=$(row l2_trace); echo "l2_trace: $r"; [ "$r" = rc=0 ] || { tail -n 8 l2_trace.out | cut -c1-300; exit 1; }
python3 -B l2eval.py cards/l2_trace.log
