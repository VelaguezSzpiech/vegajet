#!/bin/bash
./l2run.sh l2_trace trace </dev/null >l2_trace.out 2>&1
r=$(/usr/bin/awk -F'\t' '$2=="plain2" && $3=="l2_trace"{print $5}' ../../CARD-LOG.tsv | tail -n 1); echo "l2_trace: $r"
[ "$r" = rc=0 ] || { tail -n 8 l2_trace.out | cut -c1-400; exit 1; }
/usr/bin/grep '^EXACT' cards/l2_trace.log | cut -c1-20; python3 -B l2eval.py cards/l2_trace.log
