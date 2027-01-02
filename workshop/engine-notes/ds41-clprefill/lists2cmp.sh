#!/bin/bash
# today's arm of draft2 against draft1: launches (all lines but the memory headers) and the headers apart
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; cd $T/draft2/ll
for p in 12480 262200 1047920; do for m in 1 2 3 4 5 6; do k=$p.$m; for v in base old; do grep -v '^# mem' $k.$v.tsv > $T/tmp/cmp.$v; done
echo "$k today's launches against draft1: $(python3 -I $T/listcmp.py $T/tmp/cmp.base $T/tmp/cmp.old) | data flow $(python3 -I $T/flowcmp.py $T/tmp/cmp.base $T/tmp/cmp.old) | memory headers that differ: $(diff <(grep '^# mem' $k.base.tsv) <(grep '^# mem' $k.old.tsv) | grep -c '^>') of $(grep -c '^# mem' $k.old.tsv)"; done; done
