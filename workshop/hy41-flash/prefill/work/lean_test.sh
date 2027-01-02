#!/bin/bash
# lean_test.sh LAYERS CASE...   CASE = TEXTROWS:BATCHES of 32 rows. Full run and run with the short lists (--lean) must leave the same bytes: caches of all layers,
# raw index rows, index keys, x of the head for the rows of the last batch, last logits of three cards.
O=/srv/dev-bulk/builds/hy41/prefill/local; B=${BIN:-$O/flow2}; L=$1; shift
for c in "$@"; do n=${c%:*}; k=${c#*:}
  for lean in "" 1; do REAL=$n FILLER=1 NOIDS=1 LEAN=$lean OUT=$O/lean$lean-$L-$n.bin; export REAL FILLER NOIDS OUT; [ -n "$lean" ] && export LEAN || unset LEAN
    /srv/dev/projects/hy41-flash/heavy.sh timeout 3000 $B $L 32 $k 0 $L $O/bulk 0 1 | grep -E 'launches/card|FAIL|left' ; done
  cmp $O/lean-$L-$n.bin $O/lean1-$L-$n.bin && echo "PASS lean, $L layers, $n text rows in $k batches: $(stat -c %s $O/lean-$L-$n.bin) bytes equal" || echo "FAIL lean $L $c"
  rm -f $O/lean-$L-$n.bin $O/lean1-$L-$n.bin
done; echo "DONE lean"
