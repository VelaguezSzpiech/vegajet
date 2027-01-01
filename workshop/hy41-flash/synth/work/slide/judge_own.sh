#!/bin/bash
# judge_own.sh   After real29own2: puts own nudges 4 to 8 beside the 43 of real29nudge and applies proofs/synth-gu64/RULE.md to all six texts. Last line: VERDICT PASS or FAIL; "NOT YET" if the run is missing or incomplete.
R=/srv/dev/projects/hy41-flash; D=/srv/dev-bulk/builds/hy41/synth/dumps; A=$D/real29nudge; B=$D/real29own; [ -s $B/own_n8.hyg ] || B=$D/real29own2     # run29.sh NAME would write to dumps/NAME
awk -F'\t' '$2=="synth" && $3=="real29own2" && $5=="rc=0"{f=1} END{exit !f}' $R/CARD-LOG.tsv || { echo "NOT YET: real29own2 has no line with rc=0 in CARD-LOG.tsv"; exit 2; }
cmp -s $A/own.hyg $B/own.hyg || { echo "NOT YET: base of the two loads differs for own: stop and look"; exit 3; }
for k in 4 5 6 7 8; do [ "$(stat -c %s $B/own_n$k.hyg 2>/dev/null)" = 17327628 ] || { echo "NOT YET: own_n$k is incomplete"; exit 4; }; ln -f $B/own_n$k.hyg $A/own_n$k.hyg; done
python3 $R/synth/work/slide/verdict.py $A $D/real26b | tee $R/synth/work/slide/verdict6.log; grep -q "PASS$" <(tail -n 1 $R/synth/work/slide/verdict6.log)
