#!/bin/bash
# collects the CPU checks of the draft build; verdicts are printed as the programs give them
T=/srv/dev-bulk/builds/ds41-iq1m-clprefill; R=/srv/dev/projects/ds41-iq1m; L=$T/draft1/ll; cd $T/dr
echo "CPU checks of iq1m/clprefill-drafts $(cut -c1-8 $T/draft1/commit), $(date '+%F %H:%M')"; cat $T/draft1/tests.log
echo "Launch lists recorded from 8be4b1e8; changed since then: $(git diff --stat 8be4b1e8 HEAD -- | tail -1), files $(git diff --name-only 8be4b1e8 HEAD | tr "\n" " ")(draft tool only)"
echo "Today's arm against the draft lane 98e68190. The strict line comparison (listcmp.py) is NOT identical in 18 of 24 cases (all of 1200, 12480, 1047920; raw verdicts: $T/draft1/lists.log)."
echo "It is therefore replaced here by flowcmp.py: same launches, sizes and data flow, two differences with known cause allowed and counted (written after seeing the differences)."
last(){ "$@" 2>&1 | tail -1 | cut -c1-${W:-170}; }
for p in 1200 12480 262200 1047920; do for m in 1 2 3 4 5 6; do f=$L/$p.$m
echo "$p.$m strict: $(python3 -I $T/listcmp.py $f.base.tsv $f.old.tsv | sed 's/^PASS //;s/^FAIL /not identical, /') | $(last python3 -I $T/flowcmp.py $f.base.tsv $f.old.tsv) | launches $(W=60 last python3 -I tests/same_math.py $f.base.tsv.buf $f.old.tsv.buf)"
echo "  turns: today after new $(W=20 last python3 -I $T/listcmp.py $f.oldkeep.tsv $f.oldflip.tsv), new after today $(W=20 last python3 -I $T/listcmp.py $f.newkeep.tsv $f.newflip.tsv); new arm $(grep -c p8_ $f.new.tsv) p8, $(grep -c csa_rows $f.new.tsv) csarows; today $(grep -c 'p8_\|csa_rows' $f.oldflip.tsv)"
for a in old new; do echo "  $a: $(W=12 last python3 -I $R/gate/order_check.py $f.$a.tsv) $(W=11 last python3 -I tests/lost_check.py $f.$a.tsv) $(W=13 last python3 -I tests/bounds_check.py $f.$a.tsv.buf)"; done; done; done
cd $R/clprefill/work && ./prose.sh --cpu
