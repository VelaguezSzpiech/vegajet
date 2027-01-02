#!/bin/bash
# layers.sh LISTFILE   one case after the other: LAYER POS PLANT [parts]; bits/LAYER-POS-plantP.log. One simulation at a time, one thread.
cd "$(dirname "$0")"; mkdir -p bits; R=/srv/dev/projects/hy41-flash; export TH=1
while read -r l p t a; do f=bits/$l-$p-plant$t${MORE:+-more$MORE}.log; grep -q '^RESULT' $f 2>/dev/null && continue; V=1 PLANT=$t $R/sim.sh timeout 3400 python3 -B layer.py $l $p $a > $f 2>&1; done < $1; echo "ALLDONE $1" >> layers.done
