#!/bin/bash
# qual5.sh a|b ROUTE... | dry : (coordinator) new texts for 1fe: float, 1fe, one nudge; 1,200 prompt words + 80 following words, rest between arms until memory 54 / junction 60.
# a and b do the same: a load takes the texts of the list in this order until its time is up, the next one goes on with those missing in cards/qual5.tsv. ONE AFTER THE OTHER, never both waiting.
# READ LIKE THIS: python3 ced/verdict.py cards/qual5.tsv, rule in its head, fixed before the run. Fewer than 12 complete texts give no verdict.
cd "$(dirname "$0")"; . ./env.sh; B=pre47; I=$PWD/ced/in16; T=$PWD/$B/iq_tile_prefill; W=$1; shift
for x in "$@"; do case $x in dry|a|b|c) echo "'$x' is no route: qual5.sh dry, or qual5.sh a|b ROUTE..."; exit 2;; esac; done
IN=; for x in g-verwandlung t-systemd g-dpkgsource c-argparse g-briest t-rsync g-man c-zlibh g-werther t-rebase g-ps c-tarfile g-aptconf t-nodefs g-vim c-stltree; do IN+=,$I/$x.in; done; IN=${IN:1}
E=(VJ_CODE_VRAM=1 VJ_IQ_CED=1 VJ_IQ_CED_ARMS=fa:384,fa:384:1fe,fa:384:10000 VJ_IQ_REPS=0 VJ_IQ_FORCED=80 VJ_IQ_COOL=54,60 VJ_IQ_UNTIL_SEC=275,168)
case $W in
 dry) [ $# = 0 ] || { echo "dry takes no route"; exit 2; }; env DRY=1 "${E[@]}" "$T" "$G" "$P" "$PWD/$B/mod" "$IN" 1280 1200 2>&1 | grep -v manifest | tail -2 | cut -c1-300; exit ${PIPESTATUS[0]};;
 a|b|c) [ $# -gt 0 ] || { echo "route missing"; exit 2; };;
 *) echo "qual5.sh dry, or qual5.sh a|b ROUTE..."; exit 2;; esac
[ $W = a ] || [ -s cards/qual5.tsv ] || { echo "b goes on from a: cards/qual5.tsv is missing"; exit 2; }
VJ_LANE=clprefill ../../card.sh "$@" -c 0,1,2 -t 300 -d "Checks on new texts whether the more precise fast version of prompt reading changes the answers more than normal rounding does" qual5$W -- env "${E[@]}" VJ_IQ_POSITIONS=$PWD/cards/qual5.tsv "$T" "$G" "$P" "$PWD/$B/mod" "$IN" 1280 1200 > qual5$W.out 2>&1; r=$?; echo "qual5$W rc=$r"; exit $r
